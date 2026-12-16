# Copyright © 2023 Apple Inc.

import functools
import math

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_inplace

from mlx_lm.kernels.switch_glu import can_combine, switch_glu_combine
from mlx_lm.layers.common import SwiGLU

__all__ = [
    "QuantizedSwitchLinear",
    "SwitchGLU",
    "SwitchLinear",
    "SwitchMLP",
    "shard_switch_mlp",
]


def _get_metal_device_info() -> dict:
    fn = getattr(mx, "device_info", None)
    return fn() if callable(fn) else mx.metal.device_info()


@functools.lru_cache(maxsize=1)
def _metal_nax_available() -> bool:
    if not mx.metal.is_available():
        return False
    arch = str(_get_metal_device_info().get("architecture", "")).lower()
    prefix = "applegpu_g"
    idx = arch.find(prefix)
    if idx < 0:
        return False
    tail = arch[idx + len(prefix) :]
    gen_digits = ""
    for ch in tail:
        if ch.isdigit():
            gen_digits += ch
        else:
            break
    return bool(gen_digits) and int(gen_digits) >= 17


def shard_switch_mlp(switch_mlp: nn.Module, group: mx.distributed.Group) -> None:
    """Shard a ``SwitchGLU`` or ``EXL3SwitchGLU`` across tensor-parallel ``group``."""
    if hasattr(switch_mlp, "shard"):
        switch_mlp.shard(group)
        return
    shard_inplace(switch_mlp.gate_proj, "all-to-sharded", group=group)
    shard_inplace(switch_mlp.up_proj, "all-to-sharded", group=group)
    shard_inplace(switch_mlp.down_proj, "sharded-to-all", group=group)


def _gather_sort(x, indices):
    *_, M = indices.shape
    indices = indices.flatten()
    order = mx.argsort(indices)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // M], indices[order], inv_order


def _scatter_unsort(x, inv_order, shape=None):
    x = x[inv_order]
    if shape is not None:
        x = mx.unflatten(x, 0, shape)
    return x


def _quantize_experts(w, *, group_size, bits, mode):
    """Quantize each expert with its own nvfp4 tensor scale."""
    if mode != "nvfp4":
        raise ValueError(f"A global scale needs 'nvfp4' mode, got '{mode}'.")
    gs = mx.max(mx.abs(w), axis=(-2, -1)).astype(mx.float32)
    qs = [
        mx.quantize(w[e], group_size, bits, mode=mode, global_scale=gs[e])
        for e in range(w.shape[0])
    ]
    return mx.stack([q for q, _ in qs]), mx.stack([s for _, s in qs]), gs


class QuantizedSwitchLinear(nn.Module):
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        bias: bool = True,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        global_scale: bool = False,
    ):
        super().__init__()

        self.group_size = group_size
        self.bits = bits
        self.mode = mode

        scale = math.sqrt(1 / input_dims)
        weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(num_experts, output_dims, input_dims),
        )
        self._quantize(weight, global_scale)
        if bias:
            self.bias = mx.zeros((num_experts, output_dims))
        # Freeze this model's parameters
        self.freeze()

    def _quantize(self, weight, global_scale=False):
        if global_scale:
            self.weight, self.scales, self.global_scale = _quantize_experts(
                weight, group_size=self.group_size, bits=self.bits, mode=self.mode
            )
            self.biases = None
        else:
            self.weight, self.scales, *biases = mx.quantize(
                weight, self.group_size, self.bits, mode=self.mode
            )
            self.biases = biases[0] if biases else None
            self.global_scale = None

    @property
    def input_dims(self):
        return self.scales.shape[2] * self.group_size

    @property
    def output_dims(self):
        return self.weight.shape[1]

    @property
    def num_experts(self):
        return self.weight.shape[0]

    def __call__(self, x, indices, sorted_indices=False):
        x = mx.gather_qmm(
            x,
            self["weight"],
            self["scales"],
            self.get("biases"),
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            global_scale=self.global_scale,
            sorted_indices=sorted_indices,
        )
        if "bias" in self:
            x = x + mx.expand_dims(self["bias"][indices], -2)
        return x


class SwitchLinear(nn.Module):
    def __init__(
        self, input_dims: int, output_dims: int, num_experts: int, bias: bool = True
    ):
        super().__init__()
        scale = math.sqrt(1 / input_dims)
        self.weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(num_experts, output_dims, input_dims),
        )

        if bias:
            self.bias = mx.zeros((num_experts, output_dims))

    @property
    def input_dims(self):
        return self.weight.shape[2]

    @property
    def output_dims(self):
        return self.weight.shape[1]

    @property
    def num_experts(self):
        return self.weight.shape[0]

    def __call__(self, x, indices, sorted_indices=False):
        x = mx.gather_mm(
            x,
            self["weight"].swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )
        if "bias" in self:
            x = x + mx.expand_dims(self["bias"][indices], -2)
        return x

    def to_quantized(
        self,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        global_scale: bool = False,
    ):
        num_experts, output_dims, input_dims = self.weight.shape
        ql = QuantizedSwitchLinear(
            input_dims,
            output_dims,
            num_experts,
            False,
            group_size,
            bits,
            mode=mode,
        )
        ql._quantize(self.weight, global_scale)

        if "bias" in self:
            ql.bias = self.bias
        return ql


class SwitchGLU(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        activation=SwiGLU(),
        bias: bool = False,
    ):
        super().__init__()

        self.gate_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.up_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.down_proj = SwitchLinear(hidden_dims, input_dims, num_experts, bias=bias)
        self.activation = activation

    def __call__(self, x, indices) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))

        # Sort tokens by expert only once average expert multiplicity warrants it:
        # GatherQMM::eval_gpu falls back to unsorted gather_qmv when B / E < 4,
        # so sorting earlier adds pure argsort + scatter overhead.
        indices = mx.stop_gradient(indices)
        use_nax_moe = _metal_nax_available() and mx.default_device() == mx.gpu
        if isinstance(self.up_proj, QuantizedSwitchLinear):
            sort_thresh = 192 if use_nax_moe else max(64, 4 * self.up_proj.num_experts)
            do_sort = indices.size >= sort_thresh
        else:
            do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        x_up = self.up_proj(x, idx, sorted_indices=do_sort)
        x_gate = self.gate_proj(x, idx, sorted_indices=do_sort)
        x = self.down_proj(
            self.activation(x_up, x_gate),
            idx,
            sorted_indices=do_sort,
        )

        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)

        return x.squeeze(-2)

    def combine(self, x, indices, scores) -> mx.array:
        """The experts' outputs weighted by ``scores`` and summed over the experts,
        ``(self(x, indices) * scores[..., None]).sum(axis=-2)``: in fused Metal kernels
        for one token where they apply (``kernels.switch_glu.can_combine``)."""
        if can_combine(self, x):
            return switch_glu_combine(self, x, indices, scores)
        return (self(x, indices) * scores[..., None]).sum(axis=-2)


class SwitchMLP(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        activation=nn.GELU(approx="precise"),
        bias: bool = False,
    ):
        super().__init__()

        self.fc1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.fc2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=bias)
        self.activation = activation

    def __call__(self, x, indices) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))

        # Sort tokens by expert only once average expert multiplicity warrants it:
        # GatherQMM::eval_gpu falls back to unsorted gather_qmv when B / E < 4,
        # so sorting earlier adds pure argsort + scatter overhead.
        indices = mx.stop_gradient(indices)
        use_nax_moe = _metal_nax_available() and mx.default_device() == mx.gpu
        if isinstance(self.fc1, QuantizedSwitchLinear):
            sort_thresh = 192 if use_nax_moe else max(64, 4 * self.fc1.num_experts)
            do_sort = indices.size >= sort_thresh
        else:
            do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        x = self.fc1(x, idx, sorted_indices=do_sort)
        x = self.activation(x)
        x = self.fc2(x, idx, sorted_indices=do_sort)

        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)

        return x.squeeze(-2)

    def combine(self, x, indices, scores) -> mx.array:
        """The experts' outputs weighted by ``scores`` and summed over the experts,
        ``(self(x, indices) * scores[..., None]).sum(axis=-2)``: in fused Metal kernels
        for one token where they apply (``kernels.switch_glu.can_combine``)."""
        if can_combine(self, x):
            return switch_glu_combine(self, x, indices, scores)
        return (self(x, indices) * scores[..., None]).sum(axis=-2)
