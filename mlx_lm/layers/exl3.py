# Copyright © 2026 Apple Inc.

"""First-class EXL3 (B12X ``exl3-v1`` ``lut_e4m3`` / ``mcg`` / ``mul1``) MLX modules and checkpoint loader."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open

from mlx_lm.kernels.exl3 import (
    HAD_BLOCK,
    LUT_E4M3,
    exl3_linear_forward,
    exl3_switch_glu_combine,
    exl3_switch_glu_forward,
    exl3_switch_linear_forward,
    normalize_codebook,
)
from mlx_lm.layers.common import SwiGLU
from mlx_lm.layers.moe import _gather_sort, _scatter_unsort

__all__ = [
    "DENSE_FP8_MIN_ELEMENTS",
    "DENSE_FP8_SCHEME",
    "DENSE_FP8_SCOPES",
    "DENSE_FP8_SCOPE_ALL",
    "DENSE_FP8_SCOPE_MLP_ONLY",
    "EXL3Linear",
    "EXL3Manifest",
    "EXL3SwitchGLU",
    "EXL3SwitchLinear",
    "EXL3_CODEC",
    "EXL3_MANIFEST_FILENAME",
    "EXL3_SCHEMA",
    "SLOT_CHANNELS",
    "apply_exl3_quantization",
    "dense_fp8_applies",
    "dequantize_exl3_dense_weights",
    "plan_exl3_extent",
    "read_exl3_layer_tensors",
    "read_exl3_manifest",
]

EXL3_SCHEMA = "exl3-v1"
EXL3_MANIFEST_KIND = "exl3-manifest"
EXL3_MANIFEST_FILENAME = "exl3-manifest.json"
EXL3_CODEC = "EXL3_K2_LUT_E4M3"
SLOT_CHANNELS = 32
ROW_ALIGNMENT = 4096

DENSE_FP8_SCHEME = "per_tensor_e4m3"
DENSE_FP8_MIN_ELEMENTS = 65536
_DENSE_FP8_EXCLUDE = (
    "block_sparse_moe.gate",
    "embed_tokens",
    "lm_head",
    "routed_expert_",
    "e_score",
    "conv1d",
)
DENSE_FP8_SCOPE_ALL = "all"
DENSE_FP8_SCOPE_MLP_ONLY = "mlp_only"
DENSE_FP8_SCOPES = (DENSE_FP8_SCOPE_ALL, DENSE_FP8_SCOPE_MLP_ONLY)


def dense_fp8_applies(
    prefix: str,
    input_size: int,
    output_size: int,
    scope: str = DENSE_FP8_SCOPE_ALL,
) -> bool:
    """True iff ``prefix`` names a per-tensor FP8 dense Linear weight in an ``exl3-v1`` checkpoint."""
    if scope not in DENSE_FP8_SCOPES:
        raise ValueError(f"Unsupported EXL3 dense_fp8 scope {scope!r}")
    if not prefix.startswith(("language_model.model.", "language_model.layers.", "model.layers.")):
        return False
    if input_size * output_size < DENSE_FP8_MIN_ELEMENTS:
        return False
    if scope == DENSE_FP8_SCOPE_MLP_ONLY and ".self_attn." in prefix:
        return False
    return not any(part in prefix for part in _DENSE_FP8_EXCLUDE)


def plan_exl3_extent(
    num_slots: int,
    slot_channels: int,
    tp_world: int,
    tp_rank: int,
    intermediate_size_per_partition: Optional[int] = None,
) -> Tuple[int, int]:
    """Return ``(first_slot, slot_count)`` for ``tp_rank`` in ``0..tp_world-1``."""
    if intermediate_size_per_partition is None:
        total_intermediate = num_slots * slot_channels
        if total_intermediate % tp_world != 0:
            raise ValueError(
                f"EXL3 intermediate size {total_intermediate} does not divide evenly across TP={tp_world}"
            )
        intermediate_size_per_partition = total_intermediate // tp_world
    if intermediate_size_per_partition % slot_channels != 0:
        raise ValueError(
            f"EXL3 intermediate partition {intermediate_size_per_partition} is not a multiple of "
            f"the {slot_channels}-channel slot"
        )
    if intermediate_size_per_partition % HAD_BLOCK != 0:
        raise ValueError(
            f"EXL3 intermediate partition {intermediate_size_per_partition} must be a multiple of "
            f"{HAD_BLOCK} for block-Hadamard rotation"
        )
    slot_count = intermediate_size_per_partition // slot_channels
    if slot_count * tp_world != num_slots:
        raise ValueError(
            f"EXL3 slot count {num_slots} does not split evenly across TP={tp_world} at "
            f"{intermediate_size_per_partition} channels per partition"
        )
    return tp_rank * slot_count, slot_count


@dataclass(frozen=True)
class EXL3Manifest:
    schema: str
    codebook: str
    num_experts: int
    hidden_size: int
    intermediate_size: int
    slot_channels: int
    num_slots: int
    moe_layer_indices: Tuple[int, ...]
    rate_structure: str
    bits: int
    intermediate_hadamard: bool
    per_expert_input_rotations: bool
    row_alignment: int
    layers: Dict[int, Dict[str, str]]

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "EXL3Manifest":
        if not isinstance(raw, dict):
            raise ValueError("exl3-manifest.json must be a JSON object")
        if raw.get("kind") != EXL3_MANIFEST_KIND:
            raise ValueError(
                f"Expected manifest kind={EXL3_MANIFEST_KIND!r}, got {raw.get('kind')!r}"
            )
        if raw.get("schema") != EXL3_SCHEMA:
            raise ValueError(
                f"Expected manifest schema={EXL3_SCHEMA!r}, got {raw.get('schema')!r}"
            )
        codebook = normalize_codebook(raw.get("codebook", ""))
        geom = raw.get("geometry") or {}
        num_experts = int(geom["num_experts"])
        hidden_size = int(geom["hidden_size"])
        intermediate_size = int(geom["intermediate_size"])
        slot_channels = int(geom.get("slot_channels", SLOT_CHANNELS))
        num_slots = int(geom.get("num_slots", intermediate_size // slot_channels))
        if slot_channels != SLOT_CHANNELS or num_slots * slot_channels != intermediate_size:
            raise ValueError(
                f"Invalid EXL3 slot geometry: intermediate={intermediate_size}, "
                f"slot_channels={slot_channels}, num_slots={num_slots}"
            )
        if hidden_size % HAD_BLOCK != 0 or intermediate_size % HAD_BLOCK != 0:
            raise ValueError(
                f"EXL3 hidden ({hidden_size}) and intermediate ({intermediate_size}) must align to {HAD_BLOCK}"
            )
        moe_layers = tuple(int(i) for i in geom.get("moe_layer_indices", ()))

        rates = raw.get("rates") or {}
        rate_structure = str(rates.get("structure", "uniform"))
        if rate_structure != "uniform":
            raise ValueError(
                f"EXL3 loader requires uniform trellis rates, got {rate_structure!r}"
            )
        bits = int(rates["bits"])
        if codebook == LUT_E4M3 and bits not in (2, 3, 4):
            raise ValueError(f"lut_e4m3 supports bits in (2, 3, 4), got {bits}")

        had = raw.get("hadamard") or {}
        intermediate_hadamard = bool(had.get("intermediate_hadamard", False))
        if intermediate_hadamard:
            raise ValueError(
                "This loader serves ordinary-boundary EXL3 checkpoints only "
                "(intermediate_hadamard=false)"
            )
        per_expert_input = bool(had.get("per_expert_input_rotations", True))

        layout = raw.get("layout") or {}
        row_alignment = int(layout.get("row_alignment", ROW_ALIGNMENT))

        layers_raw = raw.get("layers") or {}
        layers = {
            int(k): {"file": str(v["file"]), "sha256": str(v.get("sha256", ""))}
            for k, v in layers_raw.items()
        }
        return cls(
            schema=EXL3_SCHEMA,
            codebook=codebook,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            slot_channels=slot_channels,
            num_slots=num_slots,
            moe_layer_indices=moe_layers,
            rate_structure=rate_structure,
            bits=bits,
            intermediate_hadamard=intermediate_hadamard,
            per_expert_input_rotations=per_expert_input,
            row_alignment=row_alignment,
            layers=layers,
        )


def read_exl3_manifest(
    model_path: Path, quantization_config: Optional[Dict[str, Any]] = None
) -> EXL3Manifest:
    manifest_name = EXL3_MANIFEST_FILENAME
    if isinstance(quantization_config, dict):
        exl3_sub = quantization_config.get("exl3")
        if isinstance(exl3_sub, dict):
            manifest_name = exl3_sub.get("manifest", EXL3_MANIFEST_FILENAME)
            if manifest_name != EXL3_MANIFEST_FILENAME:
                raise ValueError(
                    f"EXL3 manifest must be {EXL3_MANIFEST_FILENAME!r} at the checkpoint root, "
                    f"got {manifest_name!r}"
                )
            codec = exl3_sub.get("codec")
            if codec is not None and codec != EXL3_CODEC:
                raise ValueError(f"Unsupported EXL3 codec {codec!r}")
    path = Path(model_path) / manifest_name
    if not path.is_file():
        raise FileNotFoundError(f"Missing EXL3 manifest: {path}")
    return EXL3Manifest.from_dict(json.loads(path.read_text(encoding="utf-8")))


def read_exl3_layer_tensors(
    model_path: Path,
    manifest: EXL3Manifest,
    layer_index: int,
    *,
    first_slot: int = 0,
    slot_count: Optional[int] = None,
) -> Dict[str, mx.array]:
    """Read and unpack one ``exl3-layer-<NNNNN>.safetensors`` sidecar for ``[first_slot, first_slot + slot_count)``.

    Slices ``codes`` and ``rotations`` along slot axis 0 via ``safetensors.safe_open.get_slice`` so a
    tensor-parallel rank pages in ONLY its own 4 KiB-aligned slot rows from disk.
    """
    if layer_index not in manifest.layers:
        raise KeyError(f"Layer {layer_index} is not listed in {EXL3_MANIFEST_FILENAME}")
    if slot_count is None:
        slot_count = manifest.num_slots - first_slot
    if first_slot < 0 or slot_count <= 0 or first_slot + slot_count > manifest.num_slots:
        raise ValueError(
            f"Invalid EXL3 slot extent [{first_slot}, {first_slot + slot_count}) for "
            f"num_slots={manifest.num_slots}"
        )
    local_inter = slot_count * manifest.slot_channels
    if local_inter % HAD_BLOCK != 0:
        raise ValueError(
            f"EXL3 local_intermediate_size={local_inter} must align to {HAD_BLOCK}"
        )

    layer_file = Path(model_path) / manifest.layers[layer_index]["file"]
    if not layer_file.is_file():
        raise FileNotFoundError(f"Missing EXL3 sidecar file: {layer_file}")

    num_experts = manifest.num_experts
    hidden = manifest.hidden_size
    bits = manifest.bits
    wpt = 16 * bits
    ht = hidden // 16
    local_it = local_inter // 16
    per_expert_words = 3 * 2 * ht * wpt
    payload_bytes = num_experts * per_expert_words * 2

    end_slot = first_slot + slot_count
    with safe_open(str(layer_file), framework="np", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("schema") != EXL3_SCHEMA:
            raise ValueError(
                f"{layer_file}: expected schema={EXL3_SCHEMA!r}, got {meta.get('schema')!r}"
            )
        file_first_slot = int(meta.get("first_slot", "0"))
        file_slot_count = int(meta.get("slot_count", str(manifest.num_slots - file_first_slot)))
        rel_first = first_slot - file_first_slot
        rel_end = rel_first + slot_count
        if rel_first < 0 or rel_end > file_slot_count:
            raise ValueError(
                f"{layer_file}: requested slot extent [{first_slot}, {end_slot}) "
                f"outside file slice [{file_first_slot}, {file_first_slot + file_slot_count})"
            )
        codes_u8 = f.get_slice("codes")[rel_first:rel_end]
        rotations_np = f.get_slice("rotations")[rel_first:rel_end]
        gate_suh_np = f.get_tensor("gate_suh")
        up_suh_np = f.get_tensor("up_suh")
        down_svh_np = f.get_tensor("down_svh")

    if codes_u8.ndim != 2 or codes_u8.shape[0] != slot_count or codes_u8.shape[1] < payload_bytes:
        raise ValueError(
            f"{layer_file}: unexpected sliced codes shape {codes_u8.shape} (need >= {payload_bytes} bytes/row)"
        )
    if rotations_np.shape != (slot_count, num_experts, 3, manifest.slot_channels):
        raise ValueError(
            f"{layer_file}: unexpected sliced rotations shape {rotations_np.shape}"
        )

    # Expand 1D [hidden] hidden-axis scales if per_expert_input_rotations is False
    def _norm_side(arr: np.ndarray, name: str) -> np.ndarray:
        if arr.shape == (hidden,):
            return np.broadcast_to(arr[None, :], (num_experts, hidden)).copy()
        if arr.shape != (num_experts, hidden):
            raise ValueError(f"{layer_file}: unexpected {name} shape {arr.shape}")
        return np.ascontiguousarray(arr, dtype=np.float16)

    gate_suh_np = _norm_side(gate_suh_np, "gate_suh")
    up_suh_np = _norm_side(up_suh_np, "up_suh")
    down_svh_np = _norm_side(down_svh_np, "down_svh")

    # Unpack slot-major codes -> [slots, E, 3, 2, H/16, 16*bits] int16
    codes_payload = np.ascontiguousarray(codes_u8[:, :payload_bytes])
    codes_i16 = codes_payload.view(np.int16).reshape(slot_count, num_experts, 3, 2, ht, wpt)

    # gate (0) and up (1): [slots, E, 2, H/16, wpt] -> [E, slots, 2, H/16, wpt] -> [E, I_local/16, H/16, wpt]
    gate_trellis = np.ascontiguousarray(
        codes_i16[:, :, 0].transpose(1, 0, 2, 3, 4).reshape(num_experts, local_it, ht, wpt)
    )
    up_trellis = np.ascontiguousarray(
        codes_i16[:, :, 1].transpose(1, 0, 2, 3, 4).reshape(num_experts, local_it, ht, wpt)
    )
    # down (2): [slots, E, 2, H/16, wpt] -> [E, H/16, slots, 2, wpt] -> [E, H/16, I_local/16, wpt]
    down_trellis = np.ascontiguousarray(
        codes_i16[:, :, 2].transpose(1, 3, 0, 2, 4).reshape(num_experts, ht, local_it, wpt)
    )

    # rotations: [slots, E, 3, 32] -> [E, 3, slots, 32] -> [E, 3, I_local]
    rot_e = np.ascontiguousarray(rotations_np.transpose(1, 2, 0, 3), dtype=np.float16).reshape(
        num_experts, 3, local_inter
    )
    gate_svh_np = np.ascontiguousarray(rot_e[:, 0, :])
    up_svh_np = np.ascontiguousarray(rot_e[:, 1, :])
    down_suh_np = np.ascontiguousarray(rot_e[:, 2, :])

    return {
        "gate_proj.trellis": mx.array(gate_trellis),
        "gate_proj.suh": mx.array(gate_suh_np),
        "gate_proj.svh": mx.array(gate_svh_np),
        "up_proj.trellis": mx.array(up_trellis),
        "up_proj.suh": mx.array(up_suh_np),
        "up_proj.svh": mx.array(up_svh_np),
        "down_proj.trellis": mx.array(down_trellis),
        "down_proj.suh": mx.array(down_suh_np),
        "down_proj.svh": mx.array(down_svh_np),
    }


class EXL3Linear(nn.Module):
    """First-class EXL3 trellis-quantized dense linear module."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        *,
        bits: int = 2,
        codebook: str = LUT_E4M3,
        bias: bool = False,
    ):
        super().__init__()
        if input_dims % HAD_BLOCK != 0 or output_dims % HAD_BLOCK != 0:
            raise ValueError(
                f"EXL3Linear dimensions ({input_dims} -> {output_dims}) must align to {HAD_BLOCK}"
            )
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.bits = int(bits)
        self.codebook = normalize_codebook(codebook)

        wpt = 16 * self.bits
        self.trellis = mx.zeros((output_dims // 16, input_dims // 16, wpt), dtype=mx.int16)
        self.suh = mx.ones((input_dims,), dtype=mx.float16)
        self.svh = mx.ones((output_dims,), dtype=mx.float16)
        if bias:
            self.bias = mx.zeros((output_dims,), dtype=mx.float16)
        self.freeze()

    @property
    def num_logical_weights(self) -> int:
        n = self.input_dims * self.output_dims
        if "bias" in self:
            n += self.bias.size
        return n

    def __call__(self, x: mx.array) -> mx.array:
        return exl3_linear_forward(
            x,
            self["trellis"],
            self["suh"],
            self["svh"],
            bits=self.bits,
            codebook=self.codebook,
            bias=self.get("bias"),
        )


class EXL3SwitchLinear(nn.Module):
    """First-class EXL3 trellis-quantized routed expert SwitchLinear module."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        *,
        bits: int = 2,
        codebook: str = LUT_E4M3,
        bias: bool = False,
        pre_sharded_world: int = 1,
    ):
        super().__init__()
        if input_dims % HAD_BLOCK != 0 or output_dims % HAD_BLOCK != 0:
            raise ValueError(
                f"EXL3SwitchLinear dimensions ({input_dims} -> {output_dims}) must align to {HAD_BLOCK}"
            )
        self._input_dims = input_dims
        self._output_dims = output_dims
        self._num_experts = num_experts
        self.bits = int(bits)
        self.codebook = normalize_codebook(codebook)
        self._pre_sharded_world = int(pre_sharded_world)

        wpt = 16 * self.bits
        self.trellis = mx.zeros(
            (num_experts, output_dims // 16, input_dims // 16, wpt), dtype=mx.int16
        )
        self.suh = mx.ones((num_experts, input_dims), dtype=mx.float16)
        self.svh = mx.ones((num_experts, output_dims), dtype=mx.float16)
        if bias:
            self.bias = mx.zeros((num_experts, output_dims), dtype=mx.float16)
        self.freeze()

    @property
    def input_dims(self) -> int:
        return self.trellis.shape[2] * 16

    @property
    def output_dims(self) -> int:
        return self.trellis.shape[1] * 16

    @property
    def num_experts(self) -> int:
        return self.trellis.shape[0]

    @property
    def num_logical_weights(self) -> int:
        n = self.num_experts * self.output_dims * self.input_dims
        if "bias" in self:
            n += self.bias.size
        return n

    def shard_inplace(self, sharding: str, group: Optional[mx.distributed.Group] = None) -> None:
        group = group or mx.distributed.init()
        world = group.size()
        if world <= 1 or self._pre_sharded_world == world:
            return
        if self._pre_sharded_world not in (1, world):
            raise ValueError(
                f"EXL3SwitchLinear already pre-sharded for TP={self._pre_sharded_world}, "
                f"cannot shard for TP={world}"
            )
        rank = group.rank()
        if sharding == "all-to-sharded":
            if self.output_dims % (world * HAD_BLOCK) != 0:
                raise ValueError(
                    f"EXL3 output_dims={self.output_dims} cannot split into {HAD_BLOCK}-aligned "
                    f"partitions across TP={world}"
                )
            nt_local = self.trellis.shape[1] // world
            n_local = self.output_dims // world
            self.trellis = mx.contiguous(
                self.trellis[:, rank * nt_local : (rank + 1) * nt_local]
            )
            self.svh = mx.contiguous(self.svh[:, rank * n_local : (rank + 1) * n_local])
            if "bias" in self:
                self.bias = mx.contiguous(self.bias[:, rank * n_local : (rank + 1) * n_local])
        elif sharding == "sharded-to-all":
            if self.input_dims % (world * HAD_BLOCK) != 0:
                raise ValueError(
                    f"EXL3 input_dims={self.input_dims} cannot split into {HAD_BLOCK}-aligned "
                    f"partitions across TP={world}"
                )
            kt_local = self.trellis.shape[2] // world
            k_local = self.input_dims // world
            self.trellis = mx.contiguous(
                self.trellis[:, :, rank * kt_local : (rank + 1) * kt_local]
            )
            self.suh = mx.contiguous(self.suh[:, rank * k_local : (rank + 1) * k_local])
            if "bias" in self and rank != 0:
                self.bias = mx.zeros_like(self.bias)
        else:
            raise ValueError(f"Unsupported sharding mode {sharding!r}")
        self._input_dims = self.input_dims
        self._output_dims = self.output_dims
        self._pre_sharded_world = world

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        return exl3_switch_linear_forward(
            x,
            indices,
            self["trellis"],
            self["suh"],
            self["svh"],
            bits=self.bits,
            codebook=self.codebook,
            bias=self.get("bias"),
            sorted_indices=sorted_indices,
        )


class EXL3SwitchGLU(nn.Module):
    """First-class EXL3 trellis-quantized SwitchGLU module supporting ``TP`` slot sharding."""

    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        *,
        activation=SwiGLU(),
        bits: int = 2,
        codebook: str = LUT_E4M3,
        bias: bool = False,
        pre_sharded_world: int = 1,
    ):
        super().__init__()
        self.gate_proj = EXL3SwitchLinear(
            input_dims,
            hidden_dims,
            num_experts,
            bits=bits,
            codebook=codebook,
            bias=bias,
            pre_sharded_world=pre_sharded_world,
        )
        self.up_proj = EXL3SwitchLinear(
            input_dims,
            hidden_dims,
            num_experts,
            bits=bits,
            codebook=codebook,
            bias=bias,
            pre_sharded_world=pre_sharded_world,
        )
        self.down_proj = EXL3SwitchLinear(
            hidden_dims,
            input_dims,
            num_experts,
            bits=bits,
            codebook=codebook,
            bias=bias,
            pre_sharded_world=pre_sharded_world,
        )
        self.activation = activation

    def shard(self, group: Optional[mx.distributed.Group] = None) -> None:
        self.gate_proj.shard_inplace("all-to-sharded", group=group)
        self.up_proj.shard_inplace("all-to-sharded", group=group)
        self.down_proj.shard_inplace("sharded-to-all", group=group)

    def _fallback_forward(self, x: mx.array, indices: mx.array) -> mx.array:
        x_exp = mx.expand_dims(x, (-2, -3))
        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x_exp, idx, inv_order = _gather_sort(x_exp, indices)
        x_up = self.up_proj(x_exp, idx, sorted_indices=do_sort)
        x_gate = self.gate_proj(x_exp, idx, sorted_indices=do_sort)
        out = self.down_proj(
            self.activation(x_up, x_gate),
            idx,
            sorted_indices=do_sort,
        )
        if do_sort:
            out = _scatter_unsort(out, inv_order, indices.shape)
        return out.squeeze(-2)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        return exl3_switch_glu_forward(self, x, indices)

    def combine(self, x: mx.array, indices: mx.array, scores: mx.array) -> mx.array:
        return exl3_switch_glu_combine(self, x, indices, scores)


def _validate_exl3_dense_config(quantization_config: Dict[str, Any]) -> Tuple[Optional[str], bool]:
    """Validate ``dense_fp8`` / ``dense_native`` and return ``(dense_fp8_scope, dense_native)``."""
    dense_native = quantization_config.get("dense_native", False)
    if not isinstance(dense_native, bool):
        raise ValueError("EXL3 quantization_config.dense_native must be a bool")
    dense_fp8 = quantization_config.get("dense_fp8")
    if dense_native and dense_fp8 is not None:
        raise ValueError("EXL3 dense_native and dense_fp8 are mutually exclusive")

    if dense_native:
        native_cfg = quantization_config.get("dense_quantization_config")
        if not isinstance(native_cfg, dict):
            raise ValueError(
                "EXL3 dense_native requires dense_quantization_config mapping"
            )
        if native_cfg.get("quant_method") != "fp8":
            raise ValueError(
                f"EXL3 dense_native supports stock quant_method 'fp8', got {native_cfg.get('quant_method')!r}"
            )
        if native_cfg.get("activation_scheme") != "dynamic":
            raise ValueError(
                f"EXL3 dense_native requires dynamic FP8 activations, got {native_cfg.get('activation_scheme')!r}"
            )
        if native_cfg.get("weight_block_size") is None:
            raise ValueError("EXL3 dense_native requires block-FP8 weights")
        return None, True

    if dense_fp8 is None:
        return None, False

    if not isinstance(dense_fp8, dict) or dense_fp8.get("scheme") != DENSE_FP8_SCHEME:
        raise ValueError(
            f"EXL3 quantization_config.dense_fp8 must have scheme={DENSE_FP8_SCHEME!r}, got {dense_fp8!r}"
        )
    scope = dense_fp8.get("scope", DENSE_FP8_SCOPE_ALL)
    if scope not in DENSE_FP8_SCOPES:
        raise ValueError(
            f"EXL3 dense_fp8 scope must be one of {DENSE_FP8_SCOPES!r}, got {scope!r}"
        )
    return scope, False


def dequantize_exl3_dense_weights(
    weights: Dict[str, mx.array],
    quantization_config: Dict[str, Any],
) -> Dict[str, mx.array]:
    """Dequantize ``dense_fp8`` (``per_tensor_e4m3``) or ``dense_native`` block-FP8 dense weights to BF16."""
    dense_fp8_scope, dense_native = _validate_exl3_dense_config(quantization_config)
    if dense_fp8_scope is None and not dense_native:
        return weights

    out: Dict[str, mx.array] = {}
    if dense_fp8_scope is not None:
        scale_suffix = ".weight_scale"
        consumed_scales = set()
        for k, v in weights.items():
            if k.endswith(scale_suffix):
                continue
            scale_key = k[: -len(".weight")] + scale_suffix if k.endswith(".weight") else None
            if scale_key is not None and scale_key in weights:
                prefix = k[: -len(".weight")]
                if v.ndim != 2 or not dense_fp8_applies(
                    prefix, int(v.shape[1]), int(v.shape[0]), dense_fp8_scope
                ):
                    raise ValueError(
                        f"Unexpected EXL3 per-tensor FP8 scale {scale_key} outside scope={dense_fp8_scope!r}"
                    )
                scale = weights[scale_key].astype(mx.float32)
                out[k] = (mx.from_fp8(v, dtype=mx.float32) * scale).astype(mx.bfloat16)
                consumed_scales.add(scale_key)
            else:
                out[k] = v
        stray = [k for k in weights if k.endswith(scale_suffix) and k not in consumed_scales]
        if stray:
            raise ValueError(f"Unpaired EXL3 dense_fp8 weight_scale tensors: {stray[:4]}")
        return out

    # dense_native == True: block-FP8 (`weight` + `weight_scale_inv`), e.g. GLM-5.3 [128, 128]
    native_cfg = quantization_config["dense_quantization_config"]
    bs_r, bs_c = [int(x) for x in native_cfg["weight_block_size"]]
    inv_suffix = ".weight_scale_inv"
    consumed_inv = set()
    for k, v in weights.items():
        if k.endswith(inv_suffix):
            continue
        inv_key = k + "_scale_inv" if k.endswith(".weight") else None
        if inv_key is not None and inv_key in weights:
            scale_inv = weights[inv_key].astype(mx.float32)
            wf = mx.from_fp8(v, dtype=mx.float32)
            m, n = wf.shape
            pad_m = (-m) % bs_r
            pad_n = (-n) % bs_c
            if pad_m or pad_n:
                wf = mx.pad(wf, ((0, pad_m), (0, pad_n)))
            wf = wf.reshape((m + pad_m) // bs_r, bs_r, (n + pad_n) // bs_c, bs_c)
            wf = (wf * scale_inv[:, None, :, None]).reshape(m + pad_m, n + pad_n)
            out[k] = wf[:m, :n].astype(mx.bfloat16)
            consumed_inv.add(inv_key)
        else:
            out[k] = v
    stray_inv = [k for k in weights if k.endswith(inv_suffix) and k not in consumed_inv]
    if stray_inv:
        raise ValueError(f"Unpaired EXL3 dense_native weight_scale_inv tensors: {stray_inv[:4]}")
    return out


_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def apply_exl3_quantization(
    model: nn.Module,
    model_path: Path,
    weights: Dict[str, mx.array],
    quantization_config: Dict[str, Any],
    *,
    load_sidecars: bool = True,
    tensor_group: Optional[mx.distributed.Group] = None,
    pipeline_range: Optional[Tuple[int, int]] = None,
) -> Dict[str, mx.array]:
    """Replace MoE ``SwitchGLU`` modules with ``EXL3SwitchGLU`` and populate sidecar weights."""
    from mlx_lm.layers.moe import SwitchGLU
    from mlx.utils import tree_unflatten

    _validate_exl3_dense_config(quantization_config)
    manifest = read_exl3_manifest(model_path, quantization_config)

    tp_world = tensor_group.size() if tensor_group is not None else 1
    tp_rank = tensor_group.rank() if tensor_group is not None else 0
    first_slot, slot_count = plan_exl3_extent(
        manifest.num_slots,
        manifest.slot_channels,
        tp_world,
        tp_rank,
    )
    local_inter = slot_count * manifest.slot_channels

    moe_set = set(manifest.moe_layer_indices or manifest.layers.keys())
    replacements: List[Tuple[str, nn.Module]] = []
    matched_layers: List[Tuple[int, str]] = []

    for mod_path, mod in model.named_modules():
        if not isinstance(mod, SwitchGLU):
            continue
        m = _LAYER_IDX_RE.search(mod_path)
        if m is None:
            continue
        layer_idx = int(m.group(1))
        if layer_idx not in moe_set:
            continue
        if (
            mod.gate_proj.num_experts != manifest.num_experts
            or mod.gate_proj.input_dims != manifest.hidden_size
            or mod.gate_proj.output_dims != manifest.intermediate_size
        ):
            raise ValueError(
                f"EXL3 manifest geometry ({manifest.num_experts}, {manifest.hidden_size}, "
                f"{manifest.intermediate_size}) does not match {mod_path} "
                f"({mod.gate_proj.num_experts}, {mod.gate_proj.input_dims}, {mod.gate_proj.output_dims})"
            )
        exl3_glu = EXL3SwitchGLU(
            manifest.hidden_size,
            local_inter,
            manifest.num_experts,
            activation=mod.activation,
            bits=manifest.bits,
            codebook=manifest.codebook,
            bias="bias" in mod.gate_proj,
            pre_sharded_world=tp_world,
        )
        replacements.append((mod_path, exl3_glu))
        matched_layers.append((layer_idx, mod_path))

    if not replacements:
        raise ValueError(
            f"No SwitchGLU modules in model matched EXL3 manifest layers {sorted(moe_set)[:8]}"
        )

    model.update_modules(tree_unflatten(replacements))

    if not load_sidecars:
        return weights

    new_weights = dict(weights)
    for layer_idx, mod_path in matched_layers:
        if pipeline_range is not None and not (pipeline_range[0] <= layer_idx < pipeline_range[1]):
            continue
        layer_tensors = read_exl3_layer_tensors(
            model_path,
            manifest,
            layer_idx,
            first_slot=first_slot,
            slot_count=slot_count,
        )
        for rel_key, arr in layer_tensors.items():
            new_weights[f"{mod_path}.{rel_key}"] = arr
    return new_weights
