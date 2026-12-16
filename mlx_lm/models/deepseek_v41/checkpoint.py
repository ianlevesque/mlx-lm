# Copyright © 2026 Apple Inc.

from __future__ import annotations

import fcntl
import json
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.layers.moe import QuantizedSwitchLinear, SwitchLinear
from mlx_lm.models.deepseek_v41.engram import ResidentEngram, build_compressed_token_map
from mlx_lm.models.deepseek_v41.layers import fuse_quantized_projections
from mlx_lm.models.deepseek_v41.packed_bf16 import (
    PackedBF16LMHead,
    _replicate_vocab_heads_enabled,
)

__all__ = [
    "load_streaming",
    "sanitize",
]

_DROP_PREFIXES = ("vision.", "aligner.", "image_", "mtp.")
_EXPERT_KEY = r"(layers\.(\d+)|mtp\.(\d+))\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)"
_EXPERT_PROJ = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
_READ_CHUNK_BYTES = 16 << 20  # 16 MiB bounded pread chunks


def _rename(key: str) -> str:
    """Map one DeepSeek checkpoint name to its MLX name (sanitize path)."""
    if key == "head.weight":
        return "lm_head.weight"
    if key == "embed.weight":
        return "model.embed_tokens.weight"
    key = f"model.{key}"
    key = key.replace(".attn.", ".self_attn.")
    key = key.replace(".ffn.", ".mlp.")
    key = key.replace(".attn_norm.", ".input_layernorm.")
    key = key.replace(".ffn_norm.", ".post_attention_layernorm.")
    key = key.replace(".hc_attn_", ".attn_hc.")
    key = key.replace(".hc_ffn_", ".ffn_hc.")
    key = key.replace(".attn_sink", ".sinks")
    key = key.replace(".wq_a.", ".q_a_proj.")
    key = key.replace(".wq_b.", ".q_b_proj.")
    key = key.replace(".wkv.", ".kv_proj.")
    key = key.replace(".wgate.", ".gate_proj.")
    key = key.replace(".wo_a.", ".o_a_proj.")
    key = key.replace(".wo_b.", ".o_b_proj.")
    key = key.replace(".q_norm.", ".q_a_norm.")
    key = key.replace(".compressor.norm.", ".compressor.kv_norm.")
    key = key.replace(".indexer.wk.", ".indexer.k_proj.")
    key = key.replace(".gate.bias", ".gate.e_score_correction_bias")
    key = key.replace(".shared_experts.w1.", ".shared_experts.gate_proj.")
    key = key.replace(".shared_experts.w2.", ".shared_experts.down_proj.")
    key = key.replace(".shared_experts.w3.", ".shared_experts.up_proj.")
    return key


def _repack(weight: mx.array, scale: mx.array) -> tuple[mx.array, mx.array]:
    """Put an fp8 or fp4 weight and its ue8m0 scale in MLX's quantized layout."""
    if scale.dtype != mx.uint8:
        scale = (mx.log2(scale.astype(mx.float32)) + 127).astype(mx.uint8)
    if scale.shape[-2] != weight.shape[-2]:
        scale = mx.repeat(scale, 32, axis=-2)[..., : weight.shape[-2], :]
    return weight.view(mx.uint32), scale


def sanitize(model, weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """Rename in-memory checkpoint keys and keep fp8/fp4 weights packed."""
    if any(key.startswith("model.") for key in weights):
        return weights
    text = {
        key: value
        for key, value in weights.items()
        if not key.startswith(_DROP_PREFIXES) and ".engram." not in key
    }
    clean = {}
    experts = {}
    for key, value in text.items():
        expert = re.fullmatch(_EXPERT_KEY, key)
        if expert is not None:
            layer = int(expert.group(2))
            proj, kind = expert.group(5), expert.group(6)
            index = int(expert.group(4))
            rows = experts.setdefault((layer, proj), {})
            rows.setdefault(index, {})[kind] = value
            continue
        if key.endswith(".scale") and f"{key.removesuffix('.scale')}.weight" in text:
            continue
        if key.endswith(".gate.bias_vl"):
            clean[_rename(key.removesuffix(".bias_vl")) + ".bias_vl"] = value
            continue
        scale = None
        if key.endswith(".weight"):
            scale = text.get(f"{key.removesuffix('.weight')}.scale")
        name = _rename(key)
        if scale is not None:
            value, scale = _repack(value, scale)
        if name.endswith(".o_a_proj.weight"):
            value = value.reshape(model.args.o_groups, -1, value.shape[-1])
            if scale is not None:
                scale = scale.reshape(model.args.o_groups, -1, scale.shape[-1])
        clean[name] = value
        if scale is not None:
            clean[f"{name.removesuffix('weight')}scales"] = scale

    n_experts = model.args.n_routed_experts
    for (layer, proj), rows in experts.items():
        if len(rows) != n_experts:
            raise ValueError(
                f"Layer {layer} has {len(rows)} {proj} expert weights, "
                f"but the config declares {n_experts} experts."
            )
        parts = [rows[index] for index in sorted(rows)]
        name = f"model.layers.{layer}.mlp.experts.switch_mlp.{_EXPERT_PROJ[proj]}"
        value = mx.stack([part["weight"] for part in parts])
        if "scale" in parts[0]:
            scales = mx.stack([part["scale"] for part in parts])
            value, scales = _repack(value, scales)
            clean[f"{name}.scales"] = scales
        clean[f"{name}.weight"] = value
    return clean


@dataclass(frozen=True)
class _TensorMeta:
    shard_path: Path
    dtype: str
    shape: tuple[int, ...]
    file_offset: int
    nbytes: int


_SAFETENSORS_NP = {
    "F32": (np.float32, mx.float32, 4),
    "F16": (np.float16, mx.float16, 2),
    "BF16": (np.uint16, mx.bfloat16, 2),
    "I8": (np.uint8, mx.uint8, 1),
    "U8": (np.uint8, mx.uint8, 1),
    "F8_E4M3": (np.uint8, mx.uint8, 1),
    "F8_E8M0": (np.uint8, mx.uint8, 1),
}


def _enable_nocache(fd: int) -> None:
    if sys.platform == "darwin":
        try:
            fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
        except OSError:
            pass


@contextmanager
def _open_nocache(path: Path) -> Iterator[int]:
    fd = os.open(path, os.O_RDONLY)
    try:
        _enable_nocache(fd)
        yield fd
    finally:
        os.close(fd)


class _ShardPool:
    """Keeps open F_NOCACHE descriptors across shards during one load pass."""

    def __init__(self) -> None:
        self._fds: dict[Path, int] = {}

    def get(self, path: Path) -> int:
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            _enable_nocache(fd)
            self._fds[path] = fd
        return fd

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    out = bytearray()
    while len(out) < nbytes:
        chunk = os.pread(fd, min(_READ_CHUNK_BYTES, nbytes - len(out)), offset + len(out))
        if not chunk:
            raise OSError(f"Short pread at offset {offset + len(out)} (wanted {nbytes})")
        out.extend(chunk)
    return bytes(out)


def _pread_into(fd: int, dst: memoryview, nbytes: int, offset: int) -> None:
    done = 0
    while done < nbytes:
        take = min(_READ_CHUNK_BYTES, nbytes - done)
        chunk = os.pread(fd, take, offset + done)
        if not chunk:
            raise OSError(f"Short pread_into at offset {offset + done} (wanted {nbytes})")
        dst[done : done + len(chunk)] = chunk
        done += len(chunk)


def _index_safetensors(model_path: Path) -> dict[str, _TensorMeta]:
    index_file = model_path / "model.safetensors.index.json"
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text())["weight_map"]
        shard_files = sorted({model_path / name for name in weight_map.values()})
    else:
        shard_files = sorted(model_path.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")

    meta: dict[str, _TensorMeta] = {}
    for sf in shard_files:
        with _open_nocache(sf) as fd:
            hdr_len = int.from_bytes(_pread_exact(fd, 8, 0), "little")
            hdr = json.loads(_pread_exact(fd, hdr_len, 8).decode("utf-8"))
            data_base = 8 + hdr_len
            for key, info in hdr.items():
                if key == "__metadata__":
                    continue
                b0, b1 = info["data_offsets"]
                meta[key] = _TensorMeta(
                    shard_path=sf,
                    dtype=info["dtype"],
                    shape=tuple(int(d) for d in info["shape"]),
                    file_offset=data_base + int(b0),
                    nbytes=int(b1) - int(b0),
                )
    return meta


def _to_mx(buf: bytes | np.ndarray, st_dtype: str, shape: tuple[int, ...]) -> mx.array:
    np_dt, mx_dt, _ = _SAFETENSORS_NP[st_dtype]
    arr = np.frombuffer(buf, dtype=np_dt).reshape(shape).copy() if isinstance(buf, bytes) else buf.reshape(shape)
    out = mx.array(arr)
    return out.view(mx_dt) if st_dtype == "BF16" else out


def _read_full(pool: _ShardPool, t: _TensorMeta) -> mx.array:
    raw = _pread_exact(pool.get(t.shard_path), t.nbytes, t.file_offset)
    return _to_mx(raw, t.dtype, t.shape)


def _read_np(pool: _ShardPool, t: _TensorMeta) -> np.ndarray:
    np_dt, _, _ = _SAFETENSORS_NP[t.dtype]
    raw = _pread_exact(pool.get(t.shard_path), t.nbytes, t.file_offset)
    return np.frombuffer(raw, dtype=np_dt).reshape(t.shape).copy()


def _read_rows_np(pool: _ShardPool, t: _TensorMeta, r0: int, r1: int) -> np.ndarray:
    np_dt, _, elem_b = _SAFETENSORS_NP[t.dtype]
    cols = 1
    for d in t.shape[1:]:
        cols *= d
    row_b = cols * elem_b
    raw = _pread_exact(pool.get(t.shard_path), (r1 - r0) * row_b, t.file_offset + r0 * row_b)
    return np.frombuffer(raw, dtype=np_dt).reshape((r1 - r0, *t.shape[1:])).copy()


def _make_qlinear(
    w_np: np.ndarray,
    s_np: np.ndarray,
    *,
    group_size: int = 32,
    bits: int = 8,
    mode: str = "mxfp8",
) -> nn.QuantizedLinear:
    if s_np.shape[-2] != w_np.shape[-2]:
        s_np = np.repeat(s_np, 32, axis=-2)[..., : w_np.shape[-2], :]
    w_u32 = np.ascontiguousarray(w_np).view(np.uint32)
    s_u8 = np.ascontiguousarray(s_np, dtype=np.uint8)
    ql = nn.QuantizedLinear(32, 32, bias=False, group_size=group_size, bits=bits, mode=mode)
    ql.weight = mx.array(w_u32)
    ql.scales = mx.array(s_u8)
    return ql


def _load_linear_or_quant(
    pool: _ShardPool,
    w_meta: _TensorMeta,
    s_meta: Optional[_TensorMeta],
    *,
    shard_dim: Optional[int] = None,
    rank: int = 0,
    world: int = 1,
) -> nn.Module:
    if world > 1 and shard_dim == 0:
        out_rows = w_meta.shape[0]
        per = out_rows // world
        w_np = _read_rows_np(pool, w_meta, rank * per, (rank + 1) * per)
        if s_meta is not None:
            s_per = s_meta.shape[0] // world
            s_np = _read_rows_np(pool, s_meta, rank * s_per, (rank + 1) * s_per)
            return _make_qlinear(w_np, s_np, group_size=32, bits=8, mode="mxfp8")
    elif world > 1 and shard_dim == 1:
        in_cols = w_meta.shape[1]
        per = in_cols // world
        c0, c1 = rank * per, (rank + 1) * per
        w_np = np.ascontiguousarray(_read_np(pool, w_meta)[:, c0:c1])
        if s_meta is not None:
            s_per = s_meta.shape[1] // world
            sc0, sc1 = rank * s_per, (rank + 1) * s_per
            s_np = np.ascontiguousarray(_read_np(pool, s_meta)[:, sc0:sc1])
            return _make_qlinear(w_np, s_np, group_size=32, bits=8, mode="mxfp8")
    else:
        w_np = _read_np(pool, w_meta)
        if s_meta is not None:
            s_np = _read_np(pool, s_meta)
            return _make_qlinear(w_np, s_np, group_size=32, bits=8, mode="mxfp8")

    lin = nn.Linear(w_np.shape[1], w_np.shape[0], bias=False)
    lin.weight = _to_mx(w_np, w_meta.dtype, w_np.shape)
    return lin


def _load_switch_linear_mxfp8(
    pool: _ShardPool,
    w_meta: _TensorMeta,
    s_meta: Optional[_TensorMeta],
    groups: int,
    rank: int,
    world: int,
) -> nn.Module:
    out_total, in_dim = w_meta.shape
    per_group_rows = out_total // groups
    local_groups = groups // world
    r0 = rank * local_groups * per_group_rows
    r1 = (rank + 1) * local_groups * per_group_rows
    w_np = _read_rows_np(pool, w_meta, r0, r1).reshape(local_groups, per_group_rows, in_dim)
    if s_meta is not None:
        s_rows = s_meta.shape[0]
        s_per_group = s_rows // groups
        sr0 = rank * local_groups * s_per_group
        sr1 = (rank + 1) * local_groups * s_per_group
        s_np = _read_rows_np(pool, s_meta, sr0, sr1).reshape(
            local_groups, s_per_group, s_meta.shape[1]
        )
        if s_per_group != per_group_rows:
            s_np = np.repeat(s_np, 32, axis=-2)[:, :per_group_rows, :]
        sw = QuantizedSwitchLinear(32, 32, 1, bias=False, group_size=32, bits=8, mode="mxfp8")
        sw.weight = mx.array(np.ascontiguousarray(w_np).view(np.uint32))
        sw.scales = mx.array(np.ascontiguousarray(s_np, dtype=np.uint8))
        return sw

    sw_bf16 = SwitchLinear(in_dim, per_group_rows, local_groups, bias=False)
    sw_bf16.weight = _to_mx(w_np, w_meta.dtype, w_np.shape)
    return sw_bf16


def _load_experts_streaming(
    pool: _ShardPool,
    meta: dict[str, _TensorMeta],
    prefix_ckpt: str,
    switch_mlp: Any,
    n_experts: int,
    rank: int,
    world: int,
) -> set[str]:
    consumed: set[str] = set()
    e0_w1 = meta[f"{prefix_ckpt}.ffn.experts.0.w1.weight"]
    e0_w1_s = meta.get(f"{prefix_ckpt}.ffn.experts.0.w1.scale")
    e0_w2 = meta[f"{prefix_ckpt}.ffn.experts.0.w2.weight"]
    e0_w2_s = meta.get(f"{prefix_ckpt}.ffn.experts.0.w2.scale")

    is_quant = e0_w1.dtype == "I8" and e0_w1_s is not None
    full_inter, w1_in_b = e0_w1.shape
    local_inter = full_inter // world
    hidden_out, w2_in_b = e0_w2.shape
    w2_local_in_b = w2_in_b // world

    if is_quant:
        assert e0_w1_s is not None and e0_w2_s is not None
        w1_s_cols = e0_w1_s.shape[1]
        w2_s_cols = e0_w2_s.shape[1] // world

        w1_buf = mx.zeros((n_experts, local_inter, w1_in_b // 4), dtype=mx.uint32)
        w1_s_buf = mx.zeros((n_experts, local_inter, w1_s_cols), dtype=mx.uint8)
        w3_buf = mx.zeros((n_experts, local_inter, w1_in_b // 4), dtype=mx.uint32)
        w3_s_buf = mx.zeros((n_experts, local_inter, w1_s_cols), dtype=mx.uint8)
        w2_buf = mx.zeros((n_experts, hidden_out, w2_local_in_b // 4), dtype=mx.uint32)
        w2_s_buf = mx.zeros((n_experts, hidden_out, w2_s_cols), dtype=mx.uint8)
        mx.eval(w1_buf, w1_s_buf, w3_buf, w3_s_buf, w2_buf, w2_s_buf)

        mvs = {
            "w1_w": memoryview(w1_buf).cast("B"),
            "w1_s": memoryview(w1_s_buf).cast("B"),
            "w3_w": memoryview(w3_buf).cast("B"),
            "w3_s": memoryview(w3_s_buf).cast("B"),
            "w2_w": memoryview(w2_buf).cast("B"),
            "w2_s": memoryview(w2_s_buf).cast("B"),
        }
        w1_row_bytes = local_inter * w1_in_b
        w1_s_bytes = local_inter * w1_s_cols
        w1_src_row0 = rank * local_inter
        w2_row_stride = w2_in_b
        w2_c0 = rank * w2_local_in_b
        w2_c1 = (rank + 1) * w2_local_in_b
        w2_s_stride = e0_w2_s.shape[1]
        w2_sc0 = rank * w2_s_cols
        w2_sc1 = (rank + 1) * w2_s_cols

        for e in range(n_experts):
            for proj, mv_w_key, mv_s_key in (
                ("w1", "w1_w", "w1_s"),
                ("w3", "w3_w", "w3_s"),
            ):
                kw = f"{prefix_ckpt}.ffn.experts.{e}.{proj}.weight"
                ks = f"{prefix_ckpt}.ffn.experts.{e}.{proj}.scale"
                consumed.add(kw)
                consumed.add(ks)
                tm_w = meta[kw]
                tm_s = meta[ks]
                _pread_into(
                    pool.get(tm_w.shard_path),
                    mvs[mv_w_key][e * w1_row_bytes : (e + 1) * w1_row_bytes],
                    w1_row_bytes,
                    tm_w.file_offset + w1_src_row0 * w1_in_b,
                )
                _pread_into(
                    pool.get(tm_s.shard_path),
                    mvs[mv_s_key][e * w1_s_bytes : (e + 1) * w1_s_bytes],
                    w1_s_bytes,
                    tm_s.file_offset + w1_src_row0 * w1_s_cols,
                )

            kw2 = f"{prefix_ckpt}.ffn.experts.{e}.w2.weight"
            ks2 = f"{prefix_ckpt}.ffn.experts.{e}.w2.scale"
            consumed.add(kw2)
            consumed.add(ks2)
            tm_w2 = meta[kw2]
            tm_s2 = meta[ks2]
            if world == 1:
                _pread_into(
                    pool.get(tm_w2.shard_path),
                    mvs["w2_w"][e * hidden_out * w2_local_in_b : (e + 1) * hidden_out * w2_local_in_b],
                    hidden_out * w2_local_in_b,
                    tm_w2.file_offset,
                )
                _pread_into(
                    pool.get(tm_s2.shard_path),
                    mvs["w2_s"][e * hidden_out * w2_s_cols : (e + 1) * hidden_out * w2_s_cols],
                    hidden_out * w2_s_cols,
                    tm_s2.file_offset,
                )
            else:
                raw_w2 = np.frombuffer(
                    _pread_exact(pool.get(tm_w2.shard_path), tm_w2.nbytes, tm_w2.file_offset),
                    dtype=np.uint8,
                ).reshape(hidden_out, w2_row_stride)
                raw_s2 = np.frombuffer(
                    _pread_exact(pool.get(tm_s2.shard_path), tm_s2.nbytes, tm_s2.file_offset),
                    dtype=np.uint8,
                ).reshape(hidden_out, w2_s_stride)
                w2_slice_bytes = hidden_out * w2_local_in_b
                w2_s_bytes = hidden_out * w2_s_cols
                mvs["w2_w"][e * w2_slice_bytes : (e + 1) * w2_slice_bytes] = np.ascontiguousarray(
                    raw_w2[:, w2_c0:w2_c1]
                ).tobytes()
                mvs["w2_s"][e * w2_s_bytes : (e + 1) * w2_s_bytes] = np.ascontiguousarray(
                    raw_s2[:, w2_sc0:w2_sc1]
                ).tobytes()

        for proj_name, wb, sb in (
            ("gate_proj", w1_buf, w1_s_buf),
            ("up_proj", w3_buf, w3_s_buf),
            ("down_proj", w2_buf, w2_s_buf),
        ):
            sw = QuantizedSwitchLinear(32, 32, 1, bias=False, group_size=32, bits=4, mode="mxfp4")
            sw.weight = wb
            sw.scales = sb
            setattr(switch_mlp, proj_name, sw)
    else:
        # Unquantized (BF16/F32) synthetic test checkpoint fallback.
        w1_list, w3_list, w2_list = [], [], []
        for e in range(n_experts):
            for proj, dst in (("w1", w1_list), ("w3", w3_list)):
                k = f"{prefix_ckpt}.ffn.experts.{e}.{proj}.weight"
                consumed.add(k)
                dst.append(_read_rows_np(pool, meta[k], rank * local_inter, (rank + 1) * local_inter))
            k2 = f"{prefix_ckpt}.ffn.experts.{e}.w2.weight"
            consumed.add(k2)
            full_w2 = _read_np(pool, meta[k2])
            c0, c1 = rank * local_inter, (rank + 1) * local_inter
            w2_list.append(np.ascontiguousarray(full_w2[:, c0:c1]))
        for proj_name, arr_list, sw_mod in (
            ("gate_proj", w1_list, switch_mlp.gate_proj),
            ("up_proj", w3_list, switch_mlp.up_proj),
            ("down_proj", w2_list, switch_mlp.down_proj),
        ):
            stacked = np.stack(arr_list, axis=0)
            new_sw = SwitchLinear(stacked.shape[2], stacked.shape[1], n_experts, bias=False)
            new_sw.weight = _to_mx(stacked, e0_w1.dtype, stacked.shape)
            setattr(switch_mlp, proj_name, new_sw)
    return consumed


def _load_engram_layer(
    pool: _ShardPool,
    meta: dict[str, _TensorMeta],
    prefix_ckpt: str,
    engram: ResidentEngram,
) -> set[str]:
    consumed: set[str] = set()
    kw = f"{prefix_ckpt}.engram.embed.weight"
    ks = f"{prefix_ckpt}.engram.embed.scale"
    consumed.update({kw, ks})
    tm_w = meta[kw]
    tm_s = meta[ks]

    w_arr = mx.zeros((engram.local_rows, 256), dtype=mx.uint8)
    s_arr = mx.zeros((engram.local_rows, 8), dtype=mx.uint8)
    mx.eval(w_arr, s_arr)
    mv_w = memoryview(w_arr).cast("B")
    mv_s = memoryview(s_arr).cast("B")

    dst_row = 0
    for c in engram.local_cols:
        g_off = engram.global_offsets[c]
        rows = engram.global_primes[c]
        w_bytes = rows * 256
        s_bytes = rows * 8
        _pread_into(
            pool.get(tm_w.shard_path),
            mv_w[dst_row * 256 : (dst_row + rows) * 256],
            w_bytes,
            tm_w.file_offset + g_off * 256,
        )
        _pread_into(
            pool.get(tm_s.shard_path),
            mv_s[dst_row * 8 : (dst_row + rows) * 8],
            s_bytes,
            tm_s.file_offset + g_off * 8,
        )
        dst_row += rows
    engram.embed.weight = w_arr
    engram.embed.scale = s_arr

    kq = f"{prefix_ckpt}.engram.q_weight"
    kk = f"{prefix_ckpt}.engram.k_weight"
    consumed.update({kq, kk})
    engram.q_weight = _read_full(pool, meta[kq])
    engram.k_weight = _read_full(pool, meta[kk])

    kwkv = f"{prefix_ckpt}.engram.wkv.weight"
    kwkvs = f"{prefix_ckpt}.engram.wkv.scale"
    consumed.add(kwkv)
    tm_wkv = meta[kwkv]
    wkv_full = _read_np(pool, tm_wkv)
    wkv_cols = np.concatenate(
        [wkv_full[:, c * 256 : (c + 1) * 256] for c in engram.local_cols], axis=1
    )
    del wkv_full
    if kwkvs in meta:
        consumed.add(kwkvs)
        s_full = _read_np(pool, meta[kwkvs])
        s_cols = np.concatenate(
            [s_full[:, c * 8 : (c + 1) * 8] for c in engram.local_cols], axis=1
        )
        del s_full
        engram.wkv = _make_qlinear(wkv_cols, s_cols, group_size=32, bits=8, mode="mxfp8")
    else:
        lin = nn.Linear(wkv_cols.shape[1], wkv_cols.shape[0], bias=False)
        lin.weight = _to_mx(wkv_cols, tm_wkv.dtype, wkv_cols.shape)
        engram.wkv = lin
    return consumed


def _load_decoder_layer_common(
    pool: _ShardPool,
    meta: dict[str, _TensorMeta],
    prefix_ckpt: str,
    layer: Any,
    args: Any,
    *,
    is_mtp: bool,
    rank: int,
    world: int,
    tensor_group: Optional[mx.distributed.Group],
) -> set[str]:
    consumed: set[str] = set()

    def take(name: str) -> mx.array:
        k = f"{prefix_ckpt}.{name}"
        consumed.add(k)
        return _read_full(pool, meta[k])

    layer.input_layernorm.weight = take("attn_norm.weight")
    layer.post_attention_layernorm.weight = take("ffn_norm.weight")
    layer.attn_hc.base = take("hc_attn_base")
    layer.attn_hc.fn = take("hc_attn_fn")
    layer.attn_hc.scale = take("hc_attn_scale")
    layer.ffn_hc.base = take("hc_ffn_base")
    layer.ffn_hc.fn = take("hc_ffn_fn")
    layer.ffn_hc.scale = take("hc_ffn_scale")

    attn = layer.self_attn
    attn.q_a_norm.weight = take("attn.q_norm.weight")
    attn.kv_norm.weight = take("attn.kv_norm.weight")

    sink_k = f"{prefix_ckpt}.attn.attn_sink"
    consumed.add(sink_k)
    full_sinks = _read_full(pool, meta[sink_k])
    if world > 1:
        local_heads = attn.num_heads // world
        attn.num_heads = local_heads
        attn.o_groups //= world
        attn._group_ids = mx.arange(attn.o_groups)[None]
        attn.sharding_group = tensor_group
        attn.sinks = full_sinks[rank * local_heads : (rank + 1) * local_heads]
    else:
        attn.sinks = full_sinks

    def load_lin(sub: str, shard_dim: Optional[int] = None) -> nn.Module:
        kw = f"{prefix_ckpt}.{sub}.weight"
        ks = f"{prefix_ckpt}.{sub}.scale"
        consumed.add(kw)
        sm = meta.get(ks)
        if sm is not None:
            consumed.add(ks)
        return _load_linear_or_quant(
            pool, meta[kw], sm, shard_dim=shard_dim, rank=rank, world=world
        )

    attn.q_a_proj = load_lin("attn.wq_a", None)
    attn.q_b_proj = load_lin("attn.wq_b", 0)
    attn.kv_proj = load_lin("attn.wkv", None)
    attn.o_b_proj = load_lin("attn.wo_b", 1)

    k_woa_w = f"{prefix_ckpt}.attn.wo_a.weight"
    k_woa_s = f"{prefix_ckpt}.attn.wo_a.scale"
    consumed.add(k_woa_w)
    sm_woa = meta.get(k_woa_s)
    if sm_woa is not None:
        consumed.add(k_woa_s)
    attn.o_a_proj = _load_switch_linear_mxfp8(
        pool, meta[k_woa_w], sm_woa, args.o_groups, rank, world
    )

    if getattr(attn, "is_kv_source", False):
        attn.compressor.kv_norm.weight = take("attn.compressor.norm.weight")
        attn.compressor.kv_proj.weight = take("attn.compressor.wkv.weight")
        if attn.compressor.ratio > 1:
            attn.compressor.gate_proj.weight = take("attn.compressor.wgate.weight")

    if getattr(attn, "is_index_source", False):
        attn.indexer.weights_proj.weight = take("attn.indexer.weights_proj.weight")
        attn.indexer.q_b_proj = load_lin("attn.indexer.wq_b", None)
        if getattr(attn, "is_kv_source", False):
            attn.indexer.k_proj.weight = take("attn.indexer.wk.weight")
            attn.indexer.k_norm.weight = take("attn.indexer.k_norm.weight")

    if layer.engram is not None:
        consumed.update(_load_engram_layer(pool, meta, prefix_ckpt, layer.engram))

    moe = layer.mlp
    moe.sharding_group = tensor_group
    moe.gate.weight = take("ffn.gate.weight")
    moe.gate.e_score_correction_bias = take("ffn.gate.bias")
    k_bvl = f"{prefix_ckpt}.ffn.gate.bias_vl"
    if k_bvl in meta:
        consumed.add(k_bvl)
        if moe.gate.bias_vl is not None:
            moe.gate.bias_vl = _read_full(pool, meta[k_bvl])

    moe.shared_experts.gate_proj = load_lin("ffn.shared_experts.w1", 0)
    moe.shared_experts.up_proj = load_lin("ffn.shared_experts.w3", 0)
    moe.shared_experts.down_proj = load_lin("ffn.shared_experts.w2", 1)

    n_exp = args.dspark_n_routed_experts if is_mtp else args.n_routed_experts
    consumed.update(
        _load_experts_streaming(
            pool, meta, prefix_ckpt, moe.experts.switch_mlp, n_exp, rank, world
        )
    )
    return consumed


def load_streaming(
    model_cls: Any,
    model_path: Path,
    config: dict[str, Any],
    *,
    tensor_group: Optional[mx.distributed.Group] = None,
) -> Any:
    """Stream-load published DeepSeek-V4.1 checkpoint shards with F_NOCACHE & TP=2 slicing."""
    model_path = Path(model_path)
    meta = _index_safetensors(model_path)
    if any(k.startswith("model.") for k in meta):
        # Converted MLX checkpoint fallback: delegate via in-memory load + sanitize.
        weights: dict[str, mx.array] = {}
        for sf in sorted({tm.shard_path for tm in meta.values()}):
            weights.update(mx.load(str(sf)))
        args = model_cls.model_args.from_dict(config)
        model = model_cls(args)
        model.load_weights(list(weights.items()))
        if tensor_group is not None:
            model.shard(tensor_group)
        fuse_quantized_projections(model)
        return model

    rank = tensor_group.rank() if tensor_group is not None else 0
    world = tensor_group.size() if tensor_group is not None else 1
    args = model_cls.model_args.from_dict(config)
    model = model_cls(args, tensor_group=tensor_group)

    consumed: set[str] = set()
    pool = _ShardPool()
    try:
        # 1. Top-level embeddings, norm, LM head (sharded vocab across TP).
        consumed.update({"embed.weight", "norm.weight", "head.weight"})
        model.model.embed_tokens.weight = _read_full(pool, meta["embed.weight"])
        model.model.norm.weight = _read_full(pool, meta["norm.weight"])

        head_tm = meta["head.weight"]
        replicate_vocab = _replicate_vocab_heads_enabled()
        if isinstance(model.lm_head, PackedBF16LMHead):
            if not replicate_vocab and world > 1 and args.vocab_size % world == 0:
                per_v = args.vocab_size // world
                head_arr = _to_mx(
                    _read_rows_np(pool, head_tm, rank * per_v, (rank + 1) * per_v),
                    head_tm.dtype,
                    (per_v, args.hidden_size),
                )
            else:
                head_arr = _read_full(pool, head_tm)
            model.lm_head.load_bf16(head_arr)
            if replicate_vocab:
                model.lm_head.sharding_group = None
            del head_arr
        else:
            if not replicate_vocab and world > 1 and args.vocab_size % world == 0:
                per_v = args.vocab_size // world
                head_arr = _to_mx(
                    _read_rows_np(pool, head_tm, rank * per_v, (rank + 1) * per_v),
                    head_tm.dtype,
                    (per_v, args.hidden_size),
                )
                model.lm_head = nn.Linear(
                    args.hidden_size, per_v, bias=False
                )
                model.lm_head.weight = head_arr
            else:
                model.lm_head.weight = _read_full(pool, head_tm)

        # 2. Vision tower & aligner (if enabled).
        if args.has_vision:
            for k_src, attr in (
                ("image_start", "image_start"),
                ("image_end", "image_end"),
                ("image_newline", "image_newline"),
            ):
                if k_src in meta:
                    consumed.add(k_src)
                    setattr(model, attr, _read_full(pool, meta[k_src]))
            for prefix_name, mod in (("w1", model.aligner.w1), ("w2", model.aligner.w2)):
                for part in ("weight", "bias"):
                    k = f"aligner.{prefix_name}.{part}"
                    if k in meta:
                        consumed.add(k)
                        setattr(mod, part, _read_full(pool, meta[k]))
            if "vision.norm.weight" in meta:
                consumed.add("vision.norm.weight")
                model.vision.norm.weight = _read_full(pool, meta["vision.norm.weight"])
            for part in ("weight", "bias"):
                k = f"vision.patch_embed.proj.{part}"
                if k in meta:
                    consumed.add(k)
                    setattr(model.vision.patch_embed.proj, part, _read_full(pool, meta[k]))
            for b_idx, blk in enumerate(model.vision.blocks):
                bp = f"vision.blocks.{b_idx}"
                for k_tail, target, attr in (
                    ("norm1.weight", blk.norm1, "weight"),
                    ("norm2.weight", blk.norm2, "weight"),
                    ("attn.wqkv.weight", blk.attn.wqkv, "weight"),
                    ("attn.wqkv.bias", blk.attn.wqkv, "bias"),
                    ("attn.wo.weight", blk.attn.wo, "weight"),
                    ("attn.wo.bias", blk.attn.wo, "bias"),
                    ("mlp.w1.weight", blk.mlp.w1, "weight"),
                    ("mlp.w2.weight", blk.mlp.w2, "weight"),
                ):
                    k = f"{bp}.{k_tail}"
                    if k in meta:
                        consumed.add(k)
                        setattr(target, attr, _read_full(pool, meta[k]))

        # 3. Transformer layers (evaluate per layer so peak RSS stays bounded).
        for i, layer in enumerate(model.model.layers):
            consumed.update(
                _load_decoder_layer_common(
                    pool,
                    meta,
                    f"layers.{i}",
                    layer,
                    args,
                    is_mtp=False,
                    rank=rank,
                    world=world,
                    tensor_group=tensor_group,
                )
            )
            mx.eval(layer.parameters())

        # 4. Embedded DSpark MTP.{0,1,2}.
        if args.has_dspark and hasattr(model, "mtp"):
            mtp = model.mtp
            for k_name, fn in (
                ("mtp.0.main_norm.weight", lambda arr: setattr(mtp.main_norm, "weight", arr)),
                ("mtp.2.norm.weight", lambda arr: setattr(mtp.norm, "weight", arr)),
                (
                    "mtp.2.confidence_head.proj.weight",
                    lambda arr: setattr(mtp.confidence_head.proj, "weight", arr.astype(mx.float32)),
                ),
                ("mtp.2.markov_head.embed.weight", lambda arr: setattr(mtp.markov_head.embed, "weight", arr)),
            ):
                if k_name in meta:
                    consumed.add(k_name)
                    fn(_read_full(pool, meta[k_name]))
            kmh = "mtp.2.markov_head.head.weight"
            if kmh in meta:
                consumed.add(kmh)
                tmh = meta[kmh]
                if not replicate_vocab and world > 1 and args.vocab_size % world == 0:
                    per_v = args.vocab_size // world
                    mtp.markov_head.head = nn.Linear(
                        tmh.shape[1], per_v, bias=False
                    )
                    mtp.markov_head.head.weight = _to_mx(
                        _read_rows_np(pool, tmh, rank * per_v, (rank + 1) * per_v),
                        tmh.dtype,
                        (per_v, tmh.shape[1]),
                    )
                else:
                    mtp.markov_head.head.weight = _read_full(pool, tmh)
            kw_mp = "mtp.0.main_proj.weight"
            ks_mp = "mtp.0.main_proj.scale"
            if kw_mp in meta:
                consumed.add(kw_mp)
                sm_mp = meta.get(ks_mp)
                if sm_mp is not None:
                    consumed.add(ks_mp)
                mtp.main_proj = _load_linear_or_quant(
                    pool,
                    meta[kw_mp],
                    sm_mp,
                    shard_dim=None,
                    rank=0,
                    world=1,
                )
            for m_idx, m_layer in enumerate(mtp.layers):
                consumed.update(
                    _load_decoder_layer_common(
                        pool,
                        meta,
                        f"mtp.{m_idx}",
                        m_layer,
                        args,
                        is_mtp=True,
                        rank=rank,
                        world=world,
                        tensor_group=tensor_group,
                    )
                )
                mx.eval(m_layer.parameters())
            mx.eval(mtp.parameters())

        # 5. Compressed tokenizer lookup for Engram hashing.
        if args.has_engram and model.model._engram_token_map is None:
            tok_json = model_path / "tokenizer.json"
            if tok_json.is_file():
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(str(tok_json))
                lookup, compressed_size = build_compressed_token_map(tok)
                if compressed_size != args.engram_compressed_vocab_size:
                    raise ValueError(
                        f"Tokenizer compressed vocab {compressed_size} != config {args.engram_compressed_vocab_size}"
                    )
                model.model._engram_token_map = mx.array(lookup, dtype=mx.int64)
                mx.eval(model.model._engram_token_map)
    finally:
        pool.close()

    unhandled = sorted(set(meta) - consumed)
    if unhandled:
        sample = ", ".join(unhandled[:10])
        raise ValueError(
            f"Unhandled DeepSeek-V4.1 checkpoint tensors ({len(unhandled)}): {sample}"
        )

    model._is_tp_sharded = world > 1
    fuse_quantized_projections(model)
    mx.eval(model.parameters())
    return model
