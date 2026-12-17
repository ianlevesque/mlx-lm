# Copyright © 2026 Apple Inc.

from functools import partial
import os
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

__all__ = [
    "PackedBF16LMHead",
    "_replicate_vocab_heads_enabled",
    "pack_bf16_weight",
    "unpack_bf16_weight",
]

GROUP = 128
HALF = GROUP // 2
WINDOW = 15


def _make_decode_gemv_kernel():
    if not mx.metal.is_available():
        return None
    # 8 SIMD groups per 256-thread threadgroup sharing xv[128] in threadgroup memory.
    # K must be a multiple of 128; coalesced byte reads across lanes.
    source = """
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5;
        uint row = threadgroup_position_in_grid.x * 8u + sg;
        uint batch_idx = threadgroup_position_in_grid.y;
        uint rows = uint(values_shape[0]);
        uint row_bytes = uint(values_shape[1]);
        uint K = (row_bytes * 2u) / 3u;
        uint groups = K / 128u;
        const device bfloat16_t* xv = x + size_t(batch_idx) * size_t(K);
        const device uint8_t* vals = values + size_t(row) * size_t(row_bytes);
        const device uint8_t* codes = vals + K;

        threadgroup float shared_x[128];
        float acc = 0.0f;
        uint b = uint(BASE_EXP);
        bool row_valid = (row < rows) && (batch_idx < uint(x_shape[0]));
        for (uint g = 0; g < groups; g++) {
            if (tid < 128u) {
                shared_x[tid] = float(xv[g * 128u + tid]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row_valid) {
                uint base_col = g * 128u;
                const device uint8_t* cptr = codes + g * 64u;
                for (uint j = lane; j < 64u; j += 32u) {
                    uint8_t cbyte = cptr[j];
                    uint code0 = cbyte & 0xFu;
                    uint code1 = cbyte >> 4;

                    uint col0 = base_col + j;
                    uint8_t low0 = vals[col0];
                    uint exp0 = (code0 == 0u) ? 0u : (code0 + b - 1u);
                    uint16_t bits0 = uint16_t(((uint(low0) & 0x80u) << 8) | (exp0 << 7) | (uint(low0) & 0x7Fu));
                    float w0 = float(as_type<bfloat16_t>(bits0));

                    uint col1 = base_col + 64u + j;
                    uint8_t low1 = vals[col1];
                    uint exp1 = (code1 == 0u) ? 0u : (code1 + b - 1u);
                    uint16_t bits1 = uint16_t(((uint(low1) & 0x80u) << 8) | (exp1 << 7) | (uint(low1) & 0x7Fu));
                    float w1 = float(as_type<bfloat16_t>(bits1));

                    acc = fma(w0, shared_x[j], acc);
                    acc = fma(w1, shared_x[64u + j], acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!row_valid) {
            return;
        }
        int exc_lo = row_offsets[row];
        int exc_hi = row_offsets[row + 1u];
        for (int e = exc_lo + int(lane); e < exc_hi; e += 32) {
            uint entry = uint(exception_entries[e]);
            uint col = entry >> 16;
            uint16_t bits = uint16_t(entry & 0xFFFFu);
            acc += float(as_type<bfloat16_t>(bits)) * float(xv[col]);
        }
        float total = simd_sum(acc);
        if (lane == 0u) {
            out[batch_idx * rows + row] = bfloat16_t(total);
        }
    """
    return mx.fast.metal_kernel(
        name="deepseek_v41_packed_bf16_gemv_v2",
        input_names=["x", "values", "row_offsets", "exception_entries"],
        output_names=["out"],
        source=source,
    )


def _make_unpack_kernel():
    if not mx.metal.is_available():
        return None
    source = """
        uint j = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        uint rows = uint(values_shape[0]);
        uint row_bytes = uint(values_shape[1]);
        uint K = (row_bytes * 2u) / 3u;
        uint half_cols = K / 2u;
        if (row >= rows || j >= half_cols) {
            return;
        }
        uint g = j >> 6;
        uint j64 = j & 63u;
        uint8_t cbyte = values[size_t(row) * size_t(row_bytes) + K + j];
        uint col0 = g * 128u + j64;
        uint col1 = col0 + 64u;
        uint b = uint(BASE_EXP);

        uint code0 = cbyte & 0xFu;
        uint8_t low0 = values[size_t(row) * size_t(row_bytes) + col0];
        uint exp0 = (code0 == 0u) ? 0u : (code0 + b - 1u);
        uint16_t bits0 = uint16_t(((uint(low0) & 0x80u) << 8) | (exp0 << 7) | (uint(low0) & 0x7Fu));

        uint code1 = cbyte >> 4;
        uint8_t low1 = values[size_t(row) * size_t(row_bytes) + col1];
        uint exp1 = (code1 == 0u) ? 0u : (code1 + b - 1u);
        uint16_t bits1 = uint16_t(((uint(low1) & 0x80u) << 8) | (exp1 << 7) | (uint(low1) & 0x7Fu));

        size_t out_row = size_t(row) * size_t(K);
        out[out_row + col0] = as_type<bfloat16_t>(bits0);
        out[out_row + col1] = as_type<bfloat16_t>(bits1);
    """
    return mx.fast.metal_kernel(
        name="deepseek_v41_packed_bf16_unpack",
        input_names=["values"],
        output_names=["out"],
        source=source,
    )


def _make_unpack_exc_kernel():
    if not mx.metal.is_available():
        return None
    # One SIMD group per row copies base and patches that row's sparse exceptions on GPU.
    source = """
        uint row = threadgroup_position_in_grid.x;
        uint lane = thread_position_in_threadgroup.x;
        uint rows = uint(base_shape[0]);
        uint cols = uint(base_shape[1]);
        if (row >= rows) {
            return;
        }
        size_t row_start = size_t(row) * size_t(cols);
        for (uint c = lane; c < cols; c += 32u) {
            out[row_start + c] = base[row_start + c];
        }
        threadgroup_barrier(mem_flags::mem_device);
        int exc_lo = row_offsets[row];
        int exc_hi = row_offsets[row + 1u];
        for (int e = exc_lo + int(lane); e < exc_hi; e += 32) {
            uint entry = uint(exception_entries[e]);
            uint col = entry >> 16;
            uint16_t bits = uint16_t(entry & 0xFFFFu);
            if (col < cols) {
                out[row_start + col] = as_type<bfloat16_t>(bits);
            }
        }
    """
    return mx.fast.metal_kernel(
        name="deepseek_v41_packed_bf16_apply_exc",
        input_names=["base", "row_offsets", "exception_entries"],
        output_names=["out"],
        source=source,
    )


def _make_decode_tiled_kernel():
    if not mx.metal.is_available():
        return None
    # Multi-row tiled 12-bit BF16 GEMV: reads each row's weight + exponent bytes
    # once and accumulates into BM batch registers, cutting LM-head memory traffic
    # by BMx during speculative verify & batched decode (2 <= M <= 16).
    source = """
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5;
        uint row = threadgroup_position_in_grid.x * 8u + sg;
        uint tile_m = threadgroup_position_in_grid.y;
        uint base_b = tile_m * uint(BM);
        uint M = uint(x_shape[0]);
        uint rows = uint(values_shape[0]);
        uint row_bytes = uint(values_shape[1]);
        uint K = (row_bytes * 2u) / 3u;
        uint groups = K / 128u;
        const device uint8_t* vals = values + size_t(row) * size_t(row_bytes);
        const device uint8_t* codes = vals + K;

        threadgroup float shared_x[BM][128];
        float acc[BM];
        for (uint r = 0u; r < uint(BM); r++) {
            acc[r] = 0.0f;
        }
        uint b = uint(BASE_EXP);
        bool row_valid = (row < rows);
        uint col_tid = tid & 127u;
        for (uint g = 0u; g < groups; g++) {
            for (uint r = tid >> 7; r < uint(BM); r += 2u) {
                uint bi = base_b + r;
                shared_x[r][col_tid] = (bi < M)
                    ? float(x[size_t(bi) * size_t(K) + g * 128u + col_tid])
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row_valid) {
                uint base_col = g * 128u;
                const device uint8_t* cptr = codes + g * 64u;
                for (uint j = lane; j < 64u; j += 32u) {
                    uint8_t cbyte = cptr[j];
                    uint code0 = cbyte & 0xFu;
                    uint code1 = cbyte >> 4;

                    uint col0 = base_col + j;
                    uint8_t low0 = vals[col0];
                    uint exp0 = (code0 == 0u) ? 0u : (code0 + b - 1u);
                    uint16_t bits0 = uint16_t(((uint(low0) & 0x80u) << 8) | (exp0 << 7) | (uint(low0) & 0x7Fu));
                    float w0 = float(as_type<bfloat16_t>(bits0));

                    uint col1 = base_col + 64u + j;
                    uint8_t low1 = vals[col1];
                    uint exp1 = (code1 == 0u) ? 0u : (code1 + b - 1u);
                    uint16_t bits1 = uint16_t(((uint(low1) & 0x80u) << 8) | (exp1 << 7) | (uint(low1) & 0x7Fu));
                    float w1 = float(as_type<bfloat16_t>(bits1));

                    for (uint r = 0u; r < uint(BM); r++) {
                        acc[r] = fma(w0, shared_x[r][j], acc[r]);
                        acc[r] = fma(w1, shared_x[r][64u + j], acc[r]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!row_valid) {
            return;
        }
        int exc_lo = row_offsets[row];
        int exc_hi = row_offsets[row + 1u];
        for (int e = exc_lo + int(lane); e < exc_hi; e += 32) {
            uint entry = uint(exception_entries[e]);
            uint col = entry >> 16;
            uint16_t bits = uint16_t(entry & 0xFFFFu);
            float w_exc = float(as_type<bfloat16_t>(bits));
            for (uint r = 0u; r < uint(BM); r++) {
                uint bi = base_b + r;
                if (bi < M) {
                    acc[r] += w_exc * float(x[size_t(bi) * size_t(K) + col]);
                }
            }
        }
        for (uint r = 0u; r < uint(BM); r++) {
            float total = simd_sum(acc[r]);
            uint bi = base_b + r;
            if (lane == 0u && bi < M) {
                out[size_t(bi) * size_t(rows) + size_t(row)] = bfloat16_t(total);
            }
        }
    """
    return mx.fast.metal_kernel(
        name="deepseek_v41_packed_bf16_gemm_tiled",
        input_names=["x", "values", "row_offsets", "exception_entries"],
        output_names=["out"],
        source=source,
    )


_decode_gemv_kernel = _make_decode_gemv_kernel()
_decode_tiled_kernel = _make_decode_tiled_kernel()
_unpack_kernel = _make_unpack_kernel()
_unpack_exc_kernel = _make_unpack_exc_kernel()


def pack_bf16_weight(
    weight: mx.array,
) -> tuple[mx.array, int, mx.array, mx.array]:
    """Losslessly pack a 2-D BF16 weight [N, K] (K % 128 == 0) to 12 bits/weight."""
    if weight.ndim != 2 or weight.shape[1] % GROUP != 0:
        raise ValueError(f"Expected 2-D weight with K % {GROUP} == 0, got {weight.shape}")
    out_features, in_features = map(int, weight.shape)
    bits = np.asarray(weight.astype(mx.bfloat16).view(mx.uint16))
    exps = (bits >> 7) & 0xFF
    hist = np.bincount(exps.ravel(), minlength=256).astype(np.int64)
    hist[0] = 0
    best_base = 1
    best_cov = -1
    for b in range(1, 256 - WINDOW + 1):
        cov = int(hist[b : b + WINDOW].sum())
        if cov > best_cov:
            best_cov = cov
            best_base = b

    in_window = (exps == 0) | ((exps >= best_base) & (exps < best_base + WINDOW))
    code = np.where((exps != 0) & in_window, exps - best_base + 1, 0).astype(np.uint8)
    low = np.where(
        in_window,
        ((bits >> 8) & 0x80) | (bits & 0x7F),
        0,
    ).astype(np.uint8)
    codes_g = code.reshape(out_features, in_features // GROUP, 2, HALF)
    packed_codes = (codes_g[:, :, 0, :] | (codes_g[:, :, 1, :] << 4)).reshape(
        out_features, in_features // 2
    )
    values = np.concatenate([low, packed_codes], axis=1)

    exc_mask = ~in_window
    row_counts = exc_mask.sum(axis=1, dtype=np.int32)
    row_offsets = np.zeros(out_features + 1, dtype=np.int32)
    np.cumsum(row_counts, out=row_offsets[1:])
    exc_rows, exc_cols = np.nonzero(exc_mask)
    if len(exc_rows):
        exc_entries = (
            (exc_cols.astype(np.uint32) << 16)
            | bits[exc_rows, exc_cols].astype(np.uint32)
        ).view(np.int32)
    else:
        exc_entries = np.zeros((1,), dtype=np.int32)

    return (
        mx.array(values, dtype=mx.uint8),
        best_base,
        mx.array(row_offsets, dtype=mx.int32),
        mx.array(exc_entries, dtype=mx.int32),
    )


def unpack_bf16_weight(
    values: mx.array,
    exponent_base: int,
    row_offsets: mx.array,
    exception_entries: mx.array,
    *,
    has_exceptions: Optional[bool] = None,
) -> mx.array:
    """Losslessly unpack 12-bit packed weights back to BF16 [N, K]."""
    rows, width = map(int, values.shape)
    k = (width * 2) // 3
    if rows == 0:
        return mx.zeros((0, k), dtype=mx.bfloat16)
    exc_flag = (
        has_exceptions
        if has_exceptions is not None
        else bool(int(row_offsets[-1].item()) > int(row_offsets[0].item()))
    )
    if _unpack_kernel is not None and mx.default_device() == mx.gpu:
        (out,) = _unpack_kernel(
            inputs=[values],
            template=[("BASE_EXP", int(exponent_base))],
            grid=(k // 2, rows, 1),
            threadgroup=(min(k // 2, 256), 1, 1),
            output_shapes=[(rows, k)],
            output_dtypes=[mx.bfloat16],
        )
        if exc_flag and _unpack_exc_kernel is not None:
            (out,) = _unpack_exc_kernel(
                inputs=[out, row_offsets, exception_entries],
                grid=(rows * 32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(rows, k)],
                output_dtypes=[mx.bfloat16],
            )
        return out

    vals_np = np.asarray(values)
    low = vals_np[:, :k].astype(np.uint16)
    codes = vals_np[:, k:].reshape(rows, k // GROUP, HALF).astype(np.uint16)
    c_lo = codes & 0xF
    c_hi = codes >> 4
    full_code = np.concatenate([c_lo, c_hi], axis=2).reshape(rows, k)
    exp = np.where(full_code == 0, 0, full_code + int(exponent_base) - 1).astype(
        np.uint16
    )
    bits = ((low & 0x80) << 8) | (exp << 7) | (low & 0x7F)
    if exc_flag:
        offsets_np = np.asarray(row_offsets, dtype=np.int32)
        entries_np = np.asarray(exception_entries, dtype=np.uint32)
        for r in range(rows):
            lo, hi = int(offsets_np[r]), int(offsets_np[r + 1])
            for e in range(lo, hi):
                entry = int(entries_np[e])
                bits[r, entry >> 16] = entry & 0xFFFF
    return mx.array(bits, dtype=mx.uint16).view(mx.bfloat16)


def _unpacked_lm_head_enabled() -> bool:
    return os.environ.get("MLX_DSV41_UNPACKED_LM_HEAD", "0") == "1"


def _replicate_vocab_heads_enabled() -> bool:
    return os.environ.get("MLX_DSV41_REPLICATE_VOCAB_HEADS", "0") == "1"


class PackedBF16LMHead(nn.Module):
    """Vocabulary head stored losslessly at 12 bits/weight, optionally TP-sharded."""

    def __init__(self, hidden_size: int, vocab_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.local_vocab_size = int(vocab_size)
        self.exponent_base = 120
        self.sharding_group: Optional[mx.distributed.Group] = None
        self._has_exceptions = False
        if _unpacked_lm_head_enabled():
            self.weight = mx.zeros(
                (self.local_vocab_size, self.hidden_size),
                dtype=mx.bfloat16,
            )
            self.row_offsets = mx.zeros((1,), dtype=mx.int32)
        else:
            self.weight = mx.zeros(
                (self.local_vocab_size, self.hidden_size + self.hidden_size // 2),
                dtype=mx.uint8,
            )
            self.row_offsets = mx.zeros((self.local_vocab_size + 1,), dtype=mx.int32)
        self.exception_entries = mx.zeros((1,), dtype=mx.int32)

    def refresh_exception_flag(self) -> None:
        """Cache whether this rank holds any BF16 exponent outliers (avoids per-step sync)."""
        self._has_exceptions = (
            self.local_vocab_size > 0
            and int(self.row_offsets[-1].item()) > int(self.row_offsets[0].item())
        )

    def load_bf16(self, weight: mx.array) -> None:
        if _unpacked_lm_head_enabled():
            self.weight = (
                weight if weight.dtype == mx.bfloat16 else weight.astype(mx.bfloat16)
            )
            self.row_offsets = mx.zeros((1,), dtype=mx.int32)
            self.exception_entries = mx.zeros((1,), dtype=mx.int32)
            self.local_vocab_size = int(weight.shape[0])
            self._has_exceptions = False
            return
        packed, base, offsets, entries = pack_bf16_weight(weight)
        self.weight = packed
        self.exponent_base = base
        self.row_offsets = offsets
        self.exception_entries = entries
        self.local_vocab_size = int(weight.shape[0])
        self.refresh_exception_flag()

    def _project_local(self, x_flat: mx.array) -> mx.array:
        m = x_flat.shape[0]
        if m == 0:
            return mx.zeros((0, self.local_vocab_size), dtype=x_flat.dtype)
        if self.weight.dtype != mx.uint8:
            w = (
                self.weight
                if self.weight.dtype == x_flat.dtype
                else self.weight.astype(x_flat.dtype)
            )
            return x_flat @ w.T
        if (
            _decode_gemv_kernel is not None
            and mx.default_device() == mx.gpu
            and m <= 32
            and self.hidden_size % GROUP == 0
        ):
            tgs_x = (self.local_vocab_size + 7) // 8
            if m == 1 or _decode_tiled_kernel is None:
                (logits,) = _decode_gemv_kernel(
                    inputs=[
                        mx.contiguous(x_flat.astype(mx.bfloat16)),
                        self.weight,
                        self.row_offsets,
                        self.exception_entries,
                    ],
                    template=[("BASE_EXP", int(self.exponent_base))],
                    grid=(tgs_x * 256, m, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(m, self.local_vocab_size)],
                    output_dtypes=[mx.bfloat16],
                )
            else:
                if m <= 4:
                    bm = 4
                elif m <= 8:
                    bm = 8
                elif m <= 16:
                    bm = 16
                elif m <= 24:
                    bm = 24
                else:
                    bm = 32
                tgs_y = (m + bm - 1) // bm
                (logits,) = _decode_tiled_kernel(
                    inputs=[
                        mx.contiguous(x_flat.astype(mx.bfloat16)),
                        self.weight,
                        self.row_offsets,
                        self.exception_entries,
                    ],
                    template=[("BASE_EXP", int(self.exponent_base)), ("BM", bm)],
                    grid=(tgs_x * 256, tgs_y, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(m, self.local_vocab_size)],
                    output_dtypes=[mx.bfloat16],
                )
            return logits.astype(x_flat.dtype)

        # Prefill: unpack in bounded row chunks on GPU without CPU synchronization.
        chunk_rows = 16384
        has_exc = self._has_exceptions
        if self.local_vocab_size <= chunk_rows:
            w = unpack_bf16_weight(
                self.weight,
                self.exponent_base,
                self.row_offsets,
                self.exception_entries,
                has_exceptions=has_exc,
            )
            return x_flat @ w.T
        parts = []
        for start in range(0, self.local_vocab_size, chunk_rows):
            end = min(self.local_vocab_size, start + chunk_rows)
            w_chunk = unpack_bf16_weight(
                self.weight[start:end],
                self.exponent_base,
                self.row_offsets[start : end + 1],
                self.exception_entries,
                has_exceptions=has_exc,
            )
            parts.append(x_flat @ w_chunk.T)
        return mx.concatenate(parts, axis=-1)

    def project_greedy_tokens(self, x: mx.array) -> mx.array:
        """Compute greedy argmax token IDs without gathering full vocab logits."""
        shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.hidden_size)
        m = x_flat.shape[0]
        if m == 0:
            return mx.zeros(shape, dtype=mx.int32)
        local_logits = self._project_local(x_flat)
        group = self.sharding_group
        if group is None or group.size() <= 1:
            valid = min(self.local_vocab_size, self.vocab_size)
            active = (
                local_logits
                if valid == self.local_vocab_size
                else local_logits[:, :valid]
            )
            return mx.argmax(active, axis=-1).astype(mx.int32).reshape(*shape)

        world = group.size()
        rank = group.rank()
        offset = rank * self.local_vocab_size
        valid = max(0, min(self.local_vocab_size, self.vocab_size - offset))
        if valid == 0:
            local_max_f32 = mx.full((m,), -float("inf"), dtype=mx.float32)
            global_idx = mx.full((m,), offset, dtype=mx.int32)
            pair = mx.stack([local_max_f32.view(mx.int32), global_idx], axis=-1)
        else:
            active = (
                local_logits
                if valid == self.local_vocab_size
                else local_logits[:, :valid]
            )
            local_max_f32, global_idx = _compiled_local_max_pair(active, offset)

        pair = mx.stack([local_max_f32.view(mx.int32), global_idx], axis=-1)

        gathered = mx.distributed.all_gather(pair, group=group).reshape(world, m, 2)
        if world == 2:
            winner = _compiled_resolve_greedy_tp2(
                gathered[0, :, 0].view(mx.float32),
                gathered[1, :, 0].view(mx.float32),
                gathered[0, :, 1],
                gathered[1, :, 1],
                self.vocab_size,
            )
        else:
            scores = gathered[:, :, 0].view(mx.float32)
            gidx = gathered[:, :, 1]
            winner = _resolve_gathered_greedy_winners(scores, gidx, self.vocab_size)
        return winner.reshape(*shape)

    @property
    def local_vocab_offset(self) -> int:
        group = self.sharding_group
        if group is None or group.size() <= 1:
            return 0
        return int(group.rank()) * int(self.local_vocab_size)

    def project_local_logits(self, x: mx.array) -> mx.array:
        """Compute un-gathered shard logits ``[..., local_vocab_size]``."""
        shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.hidden_size)
        if x_flat.shape[0] == 0:
            width = (
                self.local_vocab_size
                if self.sharding_group is not None and self.sharding_group.size() > 1
                else self.vocab_size
            )
            return mx.zeros((*shape, width), dtype=x.dtype)
        out = self._project_local(x_flat)
        if self.sharding_group is None or self.sharding_group.size() <= 1:
            out = out[:, : self.vocab_size]
            return out.reshape(*shape, self.vocab_size)
        return out.reshape(*shape, self.local_vocab_size)

    def __call__(self, x: mx.array) -> mx.array:
        shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.hidden_size)
        out = self._project_local(x_flat)
        if self.sharding_group is not None and self.sharding_group.size() > 1:
            world = self.sharding_group.size()
            gathered = mx.distributed.all_gather(out, group=self.sharding_group)
            out = (
                gathered.reshape(world, x_flat.shape[0], self.local_vocab_size)
                .transpose(1, 0, 2)
                .reshape(x_flat.shape[0], world * self.local_vocab_size)
            )
            out = out[:, : self.vocab_size]
        return out.reshape(*shape, self.vocab_size)


@partial(mx.compile, shapeless=True)
def _compiled_local_max_pair(
    active: mx.array, offset: int
) -> tuple[mx.array, mx.array]:
    """Compute local max score and offset global index for TP greedy reduction."""
    local_idx = mx.argmax(active, axis=-1).astype(mx.int32)
    local_max_f32 = mx.max(active, axis=-1).astype(mx.float32)
    return local_max_f32, local_idx + offset


@partial(mx.compile, shapeless=True)
def _compiled_resolve_greedy_tp2(
    s0: mx.array,
    s1: mx.array,
    i0: mx.array,
    i1: mx.array,
    vocab_size: int,
) -> mx.array:
    """Resolve TP=2 greedy winner ID with lowest-ID tie-break in one compiled kernel."""
    top = mx.maximum(s0, s1)
    sentinel = vocab_size + 1
    c0 = mx.where(s0 == top, i0, sentinel)
    c1 = mx.where(s1 == top, i1, sentinel)
    winner = mx.minimum(c0, c1).astype(mx.int32)
    return mx.where(winner <= vocab_size, winner, i0)


def _resolve_gathered_greedy_winners(
    scores: mx.array, gidx: mx.array, vocab_size: int
) -> mx.array:
    """Resolve global argmax from per-rank ``(score, global_id)`` with lowest-ID tie-break."""
    max_score = mx.max(scores, axis=0, keepdims=True)
    is_max = scores == max_score
    sentinel = vocab_size + 1
    winner = mx.min(mx.where(is_max, gidx, sentinel), axis=0).astype(mx.int32)
    return mx.where(winner <= vocab_size, winner, gidx[0])
