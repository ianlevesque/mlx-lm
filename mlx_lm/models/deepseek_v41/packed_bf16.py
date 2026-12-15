# Copyright © 2026 Apple Inc.

from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

__all__ = [
    "PackedBF16LMHead",
    "pack_bf16_weight",
    "unpack_bf16_weight",
]

GROUP = 128
HALF = GROUP // 2
WINDOW = 15


def _make_decode_gemv_kernel():
    if not mx.metal.is_available():
        return None
    # One SIMD group (32 threads) accumulates one output vocabulary row over K.
    # K must be a multiple of 128; each thread decodes 4-wide chunks separated by stride.
    source = """
        uint row = threadgroup_position_in_grid.x;
        uint batch_idx = threadgroup_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        if (row >= uint(values_shape[0]) || batch_idx >= uint(x_shape[0])) {
            return;
        }
        uint row_bytes = uint(values_shape[1]);
        uint K = (row_bytes * 2u) / 3u;
        uint groups = K / 128u;
        const device uint8_t* vals = values + size_t(row) * size_t(row_bytes);
        const device uint8_t* codes = vals + K;
        const device bfloat16_t* xv = x + size_t(batch_idx) * size_t(K);

        float acc = 0.0f;
        uint b = uint(BASE_EXP);
        for (uint g = 0; g < groups; g++) {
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

                acc = fma(w0, float(xv[col0]), acc);
                acc = fma(w1, float(xv[col1]), acc);
            }
        }
        if (lane == 0u) {
            int exc_lo = row_offsets[row];
            int exc_hi = row_offsets[row + 1u];
            for (int e = exc_lo; e < exc_hi; e++) {
                uint entry = uint(exception_entries[e]);
                uint col = entry >> 16;
                uint16_t bits = uint16_t(entry & 0xFFFFu);
                acc += float(as_type<bfloat16_t>(bits)) * float(xv[col]);
            }
        }
        float total = simd_sum(acc);
        if (lane == 0u) {
            out[batch_idx * uint(values_shape[0]) + row] = bfloat16_t(total);
        }
    """
    return mx.fast.metal_kernel(
        name="deepseek_v41_packed_bf16_gemv",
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


_decode_gemv_kernel = _make_decode_gemv_kernel()
_unpack_kernel = _make_unpack_kernel()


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
) -> mx.array:
    """Losslessly unpack 12-bit packed weights back to BF16 [N, K]."""
    rows, width = map(int, values.shape)
    k = (width * 2) // 3
    exc_total = int(row_offsets[-1].item()) if rows > 0 else 0
    if _unpack_kernel is not None and mx.default_device() == mx.gpu and rows > 0:
        (out,) = _unpack_kernel(
            inputs=[values],
            template=[("BASE_EXP", int(exponent_base))],
            grid=(k // 2, rows, 1),
            threadgroup=(min(k // 2, 256), 1, 1),
            output_shapes=[(rows, k)],
            output_dtypes=[mx.bfloat16],
        )
        if exc_total > 0:
            offsets_np = np.asarray(row_offsets, dtype=np.int32)
            entries_np = np.asarray(exception_entries, dtype=np.uint32)
            exc_r: list[int] = []
            exc_c: list[int] = []
            exc_b: list[int] = []
            for r in range(rows):
                lo, hi = int(offsets_np[r]), int(offsets_np[r + 1])
                for e in range(lo, hi):
                    entry = int(entries_np[e])
                    exc_r.append(r)
                    exc_c.append(entry >> 16)
                    exc_b.append(entry & 0xFFFF)
            if exc_r:
                bits_u16 = out.view(mx.uint16)
                bits_u16[mx.array(exc_r, dtype=mx.int32), mx.array(exc_c, dtype=mx.int32)] = mx.array(
                    exc_b, dtype=mx.uint16
                )
                out = bits_u16.view(mx.bfloat16)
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
    if exc_total > 0:
        offsets_np = np.asarray(row_offsets, dtype=np.int32)
        entries_np = np.asarray(exception_entries, dtype=np.uint32)
        for r in range(rows):
            lo, hi = int(offsets_np[r]), int(offsets_np[r + 1])
            for e in range(lo, hi):
                entry = int(entries_np[e])
                bits[r, entry >> 16] = entry & 0xFFFF
    return mx.array(bits, dtype=mx.uint16).view(mx.bfloat16)


class PackedBF16LMHead(nn.Module):
    """Vocabulary head stored losslessly at 12 bits/weight, optionally TP-sharded."""

    def __init__(self, hidden_size: int, vocab_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.local_vocab_size = int(vocab_size)
        self.exponent_base = 120
        self.sharding_group: Optional[mx.distributed.Group] = None
        self.weight = mx.zeros(
            (self.local_vocab_size, self.hidden_size + self.hidden_size // 2),
            dtype=mx.uint8,
        )
        self.row_offsets = mx.zeros((self.local_vocab_size + 1,), dtype=mx.int32)
        self.exception_entries = mx.zeros((1,), dtype=mx.int32)

    def load_bf16(self, weight: mx.array) -> None:
        packed, base, offsets, entries = pack_bf16_weight(weight)
        self.weight = packed
        self.exponent_base = base
        self.row_offsets = offsets
        self.exception_entries = entries
        self.local_vocab_size = int(weight.shape[0])

    def _project_local(self, x_flat: mx.array) -> mx.array:
        m = x_flat.shape[0]
        if m == 0:
            return mx.zeros((0, self.local_vocab_size), dtype=x_flat.dtype)
        if (
            _decode_gemv_kernel is not None
            and mx.default_device() == mx.gpu
            and m <= 16
            and self.hidden_size % GROUP == 0
        ):
            (logits,) = _decode_gemv_kernel(
                inputs=[
                    x_flat.astype(mx.bfloat16),
                    self.weight,
                    self.row_offsets,
                    self.exception_entries,
                ],
                template=[("BASE_EXP", int(self.exponent_base))],
                grid=(self.local_vocab_size * 32, m, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(m, self.local_vocab_size)],
                output_dtypes=[mx.bfloat16],
            )
            return logits.astype(x_flat.dtype)

        # Prefill: unpack in bounded row chunks so full BF16 weights never reside at once.
        chunk_rows = 16384
        if self.local_vocab_size <= chunk_rows:
            w = unpack_bf16_weight(
                self.weight,
                self.exponent_base,
                self.row_offsets,
                self.exception_entries,
            )
            return x_flat @ w.T
        parts = []
        exc_total = int(self.row_offsets[-1].item())
        for start in range(0, self.local_vocab_size, chunk_rows):
            end = min(self.local_vocab_size, start + chunk_rows)
            sub_offsets = self.row_offsets[start : end + 1] - self.row_offsets[start]
            if exc_total > 0:
                lo = int(self.row_offsets[start].item())
                hi = int(self.row_offsets[end].item())
                sub_entries = (
                    self.exception_entries[lo:hi]
                    if hi > lo
                    else mx.zeros((1,), dtype=mx.int32)
                )
            else:
                sub_entries = self.exception_entries
            w_chunk = unpack_bf16_weight(
                self.weight[start:end],
                self.exponent_base,
                sub_offsets,
                sub_entries,
            )
            parts.append(x_flat @ w_chunk.T)
        return mx.concatenate(parts, axis=-1)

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
