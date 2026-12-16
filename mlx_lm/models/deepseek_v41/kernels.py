# Copyright © 2026 Apple Inc.

from typing import Callable, Optional

import mlx.core as mx
import numpy as np

__all__ = [
    "ENGRAM_HEADS",
    "IMAGE_SENTINEL",
    "PAD_TOKEN",
    "engram_gate",
    "engram_hash",
    "engram_lookup_dequant",
    "hc_collapse",
    "hc_collapse_rmsnorm",
    "hc_expand",
    "hc_post_sinkhorn",
    "router_gate_topk",
    "sinkhorn",
]

ENGRAM_HEADS = 24
ENGRAM_LAGS = 4
ENGRAM_HISTORY = 3
IMAGE_SENTINEL = 129264
PAD_TOKEN = 2


def _make_sinkhorn_kernel() -> Optional[Callable]:
    if not mx.metal.is_available():
        return None
    # The loop of sinkhorn in one launch, one thread per matrix, in the same order.
    source = """
        uint n = thread_position_in_grid.x;
        if (n >= comb_shape[0]) {
            return;
        }
        float m[HC * HC];
        for (int k = 0; k < HC * HC; k++) {
            m[k] = comb[n * HC * HC + k];
        }
        float e = eps[0];
        for (int t = 0; t < 2 * ITERS - 1; t++) {
            bool rows = t % 2 == 1;
            for (int a = 0; a < HC; a++) {
                float s = 0.0f;
                for (int b = 0; b < HC; b++) {
                    s += rows ? m[a * HC + b] : m[b * HC + a];
                }
                float d = s + e;
                for (int b = 0; b < HC; b++) {
                    int k = rows ? a * HC + b : b * HC + a;
                    m[k] = m[k] / d;
                }
            }
        }
        for (int k = 0; k < HC * HC; k++) {
            out[n * HC * HC + k] = m[k];
        }
    """
    return mx.fast.metal_kernel(
        name="deepseek_v41_sinkhorn",
        input_names=["comb", "eps"],
        output_names=["out"],
        source=source,
    )


def _make_engram_hash_kernel() -> Optional[Callable]:
    if not mx.metal.is_available():
        return None
    source = """
        uint tid = thread_position_in_grid.x;
        uint col = thread_position_in_grid.y;
        if (tid >= uint(ids_shape[0]) || col >= uint(LOCAL_COLS)) {
            return;
        }
        int seqs = int(starts_shape[0]) - 1;
        int live = starts[seqs];
        int t = int(tid);
        if (t >= live) {
            out[tid * uint(LOCAL_COLS) + col] = -1;
            return;
        }
        int req = 0;
        for (int r = 0; r < seqs - 1; r++) {
            if (starts[r + 1] <= t) {
                req = r + 1;
            }
        }
        int start = starts[req];
        int64_t pad = token_map[PAD_TOK];
        int order = col_ids[col] / 8 + 2;
        bool blocked = false;
        int64_t mixed = 0;
        int vocab = int(token_map_shape[0]);
        for (int lag = 0; lag < 4; lag++) {
            int64_t src = -1;
            int rel = t - start - lag;
            if (rel >= 0) {
                int64_t raw = int64_t(ids[t - lag]);
                if (raw >= 0 && raw < int64_t(vocab) && raw != int64_t(SENTINEL)) {
                    src = token_map[raw];
                }
            } else if (rel >= -3) {
                int64_t raw = int64_t(history[req * 3 + (3 + rel)]);
                if (raw >= 0 && raw < int64_t(vocab) && raw != int64_t(SENTINEL)) {
                    src = token_map[raw];
                }
            }
            blocked = blocked || (src == -1);
            if (lag < order) {
                int64_t val = blocked ? pad : src;
                uint64_t prod_u = uint64_t(val) * uint64_t(multipliers[lag]);
                mixed ^= as_type<int64_t>(prod_u);
            }
        }
        int64_t p = primes[col];
        int64_t rem = mixed % p;
        if (rem < 0) {
            rem += p;
        }
        int64_t row = rem + offsets[col];
        out[tid * uint(LOCAL_COLS) + col] = int(row);
    """
    return mx.fast.metal_kernel(
        name="deepseek_v41_engram_hash",
        input_names=[
            "ids",
            "starts",
            "history",
            "token_map",
            "multipliers",
            "primes",
            "offsets",
            "col_ids",
        ],
        output_names=["out"],
        source=source,
    )


_E4M3_HEADER = """
inline float dsv41_decode_fp8_ue8m0(uint8_t bits, uint8_t scale_bits) {
    uint16_t v = bits & 127;
    uint16_t sign_bit = uint16_t((bits >> 7) & 1) << 15;
    uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    float f = float(as_type<half>(u)) * 256.0f;
    uint32_t s_out = (scale_bits == 0)
        ? 0x00400000u
        : (scale_bits == 0xFFu ? 0x7FC00000u : (uint32_t(scale_bits) << 23));
    return f * as_type<float>(s_out);
}
"""


def _make_engram_lookup_kernel() -> Optional[Callable]:
    if not mx.metal.is_available():
        return None
    # One thread decodes 4 consecutive elements (32 bits -> 4 x bf16 = 64 bits).
    # Each row has 256 elements = 64 threads; LOCAL_COLS * 64 threads per token.
    source = """
        uint elem4 = thread_position_in_grid.x;
        uint t = thread_position_in_grid.y;
        uint col = elem4 / 64;
        uint c4 = elem4 % 64;
        if (t >= uint(row_ids_shape[0]) || col >= uint(LOCAL_COLS)) {
            return;
        }
        int row = row_ids[t * uint(LOCAL_COLS) + col];
        uint out_base = t * uint(LOCAL_COLS * 256) + col * 256 + c4 * 4;
        if (row < 0) {
            for (uint i = 0; i < 4; i++) {
                out[out_base + i] = bfloat16_t(0.0f);
            }
            return;
        }
        uint8_t sb = embed_scale[size_t(row) * 8 + (c4 >> 3)];
        size_t w_base = size_t(row) * 256 + c4 * 4;
        for (uint i = 0; i < 4; i++) {
            uint8_t wb = embed_weight[w_base + i];
            out[out_base + i] = bfloat16_t(dsv41_decode_fp8_ue8m0(wb, sb));
        }
    """
    return mx.fast.metal_kernel(
        name="deepseek_v41_engram_lookup_fp8",
        input_names=["embed_weight", "embed_scale", "row_ids"],
        output_names=["out"],
        header=_E4M3_HEADER,
        source=source,
    )


def _make_engram_gate_kernel() -> Optional[Callable]:
    if not mx.metal.is_available():
        return None
    # Grid: (256 * HC_MULT, T, 1), threadgroup: (256, 1, 1) -> 1 TG per (t, h).
    # Each thread handles HIDDEN / 256 = 20 elements (5120 / 256 = 20).
    source = """
        uint lx = thread_position_in_threadgroup.x;
        uint h = threadgroup_position_in_grid.x;
        uint t = threadgroup_position_in_grid.y;
        if (t >= uint(x_shape[0]) || h >= uint(HC_MULT)) {
            return;
        }
        uint x_base = t * uint(HC_MULT * HIDDEN) + h * uint(HIDDEN);
        uint k_base = t * uint((HC_MULT + 1) * HIDDEN) + h * uint(HIDDEN);
        uint v_base = t * uint((HC_MULT + 1) * HIDDEN) + uint(HC_MULT * HIDDEN);
        uint w_base = h * uint(HIDDEN);

        if (int64_t(ids[t]) == int64_t(SENTINEL)) {
            for (uint idx = lx; idx < uint(HIDDEN); idx += 256) {
                out[x_base + idx] = x[x_base + idx];
            }
            return;
        }

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        for (uint idx = lx; idx < uint(HIDDEN); idx += 256) {
            float xv = float(x[x_base + idx]);
            float kv_val = float(kv[k_base + idx]);
            float wv = norm_w[w_base + idx];
            acc0 += xv * xv;
            acc1 += kv_val * kv_val;
            acc2 += xv * wv * kv_val;
        }

        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        acc2 = simd_sum(acc2);

        threadgroup float sh0[8];
        threadgroup float sh1[8];
        threadgroup float sh2[8];
        threadgroup float tg_gate;

        uint simd_id = lx >> 5;
        uint lane_id = lx & 31;
        if (lane_id == 0) {
            sh0[simd_id] = acc0;
            sh1[simd_id] = acc1;
            sh2[simd_id] = acc2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lx == 0) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            for (uint s = 0; s < 8; s++) {
                s0 += sh0[s];
                s1 += sh1[s];
                s2 += sh2[s];
            }
            float hidden_f = float(HIDDEN);
            float dot = s2
                * metal::rsqrt(s0 / hidden_f + eps_arr[0])
                * metal::rsqrt(s1 / hidden_f + eps_arr[0])
                * metal::rsqrt(hidden_f);
            float mag = metal::abs(dot);
            float floored = mag < 1e-6f ? 1e-6f : mag;
            float sq = metal::sqrt(floored);
            float signed_sq = dot < 0.0f ? -sq : sq;
            tg_gate = 1.0f / (1.0f + metal::exp(-signed_sq));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g = tg_gate;
        for (uint idx = lx; idx < uint(HIDDEN); idx += 256) {
            float res = float(x[x_base + idx]) + g * float(kv[v_base + idx]);
            out[x_base + idx] = bfloat16_t(res);
        }
    """
    return mx.fast.metal_kernel(
        name="deepseek_v41_engram_gate",
        input_names=["x", "kv", "norm_w", "ids", "eps_arr"],
        output_names=["out"],
        source=source,
    )


_sinkhorn_kernel = _make_sinkhorn_kernel()
_hc_post_sinkhorn_kernel = None
_hc_collapse_kernel = None
_hc_expand_kernel = None
if mx.metal.is_available():
    _hc_post_sinkhorn_kernel = mx.fast.metal_kernel(
        name="deepseek_v41_hc_post_sinkhorn",
        input_names=["raw_mix", "scale", "base", "eps"],
        output_names=["pre_out", "post_out", "comb_out"],
        source="""
        uint n = thread_position_in_grid.x;
        if (n >= uint(raw_mix_shape[0])) {
            return;
        }
        uint mix_stride = uint(2 * HC + HC * HC);
        const device float* r = raw_mix + size_t(n) * size_t(mix_stride);
        float s0 = scale[0];
        float s1 = scale[1];
        float s2 = scale[2];
        float e = eps[0];

        for (uint i = 0; i < uint(HC); i++) {
            float vp = r[i] * s0 + base[i];
            pre_out[size_t(n) * uint(HC) + i] = (1.0f / (1.0f + metal::exp(-vp))) + e;

            float vq = r[uint(HC) + i] * s1 + base[uint(HC) + i];
            post_out[size_t(n) * uint(HC) + i] = 2.0f / (1.0f + metal::exp(-vq));
        }

        float m[HC * HC];
        for (uint a = 0; a < uint(HC); a++) {
            uint row_off = 2u * uint(HC) + a * uint(HC);
            float z[HC];
            float mxv = r[row_off] * s2 + base[row_off];
            z[0] = mxv;
            for (uint b = 1; b < uint(HC); b++) {
                float zv = r[row_off + b] * s2 + base[row_off + b];
                z[b] = zv;
                mxv = metal::max(mxv, zv);
            }
            float wsum = 0.0f;
            float w[HC];
            for (uint b = 0; b < uint(HC); b++) {
                float ev = metal::exp(z[b] - mxv);
                w[b] = ev;
                wsum += ev;
            }
            float inv = 1.0f / wsum;
            for (uint b = 0; b < uint(HC); b++) {
                m[a * uint(HC) + b] = w[b] * inv + e;
            }
        }

        for (int t = 0; t < 2 * ITERS - 1; t++) {
            bool rows = (t % 2) == 1;
            for (uint a = 0; a < uint(HC); a++) {
                float s = 0.0f;
                for (uint b = 0; b < uint(HC); b++) {
                    s += rows ? m[a * uint(HC) + b] : m[b * uint(HC) + a];
                }
                float d = s + e;
                for (uint b = 0; b < uint(HC); b++) {
                    uint k = rows ? (a * uint(HC) + b) : (b * uint(HC) + a);
                    m[k] = m[k] / d;
                }
            }
        }
        size_t c_base = size_t(n) * size_t(HC * HC);
        for (uint k = 0; k < uint(HC * HC); k++) {
            comb_out[c_base + k] = m[k];
        }
        """,
    )
    _hc_collapse_kernel = mx.fast.metal_kernel(
        name="deepseek_v41_hc_collapse",
        input_names=["streams", "mix"],
        output_names=["out"],
        source="""
        uint d = thread_position_in_grid.x;
        uint n = thread_position_in_grid.y;
        uint N = uint(streams_shape[0]);
        uint H = uint(streams_shape[2]);
        if (n >= N || d >= H) {
            return;
        }
        float acc = 0.0f;
        size_t s_base = size_t(n) * size_t(HC) * size_t(H) + size_t(d);
        size_t m_base = size_t(n) * size_t(HC);
        for (uint h = 0; h < uint(HC); h++) {
            acc = fma(mix[m_base + h], float(streams[s_base + size_t(h) * size_t(H)]), acc);
        }
        out[size_t(n) * size_t(H) + size_t(d)] = T(acc);
        """,
    )
    _hc_expand_kernel = mx.fast.metal_kernel(
        name="deepseek_v41_hc_expand",
        input_names=["x", "residual", "post", "comb"],
        output_names=["out"],
        source="""
        uint d = thread_position_in_grid.x;
        uint n = thread_position_in_grid.y;
        uint N = uint(residual_shape[0]);
        uint H = uint(residual_shape[2]);
        if (n >= N || d >= H) {
            return;
        }
        float xv = float(x[size_t(n) * size_t(H) + size_t(d)]);
        float r[HC];
        size_t s_base = size_t(n) * size_t(HC) * size_t(H) + size_t(d);
        for (uint a = 0; a < uint(HC); a++) {
            r[a] = float(residual[s_base + size_t(a) * size_t(H)]);
        }
        size_t p_base = size_t(n) * size_t(HC);
        size_t c_base = size_t(n) * size_t(HC * HC);
        for (uint j = 0; j < uint(HC); j++) {
            float acc = post[p_base + j] * xv;
            for (uint a = 0; a < uint(HC); a++) {
                acc = fma(comb[c_base + a * uint(HC) + j], r[a], acc);
            }
            out[s_base + size_t(j) * size_t(H)] = T(acc);
        }
        """,
    )
_engram_hash_kernel = _make_engram_hash_kernel()
_engram_lookup_kernel = _make_engram_lookup_kernel()
_engram_gate_kernel = _make_engram_gate_kernel()
_hc_collapse_rmsnorm_kernel = None
_router_gate_topk_kernel = None
if mx.metal.is_available():
    _hc_collapse_rmsnorm_kernel = mx.fast.metal_kernel(
        name="deepseek_v41_hc_collapse_rmsnorm",
        input_names=["streams", "mix", "weight", "eps_arr"],
        output_names=["out"],
        source="""
        uint lx = thread_position_in_threadgroup.x;
        uint n = threadgroup_position_in_grid.y;
        uint N = uint(streams_shape[0]);
        uint H = uint(streams_shape[2]);
        if (n >= N) {
            return;
        }
        size_t s_base = size_t(n) * size_t(HC) * size_t(H);
        size_t m_base = size_t(n) * size_t(HC);
        float mw[HC];
        for (uint h = 0u; h < uint(HC); h++) {
            mw[h] = mix[m_base + h];
        }
        T c_loc[PER_T];
        float sq = 0.0f;
        uint idx = 0u;
        for (uint d = lx; d < H; d += 256u) {
            float acc = 0.0f;
            for (uint h = 0u; h < uint(HC); h++) {
                acc = fma(mw[h], float(streams[s_base + size_t(h) * size_t(H) + size_t(d)]), acc);
            }
            T c_val = T(acc);
            c_loc[idx++] = c_val;
            float cf = float(c_val);
            sq = fma(cf, cf, sq);
        }
        sq = simd_sum(sq);
        threadgroup float sh[8];
        threadgroup float tg_inv_rms;
        uint simd_id = lx >> 5;
        uint lane = lx & 31u;
        if (lane == 0u) {
            sh[simd_id] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lx == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < 8u; s++) {
                total += sh[s];
            }
            tg_inv_rms = metal::precise::rsqrt(total / float(H) + eps_arr[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = tg_inv_rms;
        idx = 0u;
        size_t o_base = size_t(n) * size_t(H);
        for (uint d = lx; d < H; d += 256u) {
            T normed = T(float(c_loc[idx++]) * inv_rms);
            out[o_base + size_t(d)] = T(float(normed) * float(weight[d]));
        }
        """,
    )
    _router_gate_topk_kernel = mx.fast.metal_kernel(
        name="deepseek_v41_router_gate_topk",
        input_names=["logits", "bias", "bias_vl", "input_ids", "params"],
        output_names=["chosen", "weights"],
        source="""
        uint lane = thread_position_in_threadgroup.x & 31u;
        uint sg = thread_position_in_threadgroup.x >> 5;
        uint m = threadgroup_position_in_grid.y * 8u + sg;
        uint M = uint(logits_shape[0]);
        uint E = uint(logits_shape[1]);
        if (m >= M) {
            return;
        }
        float gate_temp = params[0];
        float route_scale = params[1];
        bool use_vl = (USE_VL != 0);
        if (use_vl) {
            int tid_val = input_ids[m];
            use_vl = (tid_val >= int(IMG_TOK)) && (tid_val < int(IMG_TOK + 5));
        }
        size_t l_base = size_t(m) * size_t(E);
        float raw_s[MAX_SLOTS];
        float biased_s[MAX_SLOTS];
        uint slot_e[MAX_SLOTS];
        uint slots = 0u;
        for (uint e = lane; e < E; e += 32u) {
            float lv = logits[l_base + e] / gate_temp;
            float sc;
            if (SCORE_FUNC == 0) {
                sc = 1.0f / (1.0f + metal::exp(-lv));
            } else {
                float sp = (lv > 20.0f)
                    ? lv
                    : ((lv > 0.0f)
                        ? (lv + metal::log(1.0f + metal::exp(-lv)))
                        : ((lv < -20.0f) ? metal::exp(lv) : metal::log(1.0f + metal::exp(lv))));
                sc = metal::sqrt(sp);
            }
            float b = use_vl ? bias_vl[e] : bias[e];
            raw_s[slots] = sc;
            biased_s[slots] = sc + b;
            slot_e[slots] = e;
            slots++;
        }

        uint picked_idx[TOP_K];
        float picked_raw[TOP_K];
        for (uint k = 0u; k < uint(TOP_K); k++) {
            float local_best = -INFINITY;
            uint local_idx = 0xFFFFFFFFu;
            for (uint s = 0u; s < slots; s++) {
                float v = biased_s[s];
                if (v > local_best) {
                    local_best = v;
                    local_idx = slot_e[s];
                }
            }
            float g_max = simd_max(local_best);
            uint win_idx = simd_min((local_best == g_max) ? local_idx : 0xFFFFFFFFu);
            float my_raw = 0.0f;
            for (uint s = 0u; s < slots; s++) {
                if (slot_e[s] == win_idx) {
                    my_raw = raw_s[s];
                    biased_s[s] = -INFINITY;
                }
            }
            float win_raw = simd_sum(my_raw);
            if (lane == 0u) {
                picked_idx[k] = win_idx;
                picked_raw[k] = win_raw;
            }
        }
        if (lane == 0u) {
            float denom = 1.0f;
            if (NORM_TOPK != 0 && TOP_K > 1) {
                float ssum = 0.0f;
                for (uint k = 0u; k < uint(TOP_K); k++) {
                    ssum += picked_raw[k];
                }
                denom = ssum + 1e-20f;
            }
            size_t o_base = size_t(m) * size_t(TOP_K);
            for (uint k = 0u; k < uint(TOP_K); k++) {
                chosen[o_base + k] = int(picked_idx[k]);
                weights[o_base + k] = (picked_raw[k] / denom) * route_scale;
            }
        }
        """,
    )


def sinkhorn(comb: mx.array, *, iters: int, eps: mx.array) -> mx.array:
    """Normalize the columns, then the rows and columns iters - 1 more times."""
    if (
        _sinkhorn_kernel is None
        or mx.default_device() != mx.gpu
        or iters < 1
        or comb.size == 0
    ):
        comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
        for _ in range(iters - 1):
            comb = comb / (mx.sum(comb, axis=-1, keepdims=True) + eps)
            comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
        return comb
    hc = comb.shape[-1]
    flat = comb.reshape(-1, hc, hc)
    (out,) = _sinkhorn_kernel(
        inputs=[flat, eps],
        template=[("HC", hc), ("ITERS", iters)],
        grid=(flat.shape[0], 1, 1),
        threadgroup=(min(flat.shape[0], 256), 1, 1),
        output_shapes=[flat.shape],
        output_dtypes=[mx.float32],
    )
    return out.reshape(comb.shape)


def hc_post_sinkhorn(
    raw_mix: mx.array,
    scale: mx.array,
    base: mx.array,
    scale_ids: mx.array,
    eps: mx.array,
    *,
    hc: int,
    hc_eps: float,
    iters: int,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused HyperConnection post-projection activation, softmax, and Sinkhorn."""
    lead = raw_mix.shape[:-1]
    n = int(raw_mix.size // raw_mix.shape[-1])
    if (
        _hc_post_sinkhorn_kernel is not None
        and mx.default_device() == mx.gpu
        and iters >= 1
        and n > 0
        and hc <= 8
    ):
        pre, post, comb = _hc_post_sinkhorn_kernel(
            inputs=[
                mx.contiguous(raw_mix.astype(mx.float32).reshape(n, -1)),
                mx.contiguous(scale.astype(mx.float32)),
                mx.contiguous(base.astype(mx.float32)),
                eps,
            ],
            template=[("HC", hc), ("ITERS", iters)],
            grid=(n, 1, 1),
            threadgroup=(min(n, 256), 1, 1),
            output_shapes=[(n, hc), (n, hc), (n, hc, hc)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        return pre.reshape(*lead, hc), post.reshape(*lead, hc), comb.reshape(*lead, hc, hc)

    mix = raw_mix.astype(mx.float32) * scale[scale_ids] + base
    pre, post, comb = mx.split(mix, [hc, 2 * hc], axis=-1)
    pre = mx.sigmoid(pre) + hc_eps
    post = 2.0 * mx.sigmoid(post)
    comb = comb.reshape(*lead, hc, hc)
    comb = mx.softmax(comb, axis=-1) + hc_eps
    return pre, post, sinkhorn(comb, iters=iters, eps=eps)


def hc_collapse(streams: mx.array, mix: mx.array) -> mx.array:
    """Collapse ``[B, L, HC, H]`` streams using FP32 ``mix [B, L, HC]``."""
    lead = streams.shape[:-2]
    hc, hidden = streams.shape[-2], streams.shape[-1]
    n = int(streams.size // (hc * hidden)) if hidden and hc else 0
    if (
        _hc_collapse_kernel is not None
        and mx.default_device() == mx.gpu
        and n > 0
        and streams.dtype in (mx.bfloat16, mx.float16, mx.float32)
    ):
        (out,) = _hc_collapse_kernel(
            inputs=[
                mx.contiguous(streams.reshape(n, hc, hidden)),
                mx.contiguous(mix.astype(mx.float32).reshape(n, hc)),
            ],
            template=[("T", streams.dtype), ("HC", hc)],
            grid=(hidden, n, 1),
            threadgroup=(min(hidden, 256), 1, 1),
            output_shapes=[(n, hidden)],
            output_dtypes=[streams.dtype],
        )
        return out.reshape(*lead, hidden)

    out = mx.sum(mix[..., None] * streams.astype(mx.float32), axis=-2)
    return out.astype(streams.dtype)


def hc_collapse_rmsnorm(
    streams: mx.array,
    mix: mx.array,
    weight: mx.array,
    *,
    eps: float = 1e-20,
) -> mx.array:
    """Fuse ``hc_collapse`` + ``RMSNorm`` in a single Metal pass."""
    lead = streams.shape[:-2]
    hc, hidden = streams.shape[-2], streams.shape[-1]
    n = int(streams.size // (hc * hidden)) if hidden and hc else 0
    per_t = (hidden + 255) // 256
    if (
        _hc_collapse_rmsnorm_kernel is not None
        and mx.default_device() == mx.gpu
        and n > 0
        and 1 <= hc <= 8
        and 1 <= per_t <= 32
        and streams.dtype in (mx.bfloat16, mx.float16, mx.float32)
    ):
        (out,) = _hc_collapse_rmsnorm_kernel(
            inputs=[
                mx.contiguous(streams.reshape(n, hc, hidden)),
                mx.contiguous(mix.astype(mx.float32).reshape(n, hc)),
                mx.contiguous(weight),
                mx.array([float(eps)], dtype=mx.float32),
            ],
            template=[("T", streams.dtype), ("HC", hc), ("PER_T", per_t)],
            grid=(256, n, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, hidden)],
            output_dtypes=[streams.dtype],
        )
        return out.reshape(*lead, hidden)

    return mx.fast.rms_norm(hc_collapse(streams, mix), weight, eps)


def router_gate_topk(
    logits: mx.array,
    bias: mx.array,
    bias_vl: Optional[mx.array],
    input_ids: Optional[mx.array],
    *,
    image_token_id: int,
    top_k: int,
    score_func: str,
    gate_temp: float,
    norm_topk_prob: bool,
    route_scale: float,
) -> Optional[tuple[mx.array, mx.array]]:
    """Fused router scoring, VL bias selection, warp top-k, and normalization."""
    if (
        _router_gate_topk_kernel is None
        or mx.default_device() != mx.gpu
        or score_func not in ("sigmoid", "sqrtsoftplus")
        or logits.ndim != 2
        or logits.shape[0] == 0
        or logits.shape[1] > 512
        or not (1 <= top_k <= 8)
    ):
        return None
    m, num_exp = int(logits.shape[0]), int(logits.shape[1])
    max_slots = (num_exp + 31) // 32
    use_vl = (
        bias_vl is not None
        and input_ids is not None
        and int(input_ids.size) == m
    )
    vl_arr = bias_vl if use_vl else bias
    ids_arr = (
        input_ids.reshape(-1).astype(mx.int32)
        if use_vl
        else mx.zeros((1,), dtype=mx.int32)
    )
    score_code = 0 if score_func == "sigmoid" else 1
    tgs_y = (m + 7) // 8
    chosen, weights = _router_gate_topk_kernel(
        inputs=[
            mx.contiguous(logits.astype(mx.float32)),
            mx.contiguous(bias.astype(mx.float32)),
            mx.contiguous(vl_arr.astype(mx.float32)),
            mx.contiguous(ids_arr),
            mx.array([float(gate_temp), float(route_scale)], dtype=mx.float32),
        ],
        template=[
            ("MAX_SLOTS", max_slots),
            ("TOP_K", int(top_k)),
            ("SCORE_FUNC", score_code),
            ("USE_VL", 1 if use_vl else 0),
            ("IMG_TOK", int(image_token_id)),
            ("NORM_TOPK", 1 if norm_topk_prob else 0),
        ],
        grid=(256, tgs_y, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, top_k), (m, top_k)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return chosen, weights


def hc_expand(
    x: mx.array, residual: mx.array, post: mx.array, comb: mx.array
) -> mx.array:
    """Fuse HyperConnection stream mixing ``post * x + sum(comb * residual)``."""
    lead = residual.shape[:-2]
    hc, hidden = residual.shape[-2], residual.shape[-1]
    n = int(residual.size // (hc * hidden)) if hidden and hc else 0
    if (
        _hc_expand_kernel is not None
        and mx.default_device() == mx.gpu
        and n > 0
        and residual.dtype in (mx.bfloat16, mx.float16, mx.float32)
    ):
        (out,) = _hc_expand_kernel(
            inputs=[
                mx.contiguous(x.astype(residual.dtype).reshape(n, hidden)),
                mx.contiguous(residual.reshape(n, hc, hidden)),
                mx.contiguous(post.astype(mx.float32).reshape(n, hc)),
                mx.contiguous(comb.astype(mx.float32).reshape(n, hc, hc)),
            ],
            template=[("T", residual.dtype), ("HC", hc)],
            grid=(hidden, n, 1),
            threadgroup=(min(hidden, 256), 1, 1),
            output_shapes=[(n, hc, hidden)],
            output_dtypes=[residual.dtype],
        )
        return out.reshape(*lead, hc, hidden)

    mixed = mx.sum(comb[..., None] * residual[..., :, None, :], axis=2)
    out = post[..., None] * x[..., None, :] + mixed
    return out.astype(residual.dtype)


def engram_hash(
    ids: mx.array,
    starts: mx.array,
    history: mx.array,
    token_map: mx.array,
    multipliers: mx.array,
    primes: mx.array,
    offsets: mx.array,
    col_ids: mx.array,
) -> mx.array:
    """Compute compacted local Engram row IDs ``[T, local_cols]`` (int32)."""
    t = ids.shape[0]
    local_cols = col_ids.shape[0]
    if t == 0:
        return mx.zeros((0, local_cols), dtype=mx.int32)
    if _engram_hash_kernel is not None and mx.default_device() == mx.gpu:
        (out,) = _engram_hash_kernel(
            inputs=[
                ids.astype(mx.int32),
                starts.astype(mx.int32),
                history.astype(mx.int32),
                token_map.astype(mx.int64),
                multipliers.astype(mx.int64),
                primes.astype(mx.int64),
                offsets.astype(mx.int64),
                col_ids.astype(mx.int32),
            ],
            template=[
                ("LOCAL_COLS", local_cols),
                ("PAD_TOK", PAD_TOKEN),
                ("SENTINEL", IMAGE_SENTINEL),
            ],
            grid=(t, local_cols, 1),
            threadgroup=(min(t, 64), min(local_cols, 4), 1),
            output_shapes=[(t, local_cols)],
            output_dtypes=[mx.int32],
        )
        return out

    # Exact CPU / reference fallback
    ids_np = np.asarray(ids, dtype=np.int64)
    starts_np = np.asarray(starts, dtype=np.int64)
    hist_np = np.asarray(history, dtype=np.int64)
    tmap_np = np.asarray(token_map, dtype=np.int64)
    mult_np = np.asarray(multipliers, dtype=np.int64)
    primes_np = np.asarray(primes, dtype=np.int64)
    offsets_np = np.asarray(offsets, dtype=np.int64)
    cids_np = np.asarray(col_ids, dtype=np.int64)
    vocab = len(tmap_np)
    pad = int(tmap_np[PAD_TOKEN])
    live = int(starts_np[-1])
    out_np = np.full((t, local_cols), -1, dtype=np.int32)
    for row_t in range(min(t, live)):
        req = int(np.searchsorted(starts_np[1:], row_t, side="right"))
        start = int(starts_np[req])
        for ci, global_col in enumerate(cids_np):
            order = int(global_col) // 8 + 2
            blocked = False
            mixed_u64 = 0
            for lag in range(4):
                src = -1
                rel = row_t - start - lag
                if rel >= 0:
                    raw = int(ids_np[row_t - lag])
                    if 0 <= raw < vocab and raw != IMAGE_SENTINEL:
                        src = int(tmap_np[raw])
                elif rel >= -3:
                    raw = int(hist_np[req, 3 + rel])
                    if 0 <= raw < vocab and raw != IMAGE_SENTINEL:
                        src = int(tmap_np[raw])
                blocked = blocked or (src == -1)
                if lag < order:
                    val = pad if blocked else src
                    mixed_u64 ^= (val * int(mult_np[lag])) & 0xFFFFFFFFFFFFFFFF
            mixed = mixed_u64 - (1 << 64) if mixed_u64 >= (1 << 63) else mixed_u64
            out_np[row_t, ci] = int((mixed % int(primes_np[ci])) + int(offsets_np[ci]))
    return mx.array(out_np, dtype=mx.int32)


def engram_lookup_dequant(
    embed_weight: mx.array,
    embed_scale: mx.array,
    row_ids: mx.array,
) -> mx.array:
    """Gather ``row_ids`` [T, local_cols] from resident FP8+UE8M0 tables -> [T, local_cols*256] BF16."""
    t, local_cols = row_ids.shape
    if t == 0:
        return mx.zeros((0, local_cols * 256), dtype=mx.bfloat16)
    if _engram_lookup_kernel is not None and mx.default_device() == mx.gpu:
        (out,) = _engram_lookup_kernel(
            inputs=[embed_weight, embed_scale, row_ids],
            template=[("LOCAL_COLS", local_cols)],
            grid=(local_cols * 64, t, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(t, local_cols * 256)],
            output_dtypes=[mx.bfloat16],
        )
        return out

    safe = mx.maximum(row_ids, 0)
    w = mx.take(embed_weight, safe, axis=0).view(mx.uint32)
    s = mx.take(embed_scale, safe, axis=0)
    deq = mx.dequantize(w, s, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
    mask = (row_ids >= 0)[..., None]
    deq = mx.where(mask, deq, mx.zeros((1,), dtype=mx.bfloat16))
    return deq.reshape(t, local_cols * 256)


def engram_gate(
    x: mx.array,
    kv: mx.array,
    norm_weights: mx.array,
    ids: mx.array,
    *,
    eps: float = 1e-20,
) -> mx.array:
    """Apply DeepSeek-V4.1 rmsnorm-dot Engram gating on ``[T, hc_mult, H]`` BF16."""
    t, hc_mult, hidden = x.shape
    if t == 0:
        return x
    if (
        _engram_gate_kernel is not None
        and mx.default_device() == mx.gpu
        and hidden == 5120
    ):
        (out,) = _engram_gate_kernel(
            inputs=[
                x.astype(mx.bfloat16),
                kv.astype(mx.bfloat16).reshape(t, hc_mult + 1, hidden),
                norm_weights.astype(mx.float32).reshape(hc_mult, hidden),
                ids.astype(mx.int32),
                mx.array([float(eps)], dtype=mx.float32),
            ],
            template=[
                ("HC_MULT", hc_mult),
                ("HIDDEN", hidden),
                ("SENTINEL", IMAGE_SENTINEL),
            ],
            grid=(hc_mult * 256, t, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(t, hc_mult, hidden)],
            output_dtypes=[mx.bfloat16],
        )
        return out

    xf = x.astype(mx.float32)
    kv_f = kv.reshape(t, hc_mult + 1, hidden).astype(mx.float32)
    ks = kv_f[:, :hc_mult, :]
    vs = kv_f[:, hc_mult : hc_mult + 1, :]
    nw = norm_weights.reshape(1, hc_mult, hidden).astype(mx.float32)
    rx = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    rk = mx.rsqrt(mx.mean(ks * ks, axis=-1, keepdims=True) + eps)
    dot = mx.sum(xf * nw * ks, axis=-1, keepdims=True) * rx * rk * (hidden**-0.5)
    floored = mx.maximum(mx.abs(dot), 1e-6)
    signed_sq = mx.where(dot < 0.0, -mx.sqrt(floored), mx.sqrt(floored))
    gate = mx.sigmoid(signed_sq)
    out = (xf + gate * vs).astype(x.dtype)
    sentinel_mask = (ids.astype(mx.int64) == IMAGE_SENTINEL)[:, None, None]
    return mx.where(sentinel_mask, x, out)
