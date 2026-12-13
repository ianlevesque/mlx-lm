# Copyright © 2026 Apple Inc.

from typing import Dict, List, Optional, Tuple

import mlx.core as mx

__all__ = [
    "attn_res_combine",
    "attn_res_norm_combine",
]

_ATTN_RES_NORM_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
"""

_ATTN_RES_NORM_SOURCE = r"""
    constexpr int THREADS = 256;
    constexpr int NSIMD = THREADS / 32;
    constexpr int VEC_PER_T = D / (THREADS * 4);
    constexpr int NACC = K + 2;

    const uint n = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const device InT* b_ptrs[8] = {
        b0 + size_t(n) * D,
        b1 + size_t(n) * D,
        b2 + size_t(n) * D,
        b3 + size_t(n) * D,
        b4 + size_t(n) * D,
        b5 + size_t(n) * D,
        b6 + size_t(n) * D,
        b7 + size_t(n) * D
    };
    const device InT* p_row = partial + size_t(n) * D;
    device InT* o_row = out + size_t(n) * D;

    if (K == 0) {
        vec<float, 4> p_reg[VEC_PER_T];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (int v = 0; v < VEC_PER_T; ++v) {
            uint d = (tid + uint(v) * THREADS) * 4u;
            vec<InT, 4> pv = *reinterpret_cast<const device vec<InT, 4>*>(p_row + d);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                float f = static_cast<float>(pv[j]);
                p_reg[v][j] = f;
                sq = fma(f, f, sq);
            }
        }
        float s_sq = simd_sum(sq);
        threadgroup float sq_shm[NSIMD];
        if (lane == 0) {
            sq_shm[sg] = s_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_sq = (lane < NSIMD) ? sq_shm[lane] : 0.0f;
        tot_sq = simd_sum(tot_sq);
        float rinv = metal::rsqrt(tot_sq * (1.0f / float(D)) + eps[0]);
        if (EMIT_INV_RMS && tid == 0) {
            p_inv_rms[n] = rinv;
        }
        #pragma clang loop unroll(full)
        for (int v = 0; v < VEC_PER_T; ++v) {
            uint d = (tid + uint(v) * THREADS) * 4u;
            vec<InT, 4> nw = *reinterpret_cast<const device vec<InT, 4>*>(norm_w + d);
            vec<InT, 4> ov;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                ov[j] = static_cast<InT>(p_reg[v][j] * rinv * static_cast<float>(nw[j]));
            }
            *reinterpret_cast<device vec<InT, 4>*>(o_row + d) = ov;
        }
        return;
    }

    vec<float, 4> p_reg[VEC_PER_T];
    float acc[NACC];
    #pragma clang loop unroll(full)
    for (int i = 0; i < NACC; ++i) {
        acc[i] = 0.0f;
    }

    #pragma clang loop unroll(full)
    for (int v = 0; v < VEC_PER_T; ++v) {
        uint d = (tid + uint(v) * THREADS) * 4u;
        vec<float, 4> wv = *reinterpret_cast<const device vec<float, 4>*>(w_eff + d);
        vec<InT, 4> pv = *reinterpret_cast<const device vec<InT, 4>*>(p_row + d);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            float pf = static_cast<float>(pv[j]);
            p_reg[v][j] = pf;
            acc[K] = fma(pf, wv[j], acc[K]);
            acc[K + 1] = fma(pf, pf, acc[K + 1]);
        }
        #pragma clang loop unroll(full)
        for (int k = 0; k < K; ++k) {
            vec<InT, 4> rv = *reinterpret_cast<const device vec<InT, 4>*>(b_ptrs[k] + d);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                acc[k] = fma(static_cast<float>(rv[j]), wv[j], acc[k]);
            }
        }
    }

    threadgroup float shm[NACC * NSIMD];
    #pragma clang loop unroll(full)
    for (int i = 0; i < NACC; ++i) {
        float s = simd_sum(acc[i]);
        if (lane == 0) {
            shm[i * NSIMD + sg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float weights[K + 1];
    if (sg == 0) {
        float tot[NACC];
        #pragma clang loop unroll(full)
        for (int i = 0; i < NACC; ++i) {
            float val = (lane < NSIMD) ? shm[i * NSIMD + lane] : 0.0f;
            tot[i] = simd_sum(val);
        }
        if (lane == 0) {
            float rinv = metal::rsqrt(tot[K + 1] * (1.0f / float(D)) + eps[0]);
            if (EMIT_INV_RMS) {
                p_inv_rms[n] = rinv;
            }
            const float ir_vals[8] = {
                (K > 0) ? ir0[n] : 0.0f,
                (K > 1) ? ir1[n] : 0.0f,
                (K > 2) ? ir2[n] : 0.0f,
                (K > 3) ? ir3[n] : 0.0f,
                (K > 4) ? ir4[n] : 0.0f,
                (K > 5) ? ir5[n] : 0.0f,
                (K > 6) ? ir6[n] : 0.0f,
                (K > 7) ? ir7[n] : 0.0f
            };
            float logits[K + 1];
            float m = -1e30f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < K; ++k) {
                logits[k] = tot[k] * ir_vals[k];
                m = metal::max(m, logits[k]);
            }
            logits[K] = tot[K] * rinv;
            m = metal::max(m, logits[K]);
            float denom = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k <= K; ++k) {
                logits[k] = metal::exp(logits[k] - m);
                denom += logits[k];
            }
            float inv_denom = 1.0f / denom;
            #pragma clang loop unroll(full)
            for (int k = 0; k <= K; ++k) {
                weights[k] = logits[k] * inv_denom;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w_loc[(K > 0) ? K : 1];
    #pragma clang loop unroll(full)
    for (int k = 0; k < K; ++k) {
        w_loc[k] = weights[k];
    }
    const float wp = weights[K];

    vec<float, 4> h_reg[VEC_PER_T];
    float h_sq = 0.0f;
    #pragma clang loop unroll(full)
    for (int v = 0; v < VEC_PER_T; ++v) {
        uint d = (tid + uint(v) * THREADS) * 4u;
        vec<float, 4> o_acc = wp * p_reg[v];
        #pragma clang loop unroll(full)
        for (int k = 0; k < K; ++k) {
            vec<InT, 4> rv = *reinterpret_cast<const device vec<InT, 4>*>(b_ptrs[k] + d);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                o_acc[j] = fma(w_loc[k], static_cast<float>(rv[j]), o_acc[j]);
            }
        }
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            float hf = static_cast<float>(static_cast<InT>(o_acc[j]));
            h_reg[v][j] = hf;
            h_sq = fma(hf, hf, h_sq);
        }
    }

    float s_hsq = simd_sum(h_sq);
    if (lane == 0) {
        shm[sg] = s_hsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_hsq = (lane < NSIMD) ? shm[lane] : 0.0f;
    tot_hsq = simd_sum(tot_hsq);
    float h_rinv = metal::rsqrt(tot_hsq * (1.0f / float(D)) + eps[0]);

    #pragma clang loop unroll(full)
    for (int v = 0; v < VEC_PER_T; ++v) {
        uint d = (tid + uint(v) * THREADS) * 4u;
        vec<InT, 4> nw = *reinterpret_cast<const device vec<InT, 4>*>(norm_w + d);
        vec<InT, 4> ov;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            ov[j] = static_cast<InT>(h_reg[v][j] * h_rinv * static_cast<float>(nw[j]));
        }
        *reinterpret_cast<device vec<InT, 4>*>(o_row + d) = ov;
    }
"""

_attn_res_norm_kernel = (
    mx.fast.metal_kernel(
        name="attn_res_rmsnorm_fused",
        input_names=[
            "b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7",
            "ir0", "ir1", "ir2", "ir3", "ir4", "ir5", "ir6", "ir7",
            "partial", "w_eff", "norm_w", "eps",
        ],
        output_names=["out", "p_inv_rms"],
        header=_ATTN_RES_NORM_HEADER,
        source=_ATTN_RES_NORM_SOURCE,
    )
    if mx.metal.is_available()
    else None
)
_attn_res_dummy_f32: Optional[mx.array] = None

_ATTN_RES_SOURCE = """
    constexpr int NACC = K + 2;
    constexpr int NSIMD = THREADS / 32;

    auto n = threadgroup_position_in_grid.y;
    auto tid = thread_position_in_threadgroup.x;
    auto lane = thread_index_in_simdgroup;
    auto sg = simdgroup_index_in_threadgroup;

    auto partial_ = partial + n * D;

    float acc[NACC];
    for (int i = 0; i < NACC; ++i) {
      acc[i] = 0.0f;
    }
    for (uint d = tid; d < D; d += THREADS) {
      float w = static_cast<float>(w_eff[d]);
      float pv = static_cast<float>(partial_[d]);
      for (int k = 0; k < K; ++k) {
        acc[k] += static_cast<float>(raw[(k * N + n) * D + d]) * w;
      }
      acc[K] += pv * w;
      acc[K + 1] += pv * pv;
    }

    threadgroup float shm[NACC * NSIMD];
    for (int i = 0; i < NACC; ++i) {
      float s = simd_sum(acc[i]);
      if (lane == 0) {
        shm[i * NSIMD + sg] = s;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float weights[K + 1];
    if (tid == 0) {
      float tot[NACC];
      for (int i = 0; i < NACC; ++i) {
        tot[i] = 0.0f;
        for (int j = 0; j < NSIMD; ++j) {
          tot[i] += shm[i * NSIMD + j];
        }
      }
      float rinv = metal::rsqrt(tot[K + 1] / D + eps[0]);
      float logits[K + 1];
      float m = -1e30f;
      for (int k = 0; k < K; ++k) {
        logits[k] = tot[k] * inv_rms[k * N + n];
        m = metal::max(m, logits[k]);
      }
      logits[K] = tot[K] * rinv;
      m = metal::max(m, logits[K]);
      float denom = 0.0f;
      for (int k = 0; k <= K; ++k) {
        logits[k] = metal::exp(logits[k] - m);
        denom += logits[k];
      }
      for (int k = 0; k <= K; ++k) {
        weights[k] = logits[k] / denom;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float wp = weights[K];
    auto out_ = out + n * D;
    for (uint d = tid; d < D; d += THREADS) {
      float o = wp * static_cast<float>(partial_[d]);
      for (int k = 0; k < K; ++k) {
        o += weights[k] * static_cast<float>(raw[(k * N + n) * D + d]);
      }
      out_[d] = static_cast<InT>(o);
    }
"""

_attn_res_kernel = (
    mx.fast.metal_kernel(
        name="attnres_mix",
        input_names=["raw", "inv_rms", "partial", "w_eff", "eps", "N"],
        output_names=["out"],
        source=_ATTN_RES_SOURCE,
    )
    if mx.metal.is_available()
    else None
)

_ATTN_RES_THREADS = 512
_attn_res_eps_cache: Dict[float, mx.array] = {}


@mx.compile
def _attn_res_combine_reference(raw, inv_rms, partial_sum, w_eff, eps):
    pf = partial_sum.astype(mx.float32)
    p_logit = (pf @ w_eff) * mx.rsqrt((pf * pf).mean(axis=-1) + eps)
    logits = mx.concatenate([(raw.astype(mx.float32) @ w_eff) * inv_rms, p_logit[None]])
    p = mx.softmax(logits, axis=0, precise=True)
    out = (p[:-1, ..., None] * raw).sum(axis=0) + p[-1, ..., None] * partial_sum
    return out.astype(partial_sum.dtype)


def attn_res_combine(
    raw: mx.array,
    inv_rms: mx.array,
    partial_sum: mx.array,
    w_eff: mx.array,
    eps: float,
    use_kernel: bool = True,
) -> mx.array:
    """Combine with the Metal kernel when it can run, else with the reference."""
    if use_kernel and _attn_res_kernel is not None and mx.default_device() == mx.gpu:
        K, D = raw.shape[0], raw.shape[-1]
        N = raw.size // (K * D)
        eps_arr = _attn_res_eps_cache.get(eps)
        if eps_arr is None:
            eps_arr = _attn_res_eps_cache.setdefault(
                eps, mx.array([eps], dtype=mx.float32)
            )
        return _attn_res_kernel(
            inputs=[raw, inv_rms, partial_sum, w_eff, eps_arr, N],
            template=[
                ("InT", partial_sum.dtype),
                ("K", K),
                ("D", D),
                ("THREADS", _ATTN_RES_THREADS),
            ],
            grid=(_ATTN_RES_THREADS, N, 1),
            threadgroup=(_ATTN_RES_THREADS, 1, 1),
            output_shapes=[partial_sum.shape],
            output_dtypes=[partial_sum.dtype],
        )[0]
    return _attn_res_combine_reference(raw, inv_rms, partial_sum, w_eff, eps)


def attn_res_norm_combine(
    blocks_list: List[mx.array],
    inv_rms_list: List[mx.array],
    partial_sum: mx.array,
    w_eff: mx.array,
    norm_weight: mx.array,
    eps: float,
    *,
    emit_inv_rms: bool = False,
) -> Optional[Tuple[mx.array, Optional[mx.array]]]:
    """Fused pointer-direct AttnRes combine + RMSNorm (+ optional partial_sum inv_rms emit) for K <= 8."""
    global _attn_res_dummy_f32
    K = len(blocks_list)
    D = partial_sum.shape[-1]
    if (
        _attn_res_norm_kernel is None
        or mx.default_device() != mx.gpu
        or K > 8
        or D < 1024
        or (D % 1024) != 0
        or partial_sum.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None

    N = partial_sum.size // D
    eps_arr = _attn_res_eps_cache.get(eps)
    if eps_arr is None:
        eps_arr = _attn_res_eps_cache.setdefault(
            eps, mx.array([eps], dtype=mx.float32)
        )
    if _attn_res_dummy_f32 is None:
        _attn_res_dummy_f32 = mx.zeros((1,), dtype=mx.float32)

    b_args = [blocks_list[k] if k < K else partial_sum for k in range(8)]
    ir_args = [inv_rms_list[k] if k < K else _attn_res_dummy_f32 for k in range(8)]
    out, p_ir = _attn_res_norm_kernel(
        inputs=[*b_args, *ir_args, partial_sum, w_eff, norm_weight, eps_arr],
        template=[
            ("InT", partial_sum.dtype),
            ("K", K),
            ("D", D),
            ("EMIT_INV_RMS", emit_inv_rms),
        ],
        grid=(256, N, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[partial_sum.shape, (N,) if emit_inv_rms else (1,)],
        output_dtypes=[partial_sum.dtype, mx.float32],
    )
    return out, (p_ir if emit_inv_rms else None)
