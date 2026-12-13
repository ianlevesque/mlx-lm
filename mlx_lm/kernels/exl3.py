# Copyright © 2026 Apple Inc.

"""EXL3 (B12X trellis_t256 ``lut_e4m3`` / ``mcg`` / ``mul1``) codecs and Metal kernels."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import mlx.core as mx
import numpy as np

from mlx_lm.kernels.common import scalar
from mlx_lm.kernels.sparse_attention import (
    TENSOR_OPS as _SMLA_TENSOR_OPS,
    is_available as _smla_is_available,
)

__all__ = [
    "CODEBOOK_IDS",
    "HAD_BLOCK",
    "LUT_E4M3",
    "MCG",
    "MUL1",
    "direct_table_e4m3_u8",
    "direct_table_f16",
    "exl3_linear_forward",
    "exl3_reconstruct_rotated",
    "exl3_reconstruct_selected_experts",
    "exl3_switch_glu_combine",
    "exl3_switch_glu_forward",
    "exl3_switch_linear_forward",
    "hadamard_128",
    "lut_e4m3_value_table_f16",
    "lut_e4m3_value_table_u8",
    "normalize_codebook",
    "tile_position_map_np",
]

HAD_BLOCK = 128
LUT_E4M3 = "lut_e4m3"
MCG = "mcg"
MUL1 = "mul1"

CODEBOOK_IDS = {
    LUT_E4M3: 0,
    MCG: 1,
    MUL1: 2,
}

MCG_MULTIPLIER = 0xCBAC1FED
EXL3_MCG_MULT = 0x73322345
EXL3_MUL1_MULT = 0x32422325

_E4M3_POSITIVE_TRANSITIONS = (
    17, 51, 85, 119, 153, 187, 221, 255, 289, 323, 357, 391, 426, 460,
    494, 528, 579, 647, 715, 783, 851, 919, 987, 1055, 1157, 1293, 1429,
    1565, 1701, 1837, 1973, 2108, 2312, 2583, 2854, 3124, 3395, 3665,
    3934, 4203, 4606, 5141, 5674, 6205, 6732, 7258, 7779, 8298, 9070,
    10085, 11084, 12065, 13026, 13967, 14885, 15781, 17081, 18725, 20265,
    21696, 23017, 24229, 25332, 26330, 27637, 29054, 30143,
    30957, 31548, 31967, 32255, 32447, 32617, 32717, 32753, 32764, 32767,
)


def normalize_codebook(codebook: str | int) -> str:
    if isinstance(codebook, int):
        val = int(codebook) & 0xFFFFFFFF
        if val in (MCG_MULTIPLIER, EXL3_MCG_MULT):
            return MCG
        if val == EXL3_MUL1_MULT:
            return MUL1
        raise ValueError(f"Unsupported EXL3 codebook sentinel {val:#010x}")
    name = str(codebook).strip().lower()
    if name in ("exl3_k2_lut_e4m3", LUT_E4M3):
        return LUT_E4M3
    if name in CODEBOOK_IDS:
        return name
    raise ValueError(
        f"Unsupported EXL3 codebook {codebook!r}; expected 'lut_e4m3', 'mcg', or 'mul1'"
    )


def _e4m3fn_to_float16_np(codes_u8: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 float16 decode of float8_e4m3fn bytes (0..255)."""
    b = codes_u8.astype(np.uint16)
    sign = (b >> 7) & 1
    exp = (b >> 3) & 0xF
    mant = b & 0x7

    # float16 bias is 15; e4m3fn bias is 7 -> normal f16_exp = exp + 8.
    # Subnormal e4m3fn: (-1)^s * 2^-6 * (mant / 8) -> exact normal in f16!
    out = np.zeros_like(b, dtype=np.float32)
    is_nan = (exp == 15) & (mant == 7)
    is_sub = (exp == 0) & (mant != 0)
    is_norm = (exp > 0) & ~is_nan

    out[is_sub] = np.ldexp(mant[is_sub].astype(np.float32) / 8.0, -6)
    out[is_norm] = np.ldexp(
        1.0 + mant[is_norm].astype(np.float32) / 8.0,
        exp[is_norm].astype(np.int32) - 7,
    )
    out[is_nan] = np.nan
    out = np.where(sign == 1, -out, out)
    # Preserve +0.0 for code 0x00 and -0.0 for code 0x80
    neg_zero = b == 0x80
    f16 = out.astype(np.float16)
    if np.any(neg_zero):
        f16_bits = f16.view(np.uint16).copy()
        f16_bits[neg_zero] = 0x8000
        f16 = f16_bits.view(np.float16)
    return f16


@lru_cache(maxsize=1)
def lut_e4m3_value_table_u8_np() -> np.ndarray:
    """4 KiB lut_e4m3 value table (most frequent E4M3 byte per 16 ranks)."""
    ranks = np.arange(1 << 16, dtype=np.int64)
    negative = ranks < 0x8000
    pos_off = ranks & 0x7FFF
    pos_off = np.where(negative, pos_off ^ 0x7FFF, pos_off)
    transitions = np.asarray(_E4M3_POSITIVE_TRANSITIONS, dtype=np.int64)
    magnitude = np.searchsorted(transitions, pos_off, side="right")
    sign = np.where(negative & (magnitude != 0), 0x80, 0)
    codes = (magnitude | sign).astype(np.uint8).reshape(1 << 12, 16)

    result = np.empty(1 << 12, dtype=np.uint8)
    for idx in range(1 << 12):
        vals, counts = np.unique(codes[idx], return_counts=True)
        result[idx] = vals[counts == counts.max()].min()
    return result


@lru_cache(maxsize=1)
def lut_e4m3_value_table_u8() -> mx.array:
    return mx.array(lut_e4m3_value_table_u8_np())


@lru_cache(maxsize=1)
def lut_e4m3_value_table_f16() -> mx.array:
    return mx.array(_e4m3fn_to_float16_np(lut_e4m3_value_table_u8_np()))


def _lut_e4m3_permutation_np(codewords: np.ndarray, bits: int) -> np.ndarray:
    if bits not in (2, 3, 4):
        raise ValueError(f"lut_e4m3 supports bits in (2, 3, 4), got {bits}")
    width = 16 - bits
    hmask = (1 << width) - 1
    bmask = (1 << bits) - 1
    cw = codewords.astype(np.uint64) & 0xFFFF
    hist = cw >> bits
    branch = cw & bmask
    mixed = hist ^ (hist >> 11)
    mixed = (mixed ^ (mixed << 11)) & hmask
    prod = (np.uint64(0x3FA7D929) * mixed + np.uint64(0xC928FD8E)) & np.uint64(0xFFFFFFFF)
    low = prod & np.uint64(hmask)
    bkey = prod >> np.uint64(32 - bits)
    rev_b = np.zeros_like(branch)
    for i in range(bits):
        rev_b |= ((branch >> i) & np.uint64(1)) << np.uint64(bits - 1 - i)
    high = rev_b ^ bkey
    return ((high << np.uint64(width)) | low).astype(np.int64)


def _mcg_decode_f16_np() -> np.ndarray:
    """B12X MCG (0xCBAC1FED) 65,536-state procedural FP16 table."""
    cw = np.arange(1 << 16, dtype=np.uint32)
    x = (cw * np.uint32(MCG_MULTIPLIER)) & np.uint32(0xFFFFFFFF)
    lo_bits = ((x & np.uint32(0x03FF)) | np.uint32(0x3C00)).astype(np.uint16)
    hi_bits = (((x >> np.uint32(16)) & np.uint32(0x83FF)) | np.uint32(0x3C00)).astype(np.uint16)
    # Match lop3 FP16 pair sum: signed half + unsigned half offset
    lo = lo_bits.view(np.float16).astype(np.float32)
    hi = hi_bits.view(np.float16).astype(np.float32)
    sign = np.where((x & np.uint32(0x80000000)) != 0, -1.0, 1.0).astype(np.float32)
    val = (np.abs(hi) + lo - 2.0) * sign
    return val.astype(np.float16)


def _mul1_decode_f16_np() -> np.ndarray:
    """ExLlamaV3 MUL1 (0x32422325) 65,536-state procedural FP16 table."""
    cw = np.arange(1 << 16, dtype=np.uint32)
    x = (cw * np.uint32(EXL3_MUL1_MULT)) & np.uint32(0xFFFFFFFF)
    a_bits = (((x >> np.uint32(22)) & np.uint32(0x03FF)) | np.uint32(0x3C00)).astype(np.uint16)
    b_bits = (((x >> np.uint32(12)) & np.uint32(0x03FF)) | np.uint32(0x3C00)).astype(np.uint16)
    sgn = np.where((x & np.uint32(0x0800)) != 0, -1.0, 1.0).astype(np.float32)
    a = a_bits.view(np.float16).astype(np.float32) - 1.5
    b = b_bits.view(np.float16).astype(np.float32) - 1.5
    return ((a + b) * 1.7320508 * sgn).astype(np.float16)


@lru_cache(maxsize=16)
def direct_table_f16_np(codebook: str, bits: int) -> np.ndarray:
    cb = normalize_codebook(codebook)
    if cb == LUT_E4M3:
        vtab_f16 = _e4m3fn_to_float16_np(lut_e4m3_value_table_u8_np())
        perm = _lut_e4m3_permutation_np(np.arange(1 << 16, dtype=np.int64), bits)
        return np.ascontiguousarray(vtab_f16[perm >> 4])
    if cb == MCG:
        return np.ascontiguousarray(_mcg_decode_f16_np())
    if cb == MUL1:
        return np.ascontiguousarray(_mul1_decode_f16_np())
    raise ValueError(f"Unsupported codebook {cb!r}")


@lru_cache(maxsize=16)
def direct_table_f16(codebook: str, bits: int) -> mx.array:
    arr = mx.array(direct_table_f16_np(codebook, bits))
    mx.eval(arr)
    return arr


@lru_cache(maxsize=8)
def direct_table_e4m3_u8_np(bits: int) -> np.ndarray:
    """64 KiB uint8 direct float8_e4m3fn byte table for LUT_E4M3 (fits in half of 128 KiB L1D)."""
    vtab_u8 = lut_e4m3_value_table_u8_np()
    perm = _lut_e4m3_permutation_np(np.arange(1 << 16, dtype=np.int64), bits)
    return np.ascontiguousarray(vtab_u8[perm >> 4])


@lru_cache(maxsize=8)
def direct_table_e4m3_u8(bits: int) -> mx.array:
    arr = mx.array(direct_table_e4m3_u8_np(bits))
    mx.eval(arr)
    return arr


def _gemv_direct_table(codebook: str, bits: int) -> tuple[mx.array, bool]:
    cb = normalize_codebook(codebook)
    if cb == LUT_E4M3:
        return direct_table_e4m3_u8(bits), True
    return direct_table_f16(cb, bits), False


@lru_cache(maxsize=1)
def tile_position_map_np() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rows[256], cols[256], inv_perm[16, 16]) mapping state index <-> (n, k)."""
    rows = np.empty(256, dtype=np.int32)
    cols = np.empty(256, dtype=np.int32)
    inv = np.empty((16, 16), dtype=np.int32)
    for lane in range(32):
        r = lane % 4
        n0 = 2 * (lane // 8) + ((lane >> 2) & 1)
        ks = (2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9)
        for j in range(8):
            idx = lane * 8 + j
            rr = n0 + (8 if j >= 4 else 0)
            cc = ks[j % 4]
            rows[idx] = rr
            cols[idx] = cc
            inv[rr, cc] = idx
    return rows, cols, inv


@lru_cache(maxsize=1)
def _tile_inv_perm_mx() -> mx.array:
    return mx.array(tile_position_map_np()[2].reshape(-1))


def hadamard_128(x: mx.array) -> mx.array:
    """Normalized block-128 Walsh-Hadamard transform along the last axis."""
    orig_shape = x.shape
    if orig_shape[-1] % HAD_BLOCK != 0:
        raise ValueError(
            f"EXL3 Hadamard axis must be a multiple of {HAD_BLOCK}, got {orig_shape[-1]}"
        )
    x_blk = x.reshape(-1, HAD_BLOCK)
    y = mx.hadamard_transform(x_blk, scale=HAD_BLOCK**-0.5)
    return y.reshape(orig_shape)


def _unpack_cyclic_states_mlx(packed: mx.array, bits: int) -> mx.array:
    """Pure-MLX unpack of [..., 16*bits] int16 native tiles -> [..., 256] int32 cyclic states."""
    if bits not in (2, 3, 4):
        raise ValueError(f"Pure-MLX trellis unpack supports bits in (2, 3, 4), got {bits}")
    lead_shape = packed.shape[:-1]
    wpt = 16 * bits
    if packed.shape[-1] != wpt:
        raise ValueError(f"Expected last dim {wpt} for bits={bits}, got {packed.shape[-1]}")

    # Unflip adjacent uint16 pairs -> [W, 16, bits] uint16 words
    flat_u16 = (
        packed.reshape(-1, wpt // 2, 2)[..., ::-1]
        .reshape(-1, 16, bits)
        .astype(mx.uint32)
        & 0xFFFF
    )
    shifts_16 = mx.arange(15, -1, -1, dtype=mx.uint32)
    # [W, 16, bits, 16] -> [W, 16, 16*bits] -> [W, 16, 16, bits]
    bitstream = ((flat_u16[..., None] >> shifts_16) & 1).reshape(-1, 16, 16, bits)
    sym_weights = mx.array(1, dtype=mx.uint32) << mx.arange(
        bits - 1, -1, -1, dtype=mx.uint32
    )
    edges = (bitstream * sym_weights).sum(axis=-1).reshape(-1, 256)  # [W, 256] uint32

    lags = (16 + bits - 1) // bits
    states = mx.zeros_like(edges)
    for lag in range(lags):
        rolled = edges if lag == 0 else mx.concatenate([edges[:, -lag:], edges[:, :-lag]], axis=-1)
        states = states | (rolled << (lag * bits))
    states = (states & 0xFFFF).astype(mx.int32)
    return states.reshape(*lead_shape, 256)


def _reconstruct_rotated_mlx(
    trellis: mx.array,
    *,
    bits: int,
    codebook: str,
    out_dtype: mx.Dtype,
) -> mx.array:
    """Pure-MLX decode of [..., N_tiles, K_tiles, 16*bits] int16 -> [..., N, K]."""
    lead = trellis.shape[:-3]
    nt, kt, _ = trellis.shape[-3:]
    states = _unpack_cyclic_states_mlx(trellis, bits)  # [..., nt, kt, 256]
    dtab = direct_table_f16(codebook, bits)
    vals = dtab[states]  # [..., nt, kt, 256] float16
    tiles = mx.take(vals, _tile_inv_perm_mx(), axis=-1).reshape(*lead, nt, kt, 16, 16)
    # Permute (..., nt, kt, 16_n, 16_k) -> (..., nt, 16_n, kt, 16_k)
    ndim_lead = len(lead)
    axes = list(range(ndim_lead)) + [
        ndim_lead,
        ndim_lead + 2,
        ndim_lead + 1,
        ndim_lead + 3,
    ]
    w_rot = mx.transpose(tiles, axes).reshape(*lead, nt * 16, kt * 16)
    return w_rot.astype(out_dtype)


# ---------------------------------------------------------------------------
# Custom Apple Silicon Metal Kernels (compiled lazily on Metal GPU only)
# ---------------------------------------------------------------------------

_METAL_HEADER = """
inline void had128_simd(thread float (&v)[4], uint lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3;
    v[2] = a0 - a2; v[3] = a1 - a3;
    for (uint s = 0; s < 5; ++s) {
        uint mask = 1u << s;
        bool neg = (lane & mask) != 0u;
        for (int i = 0; i < 4; ++i) {
            float other = simd_shuffle_xor(v[i], ushort(mask));
            v[i] = neg ? (other - v[i]) : (other + v[i]);
        }
    }
    constexpr float kScale = 0.08838834764831845f;
    for (int i = 0; i < 4; ++i) {
        v[i] *= kScale;
    }
}

inline half decode_e4m3_u8_scaled(uchar b_u8) {
    uint b = uint(b_u8);
    ushort bits = ushort(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
    return as_type<half>(bits);
}

inline float decode_dtab_elem(uchar b_u8) {
    return float(decode_e4m3_u8_scaled(b_u8));
}

inline float decode_dtab_elem(half h) {
    return float(h);
}

template <int BITS>
inline void unpack_states8(const device int16_t* tile_ptr, uint lane, thread uint16_t (&st)[8]) {
    const device uint16_t* u16 = reinterpret_cast<const device uint16_t*>(tile_ptr);
    if (BITS == 2) {
        uint16_t my_w = u16[lane ^ 1u];
        uint16_t prev_w = simd_shuffle(my_w, ushort((lane + 31u) & 31u));
        uint32_t s32 = (uint32_t(prev_w) << 16) | uint32_t(my_w);
        for (int j = 0; j < 8; ++j) {
            st[j] = uint16_t((s32 >> (14 - 2 * j)) & 0xFFFFu);
        }
    } else {
        uint span = lane >> 1;
        uint64_t acc = 0ull;
        for (int w = 0; w < BITS; ++w) {
            acc = (acc << 16) | uint64_t(u16[(span * uint(BITS) + uint(w)) ^ 1u]);
        }
        constexpr uint lane_bits = uint(8 * BITS);
        constexpr uint64_t mask_lane = (1ull << lane_bits) - 1ull;
        uint32_t my_b = ((lane & 1u) == 0u)
            ? uint32_t((acc >> lane_bits) & mask_lane)
            : uint32_t(acc & mask_lane);
        uint32_t prev_b = simd_shuffle(my_b, ushort((lane + 31u) & 31u));
        uint64_t s64 = (uint64_t(prev_b) << lane_bits) | uint64_t(my_b);
        for (int j = 0; j < 8; ++j) {
            st[j] = uint16_t((s64 >> ((7 - j) * BITS)) & 0xFFFFull);
        }
    }
}

template <int BITS>
inline uint lut_e4m3_perm12(uint16_t cw) {
    constexpr uint width = uint(16 - BITS);
    constexpr uint hmask = (1u << width) - 1u;
    constexpr uint bmask = (1u << BITS) - 1u;
    uint hist = uint(cw) >> BITS;
    uint branch = uint(cw) & bmask;
    uint mixed = hist ^ (hist >> 11);
    mixed = (mixed ^ (mixed << 11)) & hmask;
    uint prod = 0x3FA7D929u * mixed + 0xC928FD8Eu;
    uint low_top = (prod & hmask) >> 4;
    uint bkey = prod >> uint(32 - BITS);
    uint rev_b = (BITS == 2)
        ? (((branch & 1u) << 1) | (branch >> 1))
        : ((BITS == 3)
            ? (((branch & 1u) << 2) | (branch & 2u) | (branch >> 2))
            : (((branch & 1u) << 3) | ((branch & 2u) << 1) | ((branch & 4u) >> 1) | (branch >> 3)));
    return ((rev_b ^ bkey) << uint(width - 4u)) | low_top;
}

template <int CODEBOOK, int BITS, typename DTabPtr>
inline half decode_trellis_half(
    uint16_t cw,
    const threadgroup uchar* vtab_tg_u8,
    DTabPtr dtab
) {
    if (CODEBOOK == 0) {
        return decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<BITS>(cw)]);
    }
    return dtab[uint(cw)];
}

template <int CODEBOOK, int BITS, typename DTabPtr>
inline float decode_trellis_val(
    uint16_t cw,
    const threadgroup uchar* vtab_tg_u8,
    DTabPtr dtab
) {
    constexpr float kScale = (CODEBOOK == 0) ? 256.0f : 1.0f;
    return float(decode_trellis_half<CODEBOOK, BITS>(cw, vtab_tg_u8, dtab)) * kScale;
}

template <int ACT>
inline float exl3_glu_pair(float g, float u, float beta, float lbeta) {
    if (ACT == 2) {
        float sig = 1.0f / (1.0f + metal::exp(-g));
        float a = beta * metal::precise::tanh(g / beta) * sig;
        float us = (lbeta > 0.0f) ? (lbeta * metal::precise::tanh(u / lbeta)) : u;
        return a * us;
    }
    if (ACT == 1) {
        return 0.5f * g * (1.0f + metal::precise::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    }
    return (g / (1.0f + metal::exp(-g))) * u;
}
"""

_RECONSTRUCT_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint kt = threadgroup_position_in_grid.x * uint(SPT) + sg;
    uint nt = threadgroup_position_in_grid.y;
    uint batch = threadgroup_position_in_grid.z;

    threadgroup uchar vtab_tg[4096];
    if (CODEBOOK == 0) {
        for (uint i = tid; i < 4096u; i += uint(32 * SPT)) {
            vtab_tg[i] = vtab[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (kt >= uint(K_TILES) || nt >= uint(N_TILES)) {
        return;
    }

    constexpr uint WPT = uint(16 * BITS);
    size_t tile_idx = (size_t(batch) * size_t(N_TILES) + size_t(nt)) * size_t(K_TILES) + size_t(kt);
    const device int16_t* tile_ptr = trellis + tile_idx * size_t(WPT);

    uint16_t st[8];
    unpack_states8<BITS>(tile_ptr, lane, st);

    uint r_col = lane & 3u;
    uint n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    uint ks[4] = {2u * r_col, 2u * r_col + 1u, 2u * r_col + 8u, 2u * r_col + 9u};

    size_t N = size_t(N_TILES) * 16u;
    size_t K = size_t(K_TILES) * 16u;
    device OUT_T* out_mat = out + size_t(batch) * N * K;

    for (int j = 0; j < 4; ++j) {
        float v0 = decode_trellis_val<CODEBOOK, BITS>(st[j], vtab_tg, dtab);
        float v1 = decode_trellis_val<CODEBOOK, BITS>(st[j + 4], vtab_tg, dtab);
        out_mat[(size_t(nt) * 16u + n0) * K + size_t(kt) * 16u + ks[j]] = static_cast<OUT_T>(v0);
        out_mat[(size_t(nt) * 16u + n0 + 8u) * K + size_t(kt) * 16u + ks[j]] = static_cast<OUT_T>(v1);
    }
"""

_RECONSTRUCT_INDEXED_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint kt = threadgroup_position_in_grid.x * uint(SPT) + sg;
    uint nt = threadgroup_position_in_grid.y;
    uint slot = threadgroup_position_in_grid.z;

    threadgroup uchar vtab_tg[4096];
    if (CODEBOOK == 0) {
        for (uint i = tid; i < 4096u; i += uint(32 * SPT)) {
            vtab_tg[i] = vtab[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (kt >= uint(K_TILES) || nt >= uint(N_TILES)) {
        return;
    }

    uint expert = uint(expert_ids[slot]);
    constexpr uint WPT = uint(16 * BITS);
    size_t tile_idx = (size_t(expert) * size_t(N_TILES) + size_t(nt)) * size_t(K_TILES) + size_t(kt);
    const device int16_t* tile_ptr = trellis + tile_idx * size_t(WPT);

    uint16_t st[8];
    unpack_states8<BITS>(tile_ptr, lane, st);

    uint r_col = lane & 3u;
    uint n0 = 2u * (lane >> 3) + ((lane >> 2) & 1u);
    uint ks[4] = {2u * r_col, 2u * r_col + 1u, 2u * r_col + 8u, 2u * r_col + 9u};

    size_t N = size_t(N_TILES) * 16u;
    size_t K = size_t(K_TILES) * 16u;
    device OUT_T* out_mat = out + size_t(slot) * N * K;

    for (int j = 0; j < 4; ++j) {
        float v0 = decode_trellis_val<CODEBOOK, BITS>(st[j], vtab_tg, dtab);
        float v1 = decode_trellis_val<CODEBOOK, BITS>(st[j + 4], vtab_tg, dtab);
        out_mat[(size_t(nt) * 16u + n0) * K + size_t(kt) * 16u + ks[j]] = static_cast<OUT_T>(v0);
        out_mat[(size_t(nt) * 16u + n0 + 8u) * K + size_t(kt) * 16u + ks[j]] = static_cast<OUT_T>(v1);
    }
"""

_MOE_PRE_HAD_DUAL_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint blk = threadgroup_position_in_grid.x;
    uint slot = threadgroup_position_in_grid.y;

    uint tok = slot / uint(TOP_K);
    uint expert = uint(inds[slot]);
    size_t col = size_t(blk) * 128u + size_t(lane) * 4u;
    size_t x_off = size_t(tok) * size_t(H) + col;
    size_t s_off = size_t(expert) * size_t(H) + col;
    size_t o_off = size_t(slot) * size_t(H) + col;

    float x0 = float(x[x_off + 0u]);
    float x1 = float(x[x_off + 1u]);
    float x2 = float(x[x_off + 2u]);
    float x3 = float(x[x_off + 3u]);

    float vg[4] = {
        x0 * float(gate_suh[s_off + 0u]),
        x1 * float(gate_suh[s_off + 1u]),
        x2 * float(gate_suh[s_off + 2u]),
        x3 * float(gate_suh[s_off + 3u])
    };
    had128_simd(vg, lane);
    for (uint i = 0; i < 4u; ++i) {
        xh_gate[o_off + i] = half(vg[i]);
    }

    float vu[4] = {
        x0 * float(up_suh[s_off + 0u]),
        x1 * float(up_suh[s_off + 1u]),
        x2 * float(up_suh[s_off + 2u]),
        x3 * float(up_suh[s_off + 3u])
    };
    had128_simd(vu, lane);
    for (uint i = 0; i < 4u; ++i) {
        xh_up[o_off + i] = half(vu[i]);
    }
"""

_MOE_GATE_UP_GEMV_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint nt = threadgroup_position_in_grid.x;
    uint slot = threadgroup_position_in_grid.y;

    threadgroup float part_g[SPT][16];
    threadgroup float part_u[SPT][16];

    uint expert = uint(inds[slot]);
    uint r_col = lane & 3u;
    uint n0 = lane >> 2;
    uint ks0 = 2u * r_col, ks1 = ks0 + 1u, ks2 = ks0 + 8u, ks3 = ks0 + 9u;

    constexpr uint WPT = uint(16 * BITS);
    size_t tile_base = (size_t(expert) * size_t(N_TILES) + size_t(nt)) * size_t(K_TILES) * size_t(WPT);
    const device half* xg_row = xh_gate + size_t(slot) * size_t(K_TILES * 16);
    const device half* xu_row = xh_up + size_t(slot) * size_t(K_TILES * 16);

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint kt = sg; kt < uint(K_TILES); kt += uint(SPT)) {
        size_t kbase = size_t(kt) * 16u;
        float xg[4] = {
            float(xg_row[kbase + ks0]), float(xg_row[kbase + ks1]),
            float(xg_row[kbase + ks2]), float(xg_row[kbase + ks3])
        };
        float xu[4] = {
            float(xu_row[kbase + ks0]), float(xu_row[kbase + ks1]),
            float(xu_row[kbase + ks2]), float(xu_row[kbase + ks3])
        };

        uint16_t gst[8], ust[8];
        size_t toff = tile_base + size_t(kt) * size_t(WPT);
        unpack_states8<BITS>(gate_trellis + toff, lane, gst);
        unpack_states8<BITS>(up_trellis + toff, lane, ust);

        for (int j = 0; j < 4; ++j) {
            g0 += decode_dtab_elem(dtab[uint(gst[j])]) * xg[j];
            g1 += decode_dtab_elem(dtab[uint(gst[j + 4])]) * xg[j];
            u0 += decode_dtab_elem(dtab[uint(ust[j])]) * xu[j];
            u1 += decode_dtab_elem(dtab[uint(ust[j + 4])]) * xu[j];
        }
    }

    g0 += simd_shuffle_xor(g0, 1); g0 += simd_shuffle_xor(g0, 2);
    g1 += simd_shuffle_xor(g1, 1); g1 += simd_shuffle_xor(g1, 2);
    u0 += simd_shuffle_xor(u0, 1); u0 += simd_shuffle_xor(u0, 2);
    u1 += simd_shuffle_xor(u1, 1); u1 += simd_shuffle_xor(u1, 2);

    if (r_col == 0u) {
        part_g[sg][n0] = g0;
        part_g[sg][n0 + 8u] = g1;
        part_u[sg][n0] = u0;
        part_u[sg][n0 + 8u] = u1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        float sg_sum = 0.0f, su_sum = 0.0f;
        for (int s = 0; s < SPT; ++s) {
            sg_sum += part_g[s][tid];
            su_sum += part_u[s][tid];
        }
        constexpr float kOutScale = E4M3_U8 ? 256.0f : 1.0f;
        size_t out_idx = size_t(slot) * size_t(N_TILES * 16) + size_t(nt) * 16u + size_t(tid);
        gate_rot[out_idx] = sg_sum * kOutScale;
        up_rot[out_idx] = su_sum * kOutScale;
    }
"""

_MOE_MID_ACT_HAD_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint sg = (ROWS_PER_TG > 1) ? simdgroup_index_in_threadgroup : 0u;
    uint blk = threadgroup_position_in_grid.x;
    uint slot = threadgroup_position_in_grid.y * uint(ROWS_PER_TG) + sg;
    if (slot >= uint(M_ROWS)) {
        return;
    }

    uint expert = uint(inds[slot]);
    size_t col = size_t(blk) * 128u + size_t(lane) * 4u;
    size_t r_off = size_t(slot) * size_t(I_DIM) + col;
    size_t s_off = size_t(expert) * size_t(I_DIM) + col;

    float4 g4 = *reinterpret_cast<const device float4*>(gate_rot + r_off);
    float4 u4 = *reinterpret_cast<const device float4*>(up_rot + r_off);
    float vg[4] = {g4[0], g4[1], g4[2], g4[3]};
    float vu[4] = {u4[0], u4[1], u4[2], u4[3]};
    had128_simd(vg, lane);
    had128_simd(vu, lane);

    float b_val = float(beta);
    float lb_val = float(lbeta);
    float vh[4];
    for (uint i = 0; i < 4u; ++i) {
        float g = vg[i] * float(gate_svh[s_off + i]);
        float u = vu[i] * float(up_svh[s_off + i]);
        vh[i] = exl3_glu_pair<ACT>(g, u, b_val, lb_val) * float(down_suh[s_off + i]);
    }
    had128_simd(vh, lane);
    *reinterpret_cast<device half4*>(h_rot + r_off) = half4(
        half(vh[0]), half(vh[1]), half(vh[2]), half(vh[3]));
"""

_MOE_SINGLE_GEMV_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint nt = threadgroup_position_in_grid.x;
    uint slot = threadgroup_position_in_grid.y;

    threadgroup float part_y[SPT][16];

    uint expert = INDEXED ? uint(inds[slot]) : 0u;
    uint r_col = lane & 3u;
    uint n0 = lane >> 2;
    uint ks0 = 2u * r_col, ks1 = ks0 + 1u, ks2 = ks0 + 8u, ks3 = ks0 + 9u;

    constexpr uint WPT = uint(16 * BITS);
    size_t tile_base = (size_t(expert) * size_t(N_TILES) + size_t(nt)) * size_t(K_TILES) * size_t(WPT);
    const device half* x_row = xh + size_t(slot) * size_t(K_TILES * 16);

    float y0 = 0.0f, y1 = 0.0f;
    for (uint kt = sg; kt < uint(K_TILES); kt += uint(SPT)) {
        size_t kbase = size_t(kt) * 16u;
        float xv[4] = {
            float(x_row[kbase + ks0]), float(x_row[kbase + ks1]),
            float(x_row[kbase + ks2]), float(x_row[kbase + ks3])
        };
        uint16_t st[8];
        unpack_states8<BITS>(trellis + tile_base + size_t(kt) * size_t(WPT), lane, st);
        for (int j = 0; j < 4; ++j) {
            y0 += decode_dtab_elem(dtab[uint(st[j])]) * xv[j];
            y1 += decode_dtab_elem(dtab[uint(st[j + 4])]) * xv[j];
        }
    }

    y0 += simd_shuffle_xor(y0, 1); y0 += simd_shuffle_xor(y0, 2);
    y1 += simd_shuffle_xor(y1, 1); y1 += simd_shuffle_xor(y1, 2);

    if (r_col == 0u) {
        part_y[sg][n0] = y0;
        part_y[sg][n0 + 8u] = y1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        float acc = 0.0f;
        for (int s = 0; s < SPT; ++s) {
            acc += part_y[s][tid];
        }
        constexpr float kOutScale = E4M3_U8 ? 256.0f : 1.0f;
        y_rot[size_t(slot) * size_t(N_TILES * 16) + size_t(nt) * 16u + size_t(tid)] = acc * kOutScale;
    }
"""

_MOE_POST_HAD_COMBINE_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint blk = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;

    size_t col = size_t(blk) * 128u + size_t(lane) * 4u;
    if (COMBINE) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0; k < uint(TOP_K); ++k) {
            uint slot = row * uint(TOP_K) + k;
            uint expert = uint(inds[slot]);
            float w = float(scores[slot]);
            size_t r_off = size_t(slot) * size_t(N_DIM) + col;
            size_t s_off = size_t(expert) * size_t(N_DIM) + col;
            float vy[4] = {y_rot[r_off + 0u], y_rot[r_off + 1u], y_rot[r_off + 2u], y_rot[r_off + 3u]};
            had128_simd(vy, lane);
            for (uint i = 0; i < 4u; ++i) {
                acc[i] += w * (vy[i] * float(svh[s_off + i]));
            }
        }
        size_t o_off = size_t(row) * size_t(N_DIM) + col;
        for (uint i = 0; i < 4u; ++i) {
            out[o_off + i] = static_cast<OUT_T>(acc[i]);
        }
    } else {
        uint expert = INDEXED ? uint(inds[row]) : 0u;
        size_t r_off = size_t(row) * size_t(N_DIM) + col;
        size_t s_off = size_t(expert) * size_t(N_DIM) + col;
        float vy[4] = {y_rot[r_off + 0u], y_rot[r_off + 1u], y_rot[r_off + 2u], y_rot[r_off + 3u]};
        had128_simd(vy, lane);
        for (uint i = 0; i < 4u; ++i) {
            out[r_off + i] = static_cast<OUT_T>(vy[i] * float(svh[s_off + i]));
        }
    }
"""

_PRE_HAD_SINGLE_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint sg = (ROWS_PER_TG > 1) ? simdgroup_index_in_threadgroup : 0u;
    uint blk = threadgroup_position_in_grid.x;
    uint slot = threadgroup_position_in_grid.y * uint(ROWS_PER_TG) + sg;
    if (slot >= uint(M_ROWS)) {
        return;
    }

    uint orig_slot = SORTED ? uint(order[slot]) : slot;
    uint tok = INDEXED ? (orig_slot / uint(TOP_K)) : orig_slot;
    uint expert = INDEXED ? uint(inds[slot]) : 0u;
    size_t col = size_t(blk) * 128u + size_t(lane) * 4u;
    size_t x_off = size_t(tok) * size_t(K_DIM) + col;
    size_t s_off = size_t(expert) * size_t(K_DIM) + col;
    size_t o_off = size_t(slot) * size_t(K_DIM) + col;

    float v[4] = {
        float(x[x_off + 0u]) * float(suh[s_off + 0u]),
        float(x[x_off + 1u]) * float(suh[s_off + 1u]),
        float(x[x_off + 2u]) * float(suh[s_off + 2u]),
        float(x[x_off + 3u]) * float(suh[s_off + 3u])
    };
    had128_simd(v, lane);
    *reinterpret_cast<device half4*>(xh + o_off) = half4(
        half(v[0]), half(v[1]), half(v[2]), half(v[3]));
"""

_EXPERT_OFFSETS_SOURCE = """
    uint g = thread_position_in_grid.x;
    if (g >= uint(NUM_EXPERTS)) {
        return;
    }
    uint lo = 0u;
    uint hi = uint(M_PAIRS);
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (uint(sorted_inds[mid]) < g) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    offsets[g] = int(lo);
"""

_MOE_PRE_HAD_DUAL_SORTED_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint sg = (ROWS_PER_TG > 1) ? simdgroup_index_in_threadgroup : 0u;
    uint blk = threadgroup_position_in_grid.x;
    uint s_row = threadgroup_position_in_grid.y * uint(ROWS_PER_TG) + sg;
    if (s_row >= uint(M_ROWS)) {
        return;
    }

    uint orig_slot = uint(order[s_row]);
    uint tok = orig_slot / uint(TOP_K);
    uint expert = uint(sorted_inds[s_row]);
    size_t col = size_t(blk) * 128u + size_t(lane) * 4u;
    size_t x_off = size_t(tok) * size_t(H) + col;
    size_t s_off = size_t(expert) * size_t(H) + col;
    size_t o_off = size_t(s_row) * size_t(H) + col;

    float x0 = float(x[x_off + 0u]);
    float x1 = float(x[x_off + 1u]);
    float x2 = float(x[x_off + 2u]);
    float x3 = float(x[x_off + 3u]);

    float vg[4] = {
        x0 * float(gate_suh[s_off + 0u]),
        x1 * float(gate_suh[s_off + 1u]),
        x2 * float(gate_suh[s_off + 2u]),
        x3 * float(gate_suh[s_off + 3u])
    };
    had128_simd(vg, lane);
    *reinterpret_cast<device half4*>(xh_gate + o_off) = half4(
        half(vg[0]), half(vg[1]), half(vg[2]), half(vg[3]));

    float vu[4] = {
        x0 * float(up_suh[s_off + 0u]),
        x1 * float(up_suh[s_off + 1u]),
        x2 * float(up_suh[s_off + 2u]),
        x3 * float(up_suh[s_off + 3u])
    };
    had128_simd(vu, lane);
    *reinterpret_cast<device half4*>(xh_up + o_off) = half4(
        half(vu[0]), half(vu[1]), half(vu[2]), half(vu[3]));
"""

_POST_HAD_COMBINE_SORTED_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint sg = (ROWS_PER_TG > 1) ? simdgroup_index_in_threadgroup : 0u;
    uint blk = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y * uint(ROWS_PER_TG) + sg;
    if (row >= uint(M_ROWS)) {
        return;
    }

    size_t col = size_t(blk) * 128u + size_t(lane) * 4u;
    if (COMBINE) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0; k < uint(TOP_K); ++k) {
            uint orig_slot = row * uint(TOP_K) + k;
            uint s_row = uint(inv_order[orig_slot]);
            uint expert = uint(inds[orig_slot]);
            float w = float(scores[orig_slot]);
            size_t r_off = size_t(s_row) * size_t(N_DIM) + col;
            size_t s_off = size_t(expert) * size_t(N_DIM) + col;
            float4 y4 = *reinterpret_cast<const device float4*>(y_rot + r_off);
            float vy[4] = {y4[0], y4[1], y4[2], y4[3]};
            had128_simd(vy, lane);
            for (uint i = 0; i < 4u; ++i) {
                acc[i] += w * (vy[i] * float(svh[s_off + i]));
            }
        }
        size_t o_off = size_t(row) * size_t(N_DIM) + col;
        for (uint i = 0; i < 4u; ++i) {
            out[o_off + i] = static_cast<OUT_T>(acc[i]);
        }
    } else {
        uint orig_slot = row;
        uint s_row = SORTED ? uint(inv_order[orig_slot]) : orig_slot;
        uint expert = INDEXED ? uint(inds[orig_slot]) : 0u;
        size_t r_off = size_t(s_row) * size_t(N_DIM) + col;
        size_t o_off = size_t(orig_slot) * size_t(N_DIM) + col;
        size_t s_off = size_t(expert) * size_t(N_DIM) + col;
        float4 y4 = *reinterpret_cast<const device float4*>(y_rot + r_off);
        float vy[4] = {y4[0], y4[1], y4[2], y4[3]};
        had128_simd(vy, lane);
        for (uint i = 0; i < 4u; ++i) {
            out[o_off + i] = static_cast<OUT_T>(vy[i] * float(svh[s_off + i]));
        }
    }
"""

_TILE_SCHEDULE_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    constexpr uint CHUNK = (uint(NUM_EXPERTS) + 255u) / 256u;
    uint g0 = min(uint(NUM_EXPERTS), tid * CHUNK);
    uint g1 = min(uint(NUM_EXPERTS), g0 + CHUNK);

    uint my_tiles = 0u;
    for (uint g = g0; g < g1; ++g) {
        int start = offsets[g];
        int end = (g + 1u < uint(NUM_EXPERTS)) ? offsets[g + 1u] : int(M_PAIRS);
        if (end > start) {
            my_tiles += uint((end - start + int(BM) - 1) / int(BM));
        }
    }

    threadgroup uint s_off[256];
    s_off[tid] = my_tiles;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 1u; step < 256u; step <<= 1u) {
        uint add = (tid >= step) ? s_off[tid - step] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_off[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint total_tiles = s_off[255];
    uint out_idx = (tid == 0u) ? 0u : s_off[tid - 1u];

    for (uint g = g0; g < g1; ++g) {
        int start = offsets[g];
        int end = (g + 1u < uint(NUM_EXPERTS)) ? offsets[g + 1u] : int(M_PAIRS);
        for (int r = start; r < end; r += int(BM)) {
            int cnt = min(int(BM), end - r);
            if (out_idx < uint(MAX_TILES)) {
                uint base = out_idx * 4u;
                sched[base + 0u] = r;
                sched[base + 1u] = int(g);
                sched[base + 2u] = cnt;
                sched[base + 3u] = 0;
            }
            ++out_idx;
        }
    }
    for (uint i = total_tiles + tid; i < uint(MAX_TILES); i += 256u) {
        uint base = i * 4u;
        sched[base + 0u] = 0;
        sched[base + 1u] = 0;
        sched[base + 2u] = 0;
        sched[base + 3u] = 0;
    }
"""

_FUSED_SORT_SCHEDULE_256_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint key = (tid < uint(M_PAIRS)) ? uint(inds[tid]) : 0xFFFFFFFFu;

    threadgroup uint s_keys[256];
    threadgroup uint s_sorted[256];
    threadgroup ushort s_off[256];

    s_keys[tid] = key;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(M_PAIRS)) {
        uint rank = 0u;
        for (uint j = 0u; j < uint(M_PAIRS); ++j) {
            uint kj = s_keys[j];
            rank += uint((kj < key) || (kj == key && j < tid));
        }
        order[rank] = tid;
        inv_order[tid] = rank;
        s_sorted[rank] = key;
        sorted_inds[rank] = key;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint run_len = 0u;
    uint n_tiles = 0u;
    uint my_e = 0u;
    if (tid < uint(M_PAIRS)) {
        my_e = s_sorted[tid];
        if (tid == 0u || my_e != s_sorted[tid - 1u]) {
            uint end = tid + 1u;
            while (end < uint(M_PAIRS) && s_sorted[end] == my_e) {
                ++end;
            }
            run_len = end - tid;
            n_tiles = (run_len + uint(BM) - 1u) / uint(BM);
        }
    }
    s_off[tid] = ushort(n_tiles);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 1u; step < 256u; step <<= 1u) {
        ushort add = (tid >= step) ? s_off[tid - step] : ushort(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_off[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint total_tiles = uint(s_off[uint(M_PAIRS) - 1u]);
    uint my_off = (tid == 0u) ? 0u : uint(s_off[tid - 1u]);

    if (n_tiles > 0u) {
        for (uint t = 0u; t < n_tiles; ++t) {
            uint r_off = t * uint(BM);
            uint cnt = min(uint(BM), run_len - r_off);
            uint idx = my_off + t;
            if (idx < uint(MAX_TILES)) {
                uint base = idx * 4u;
                sched[base + 0u] = int(tid + r_off);
                sched[base + 1u] = int(my_e);
                sched[base + 2u] = int(cnt);
                sched[base + 3u] = 0;
            }
        }
    }
    if (tid >= total_tiles && tid < uint(MAX_TILES)) {
        uint base = tid * 4u;
        sched[base + 0u] = 0;
        sched[base + 1u] = 0;
        sched[base + 2u] = 0;
        sched[base + 3u] = 0;
    }
"""

_MOE_GROUPED_GATE_UP_GEMV_SOURCE = """
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint sb = threadgroup_position_in_grid.y * 4u;
    int y_row = sched[sb];
    int expert = sched[sb + 1u];
    int nrows = sched[sb + 2u];
    if (nrows <= 0) {
        return;
    }

    threadgroup float part_g[SPT][4][16];
    threadgroup float part_u[SPT][4][16];

    uint nt = threadgroup_position_in_grid.x;
    uint r_col = lane & 3u;
    uint n0 = lane >> 2;
    uint ks0 = 2u * r_col, ks1 = ks0 + 1u, ks2 = ks0 + 8u, ks3 = ks0 + 9u;

    constexpr uint WPT = uint(16 * BITS);
    constexpr uint K_DIM = uint(K_TILES) * 16u;
    size_t tile_base = (size_t(expert) * size_t(N_TILES) + size_t(nt)) * size_t(K_TILES) * size_t(WPT);

    float g0_0 = 0.0f, g0_1 = 0.0f, g0_2 = 0.0f, g0_3 = 0.0f;
    float g1_0 = 0.0f, g1_1 = 0.0f, g1_2 = 0.0f, g1_3 = 0.0f;
    float u0_0 = 0.0f, u0_1 = 0.0f, u0_2 = 0.0f, u0_3 = 0.0f;
    float u1_0 = 0.0f, u1_1 = 0.0f, u1_2 = 0.0f, u1_3 = 0.0f;

    for (uint kt = sg; kt < uint(K_TILES); kt += uint(SPT)) {
        size_t kbase = size_t(kt) * 16u;
        size_t toff = tile_base + size_t(kt) * size_t(WPT);
        uint16_t gst[8], ust[8];
        unpack_states8<BITS>(gate_trellis + toff, lane, gst);
        unpack_states8<BITS>(up_trellis + toff, lane, ust);

        float gw0 = decode_dtab_elem(dtab[uint(gst[0])]), gw1 = decode_dtab_elem(dtab[uint(gst[1])]);
        float gw2 = decode_dtab_elem(dtab[uint(gst[2])]), gw3 = decode_dtab_elem(dtab[uint(gst[3])]);
        float gw4 = decode_dtab_elem(dtab[uint(gst[4])]), gw5 = decode_dtab_elem(dtab[uint(gst[5])]);
        float gw6 = decode_dtab_elem(dtab[uint(gst[6])]), gw7 = decode_dtab_elem(dtab[uint(gst[7])]);

        float uw0 = decode_dtab_elem(dtab[uint(ust[0])]), uw1 = decode_dtab_elem(dtab[uint(ust[1])]);
        float uw2 = decode_dtab_elem(dtab[uint(ust[2])]), uw3 = decode_dtab_elem(dtab[uint(ust[3])]);
        float uw4 = decode_dtab_elem(dtab[uint(ust[4])]), uw5 = decode_dtab_elem(dtab[uint(ust[5])]);
        float uw6 = decode_dtab_elem(dtab[uint(ust[6])]), uw7 = decode_dtab_elem(dtab[uint(ust[7])]);

        const device half* xgr0 = xh_gate + size_t(y_row) * size_t(K_DIM) + kbase;
        const device half* xur0 = xh_up + size_t(y_row) * size_t(K_DIM) + kbase;
        float xg0 = float(xgr0[ks0]), xg1 = float(xgr0[ks1]), xg2 = float(xgr0[ks2]), xg3 = float(xgr0[ks3]);
        float xu0 = float(xur0[ks0]), xu1 = float(xur0[ks1]), xu2 = float(xur0[ks2]), xu3 = float(xur0[ks3]);
        g0_0 += gw0 * xg0 + gw1 * xg1 + gw2 * xg2 + gw3 * xg3;
        g1_0 += gw4 * xg0 + gw5 * xg1 + gw6 * xg2 + gw7 * xg3;
        u0_0 += uw0 * xu0 + uw1 * xu1 + uw2 * xu2 + uw3 * xu3;
        u1_0 += uw4 * xu0 + uw5 * xu1 + uw6 * xu2 + uw7 * xu3;

        if (nrows > 1) {
            const device half* xgr1 = xgr0 + K_DIM;
            const device half* xur1 = xur0 + K_DIM;
            xg0 = float(xgr1[ks0]); xg1 = float(xgr1[ks1]); xg2 = float(xgr1[ks2]); xg3 = float(xgr1[ks3]);
            xu0 = float(xur1[ks0]); xu1 = float(xur1[ks1]); xu2 = float(xur1[ks2]); xu3 = float(xur1[ks3]);
            g0_1 += gw0 * xg0 + gw1 * xg1 + gw2 * xg2 + gw3 * xg3;
            g1_1 += gw4 * xg0 + gw5 * xg1 + gw6 * xg2 + gw7 * xg3;
            u0_1 += uw0 * xu0 + uw1 * xu1 + uw2 * xu2 + uw3 * xu3;
            u1_1 += uw4 * xu0 + uw5 * xu1 + uw6 * xu2 + uw7 * xu3;
        }
        if (nrows > 2) {
            const device half* xgr2 = xgr0 + 2u * K_DIM;
            const device half* xur2 = xur0 + 2u * K_DIM;
            xg0 = float(xgr2[ks0]); xg1 = float(xgr2[ks1]); xg2 = float(xgr2[ks2]); xg3 = float(xgr2[ks3]);
            xu0 = float(xur2[ks0]); xu1 = float(xur2[ks1]); xu2 = float(xur2[ks2]); xu3 = float(xur2[ks3]);
            g0_2 += gw0 * xg0 + gw1 * xg1 + gw2 * xg2 + gw3 * xg3;
            g1_2 += gw4 * xg0 + gw5 * xg1 + gw6 * xg2 + gw7 * xg3;
            u0_2 += uw0 * xu0 + uw1 * xu1 + uw2 * xu2 + uw3 * xu3;
            u1_2 += uw4 * xu0 + uw5 * xu1 + uw6 * xu2 + uw7 * xu3;
        }
        if (nrows > 3) {
            const device half* xgr3 = xgr0 + 3u * K_DIM;
            const device half* xur3 = xur0 + 3u * K_DIM;
            xg0 = float(xgr3[ks0]); xg1 = float(xgr3[ks1]); xg2 = float(xgr3[ks2]); xg3 = float(xgr3[ks3]);
            xu0 = float(xur3[ks0]); xu1 = float(xur3[ks1]); xu2 = float(xur3[ks2]); xu3 = float(xur3[ks3]);
            g0_3 += gw0 * xg0 + gw1 * xg1 + gw2 * xg2 + gw3 * xg3;
            g1_3 += gw4 * xg0 + gw5 * xg1 + gw6 * xg2 + gw7 * xg3;
            u0_3 += uw0 * xu0 + uw1 * xu1 + uw2 * xu2 + uw3 * xu3;
            u1_3 += uw4 * xu0 + uw5 * xu1 + uw6 * xu2 + uw7 * xu3;
        }
    }

    float g0a[4] = {g0_0, g0_1, g0_2, g0_3};
    float g1a[4] = {g1_0, g1_1, g1_2, g1_3};
    float u0a[4] = {u0_0, u0_1, u0_2, u0_3};
    float u1a[4] = {u1_0, u1_1, u1_2, u1_3};
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        if (r < nrows) {
            g0a[r] += simd_shuffle_xor(g0a[r], 1); g0a[r] += simd_shuffle_xor(g0a[r], 2);
            g1a[r] += simd_shuffle_xor(g1a[r], 1); g1a[r] += simd_shuffle_xor(g1a[r], 2);
            u0a[r] += simd_shuffle_xor(u0a[r], 1); u0a[r] += simd_shuffle_xor(u0a[r], 2);
            u1a[r] += simd_shuffle_xor(u1a[r], 1); u1a[r] += simd_shuffle_xor(u1a[r], 2);
            if (r_col == 0u) {
                part_g[sg][r][n0] = g0a[r];
                part_g[sg][r][n0 + 8u] = g1a[r];
                part_u[sg][r][n0] = u0a[r];
                part_u[sg][r][n0 + 8u] = u1a[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 16u) {
        constexpr float kOutScale = E4M3_U8 ? 256.0f : 1.0f;
        for (uint r = sg; r < uint(nrows); r += uint(SPT)) {
            float sg_sum = 0.0f, su_sum = 0.0f;
            for (int s = 0; s < SPT; ++s) {
                sg_sum += part_g[s][r][lane];
                su_sum += part_u[s][r][lane];
            }
            size_t out_idx = size_t(y_row + int(r)) * size_t(N_TILES * 16) + size_t(nt) * 16u + size_t(lane);
            gate_rot[out_idx] = sg_sum * kOutScale;
            up_rot[out_idx] = su_sum * kOutScale;
        }
    }
"""

_MOE_GROUPED_SINGLE_GEMV_SOURCE = """
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint sb = threadgroup_position_in_grid.y * 4u;
    int y_row = sched[sb];
    int expert = sched[sb + 1u];
    int nrows = sched[sb + 2u];
    if (nrows <= 0) {
        return;
    }

    threadgroup float part_y[SPT][4][16];

    uint nt = threadgroup_position_in_grid.x;
    uint r_col = lane & 3u;
    uint n0 = lane >> 2;
    uint ks0 = 2u * r_col, ks1 = ks0 + 1u, ks2 = ks0 + 8u, ks3 = ks0 + 9u;

    constexpr uint WPT = uint(16 * BITS);
    constexpr uint K_DIM = uint(K_TILES) * 16u;
    size_t tile_base = (size_t(expert) * size_t(N_TILES) + size_t(nt)) * size_t(K_TILES) * size_t(WPT);

    float y0_0 = 0.0f, y0_1 = 0.0f, y0_2 = 0.0f, y0_3 = 0.0f;
    float y1_0 = 0.0f, y1_1 = 0.0f, y1_2 = 0.0f, y1_3 = 0.0f;

    for (uint kt = sg; kt < uint(K_TILES); kt += uint(SPT)) {
        size_t kbase = size_t(kt) * 16u;
        uint16_t st[8];
        unpack_states8<BITS>(trellis + tile_base + size_t(kt) * size_t(WPT), lane, st);

        float w0 = decode_dtab_elem(dtab[uint(st[0])]), w1 = decode_dtab_elem(dtab[uint(st[1])]);
        float w2 = decode_dtab_elem(dtab[uint(st[2])]), w3 = decode_dtab_elem(dtab[uint(st[3])]);
        float w4 = decode_dtab_elem(dtab[uint(st[4])]), w5 = decode_dtab_elem(dtab[uint(st[5])]);
        float w6 = decode_dtab_elem(dtab[uint(st[6])]), w7 = decode_dtab_elem(dtab[uint(st[7])]);

        const device half* xr0 = xh + size_t(y_row) * size_t(K_DIM) + kbase;
        float x0 = float(xr0[ks0]), x1 = float(xr0[ks1]), x2 = float(xr0[ks2]), x3 = float(xr0[ks3]);
        y0_0 += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        y1_0 += w4 * x0 + w5 * x1 + w6 * x2 + w7 * x3;

        if (nrows > 1) {
            const device half* xr1 = xr0 + K_DIM;
            x0 = float(xr1[ks0]); x1 = float(xr1[ks1]); x2 = float(xr1[ks2]); x3 = float(xr1[ks3]);
            y0_1 += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
            y1_1 += w4 * x0 + w5 * x1 + w6 * x2 + w7 * x3;
        }
        if (nrows > 2) {
            const device half* xr2 = xr0 + 2u * K_DIM;
            x0 = float(xr2[ks0]); x1 = float(xr2[ks1]); x2 = float(xr2[ks2]); x3 = float(xr2[ks3]);
            y0_2 += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
            y1_2 += w4 * x0 + w5 * x1 + w6 * x2 + w7 * x3;
        }
        if (nrows > 3) {
            const device half* xr3 = xr0 + 3u * K_DIM;
            x0 = float(xr3[ks0]); x1 = float(xr3[ks1]); x2 = float(xr3[ks2]); x3 = float(xr3[ks3]);
            y0_3 += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
            y1_3 += w4 * x0 + w5 * x1 + w6 * x2 + w7 * x3;
        }
    }

    float y0a[4] = {y0_0, y0_1, y0_2, y0_3};
    float y1a[4] = {y1_0, y1_1, y1_2, y1_3};
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        if (r < nrows) {
            y0a[r] += simd_shuffle_xor(y0a[r], 1); y0a[r] += simd_shuffle_xor(y0a[r], 2);
            y1a[r] += simd_shuffle_xor(y1a[r], 1); y1a[r] += simd_shuffle_xor(y1a[r], 2);
            if (r_col == 0u) {
                part_y[sg][r][n0] = y0a[r];
                part_y[sg][r][n0 + 8u] = y1a[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 16u) {
        constexpr float kOutScale = E4M3_U8 ? 256.0f : 1.0f;
        for (uint r = sg; r < uint(nrows); r += uint(SPT)) {
            float acc = 0.0f;
            for (int s = 0; s < SPT; ++s) {
                acc += part_y[s][r][lane];
            }
            y_rot[size_t(y_row + int(r)) * size_t(N_TILES * 16) + size_t(nt) * 16u + size_t(lane)] = acc * kOutScale;
        }
    }
"""

_NAX_METAL_HEADER = _METAL_HEADER + """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

template <int BITS, bool E4M3_U8, typename DTabPtr>
inline void unpack_nax_pair_cb(
    const device int16_t* tile0_ptr,
    const device int16_t* tile1_ptr,
    uint lane,
    uint hy,
    DTabPtr dtab,
    thread half (&b0)[8],
    thread half (&b1)[8]
) {
    const device uint32_t* t0 = reinterpret_cast<const device uint32_t*>(tile0_ptr);
    const device uint32_t* t1 = reinterpret_cast<const device uint32_t*>(tile1_ptr);
    if (BITS == 2) {
        const uint s = (2u * hy + (lane & 1u) + 15u) & 15u;
        const uint s1 = (s + 1u) & 15u;
        const uint sl = (lane & 8u) >> 1;
        const uint a0 = t0[s], a1 = t0[s1];
        const uint c0 = t1[s], c1 = t1[s1];
        const ulong p = ((ulong(a0) << 32) | ulong(a1)) << sl;
        const ulong q = ((ulong(c0) << 32) | ulong(c1)) << sl;
        constexpr uint shifts[8] = {30u, 28u, 14u, 12u, 22u, 20u, 6u, 4u};
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            uint idx0 = uint(ushort(p >> shifts[i]));
            uint idx1 = uint(ushort(q >> shifts[i]));
            b0[i] = E4M3_U8 ? decode_e4m3_u8_scaled(uchar(dtab[idx0])) : half(dtab[idx0]);
            b1[i] = E4M3_U8 ? decode_e4m3_u8_scaled(uchar(dtab[idx1])) : half(dtab[idx1]);
        }
    } else if (BITS == 3) {
        const uint s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
        const uint s1 = (s == 23u) ? 0u : (s + 1u);
        const uint s2 = (s1 == 23u) ? 0u : (s1 + 1u);
        const uint sl = ((lane & 1u) ? 0u : 16u) + ((lane & 8u) ? 6u : 0u);
        const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
        const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
        const ulong p6 = (((ulong(a0) << 32) | ulong(a1)) << sl) | ((ulong(a2) << sl) >> 32);
        const ulong q6 = (((ulong(c0) << 32) | ulong(c1)) << sl) | ((ulong(c2) << sl) >> 32);
        constexpr uint shifts[8] = {45u, 42u, 21u, 18u, 33u, 30u, 9u, 6u};
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            uint idx0 = uint(ushort(p6 >> shifts[i]));
            uint idx1 = uint(ushort(q6 >> shifts[i]));
            b0[i] = E4M3_U8 ? decode_e4m3_u8_scaled(uchar(dtab[idx0])) : half(dtab[idx0]);
            b1[i] = E4M3_U8 ? decode_e4m3_u8_scaled(uchar(dtab[idx1])) : half(dtab[idx1]);
        }
    } else {
        const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
        const uint s1 = (s + 1u) & 31u;
        const uint s2 = (s + 2u) & 31u;
        const uint sl = lane & 8u;
        const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
        const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
        const ulong p_0 = ((ulong(a0) << 32) | ulong(a1)) << sl;
        const ulong p_1 = ((ulong(a1) << 32) | ulong(a2)) << sl;
        const ulong q_0 = ((ulong(c0) << 32) | ulong(c1)) << sl;
        const ulong q_1 = ((ulong(c1) << 32) | ulong(c2)) << sl;
        uint idx0s[8] = {
            uint(ushort(p_0 >> 28u)), uint(ushort(p_0 >> 24u)),
            uint(ushort(p_1 >> 28u)), uint(ushort(p_1 >> 24u)),
            uint(ushort(p_0 >> 12u)), uint(ushort(p_0 >> 8u)),
            uint(ushort(p_1 >> 12u)), uint(ushort(p_1 >> 8u))
        };
        uint idx1s[8] = {
            uint(ushort(q_0 >> 28u)), uint(ushort(q_0 >> 24u)),
            uint(ushort(q_1 >> 28u)), uint(ushort(q_1 >> 24u)),
            uint(ushort(q_0 >> 12u)), uint(ushort(q_0 >> 8u)),
            uint(ushort(q_1 >> 12u)), uint(ushort(q_1 >> 8u))
        };
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            b0[i] = E4M3_U8 ? decode_e4m3_u8_scaled(uchar(dtab[idx0s[i]])) : half(dtab[idx0s[i]]);
            b1[i] = E4M3_U8 ? decode_e4m3_u8_scaled(uchar(dtab[idx1s[i]])) : half(dtab[idx1s[i]]);
        }
    }
}

template <int CODEBOOK, int BITS, typename DTabPtr>
inline void unpack_nax_tile_to_ws(
    const device int16_t* tile_ptr,
    uint lane,
    uint hy,
    uint hx,
    const threadgroup uchar* vtab_tg_u8,
    DTabPtr dtab,
    threadgroup half* ws_tile,
    uint bk_pad
) {
    const device uint32_t* t0 = reinterpret_cast<const device uint32_t*>(tile_ptr);
    uint16_t cws[8];
    if (BITS == 2) {
        const uint s = (2u * hy + (lane & 1u) + 15u) & 15u;
        const uint s1 = (s + 1u) & 15u;
        const uint sl = (lane & 8u) >> 1;
        const ulong p = ((ulong(t0[s]) << 32) | ulong(t0[s1])) << sl;
        cws[0] = ushort(p >> 30u); cws[1] = ushort(p >> 28u);
        cws[2] = ushort(p >> 14u); cws[3] = ushort(p >> 12u);
        cws[4] = ushort(p >> 22u); cws[5] = ushort(p >> 20u);
        cws[6] = ushort(p >> 6u);  cws[7] = ushort(p >> 4u);
    } else if (BITS == 3) {
        const uint s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
        const uint s1 = (s == 23u) ? 0u : (s + 1u);
        const uint s2 = (s1 == 23u) ? 0u : (s1 + 1u);
        const uint sl = ((lane & 1u) ? 0u : 16u) + ((lane & 8u) ? 6u : 0u);
        const ulong p6 = (((ulong(t0[s]) << 32) | ulong(t0[s1])) << sl) | ((ulong(t0[s2]) << sl) >> 32);
        cws[0] = ushort(p6 >> 45u); cws[1] = ushort(p6 >> 42u);
        cws[2] = ushort(p6 >> 21u); cws[3] = ushort(p6 >> 18u);
        cws[4] = ushort(p6 >> 33u); cws[5] = ushort(p6 >> 30u);
        cws[6] = ushort(p6 >> 9u);  cws[7] = ushort(p6 >> 6u);
    } else {
        const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
        const uint s1 = (s + 1u) & 31u;
        const uint s2 = (s + 2u) & 31u;
        const uint sl = lane & 8u;
        const ulong p_0 = ((ulong(t0[s]) << 32) | ulong(t0[s1])) << sl;
        const ulong p_1 = ((ulong(t0[s1]) << 32) | ulong(t0[s2])) << sl;
        cws[0] = ushort(p_0 >> 28u); cws[1] = ushort(p_0 >> 24u);
        cws[2] = ushort(p_1 >> 28u); cws[3] = ushort(p_1 >> 24u);
        cws[4] = ushort(p_0 >> 12u); cws[5] = ushort(p_0 >> 8u);
        cws[6] = ushort(p_1 >> 12u); cws[7] = ushort(p_1 >> 8u);
    }
    half vals[8];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        vals[i] = decode_trellis_half<CODEBOOK, BITS>(cws[i], vtab_tg_u8, dtab);
    }
    *reinterpret_cast<threadgroup half4*>(ws_tile + hy * bk_pad + hx) =
        half4(vals[0], vals[1], vals[2], vals[3]);
    *reinterpret_cast<threadgroup half4*>(ws_tile + (hy + 8u) * bk_pad + hx) =
        half4(vals[4], vals[5], vals[6], vals[7]);
}

inline void exl3_nax_mma_16x32x16(
    thread vec<float, 8>& c0,
    thread vec<float, 8>& c1,
    const thread vec<half, 8>& a,
    const thread vec<half, 8>& b0,
    const thread vec<half, 8>& b1
) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>,
        metal::remove_addrspace_t<decltype(cb)>,
        float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        ca[i] = a[i];
        cb[i] = b0[i];
        cb[8 + i] = b1[i];
        cc[i] = c0[i];
        cc[8 + i] = c1[i];
    }
    op.run(ca, cb, cc);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        c0[i] = cc[i];
        c1[i] = cc[8 + i];
    }
}
"""

_NAX_GROUPED_GATE_UP_VERIFY_SOURCE = """
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint sb = threadgroup_position_in_grid.y * 4u;
    int y_row = sched[sb];
    int expert = sched[sb + 1u];
    int nrows = sched[sb + 2u];
    if (nrows <= 0) {
        return;
    }

    uint nt0 = threadgroup_position_in_grid.x * 2u;
    if (nt0 >= uint(N_TILES)) {
        return;
    }
    bool has_nt1 = (nt0 + 1u) < uint(N_TILES);

    short qid = short(lane >> 2);
    uint hy = uint((qid & 4) | (short(lane >> 1) & 3));
    uint hx = uint(((qid & 2) | short(lane & 1u)) * 4);

    constexpr uint WPT = uint(16 * BITS);
    constexpr uint K_DIM = uint(K_TILES) * 16u;
    constexpr uint STEPS = (uint(K_TILES) + uint(SPT) - 1u) / uint(SPT);
    uint kt_start = sg * STEPS;
    uint kt_end = min(uint(K_TILES), kt_start + STEPS);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    auto ca_g = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ca_u = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc_g = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca_g)>,
        metal::remove_addrspace_t<decltype(cb)>,
        float>();
    auto cc_u = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca_u)>,
        metal::remove_addrspace_t<decltype(cb)>,
        float>();

    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) {
        cc_g[i] = 0.0f;
        cc_u[i] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        ca_g[i] = half(0.0f);
        ca_u[i] = half(0.0f);
    }

    bool live0 = int(hy) < nrows;
    const device half* xg0 = xh_gate + size_t(y_row + (live0 ? int(hy) : 0)) * K_DIM + hx;
    const device half* xu0 = xh_up   + size_t(y_row + (live0 ? int(hy) : 0)) * K_DIM + hx;

    size_t row_stride = size_t(K_TILES) * size_t(WPT);
    size_t base0 = (size_t(expert) * size_t(N_TILES) + size_t(nt0)) * row_stride;
    size_t base1 = has_nt1 ? (base0 + row_stride) : base0;

    for (uint kt = kt_start; kt < kt_end; ++kt) {
        size_t x_off = size_t(kt) * 16u;
        half4 lxg0 = live0 ? *reinterpret_cast<const device half4*>(xg0 + x_off) : half4(half(0.0f));
        half4 lxu0 = live0 ? *reinterpret_cast<const device half4*>(xu0 + x_off) : half4(half(0.0f));
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            ca_g[j] = lxg0[j];
            ca_u[j] = lxu0[j];
        }

        size_t k_off = size_t(kt) * size_t(WPT);
        half b0[8], b1[8];
        unpack_nax_pair_cb<BITS, E4M3_U8>(
            gate_trellis + base0 + k_off, gate_trellis + base1 + k_off, lane, hy, dtab, b0, b1);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            cb[i] = b0[i];
            cb[8 + i] = b1[i];
        }
        op.run(ca_g, cb, cc_g);

        unpack_nax_pair_cb<BITS, E4M3_U8>(
            up_trellis + base0 + k_off, up_trellis + base1 + k_off, lane, hy, dtab, b0, b1);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            cb[i] = b0[i];
            cb[8 + i] = b1[i];
        }
        op.run(ca_u, cb, cc_u);
    }

    threadgroup float part[SPT * MAX_M * 32];
    constexpr float kOutScale = E4M3_U8 ? 256.0f : 1.0f;
    constexpr uint N_DIM = uint(N_TILES) * 16u;
    uint col_base = nt0 * 16u;

    if (live0) {
        uint pbase = (sg * uint(MAX_M) + hy) * 32u + hx;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            part[pbase + uint(j)] = cc_g[j];
            part[pbase + 16u + uint(j)] = cc_g[8 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < uint(nrows); r += uint(SPT)) {
        if (col_base + lane < N_DIM) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint sp = 0u; sp < uint(SPT); ++sp) {
                acc += part[(sp * uint(MAX_M) + r) * 32u + lane];
            }
            gate_rot[size_t(y_row + int(r)) * size_t(N_DIM) + col_base + lane] = acc * kOutScale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (live0) {
        uint pbase = (sg * uint(MAX_M) + hy) * 32u + hx;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            part[pbase + uint(j)] = cc_u[j];
            part[pbase + 16u + uint(j)] = cc_u[8 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < uint(nrows); r += uint(SPT)) {
        if (col_base + lane < N_DIM) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint sp = 0u; sp < uint(SPT); ++sp) {
                acc += part[(sp * uint(MAX_M) + r) * 32u + lane];
            }
            up_rot[size_t(y_row + int(r)) * size_t(N_DIM) + col_base + lane] = acc * kOutScale;
        }
    }
"""

_NAX_GROUPED_SINGLE_VERIFY_SOURCE = """
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint sb = threadgroup_position_in_grid.y * 4u;
    int y_row = sched[sb];
    int expert = sched[sb + 1u];
    int nrows = sched[sb + 2u];
    if (nrows <= 0) {
        return;
    }

    uint nt0 = threadgroup_position_in_grid.x * 2u;
    if (nt0 >= uint(N_TILES)) {
        return;
    }
    bool has_nt1 = (nt0 + 1u) < uint(N_TILES);

    short qid = short(lane >> 2);
    uint hy = uint((qid & 4) | (short(lane >> 1) & 3));
    uint hx = uint(((qid & 2) | short(lane & 1u)) * 4);

    constexpr uint WPT = uint(16 * BITS);
    constexpr uint K_DIM = uint(K_TILES) * 16u;
    constexpr uint STEPS = (uint(K_TILES) + uint(SPT) - 1u) / uint(SPT);
    uint kt_start = sg * STEPS;
    uint kt_end = min(uint(K_TILES), kt_start + STEPS);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>,
        metal::remove_addrspace_t<decltype(cb)>,
        float>();

    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) {
        cc[i] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        ca[i] = half(0.0f);
    }

    bool live0 = int(hy) < nrows;
    const device half* x0 = xh + size_t(y_row + (live0 ? int(hy) : 0)) * K_DIM + hx;
    size_t row_stride = size_t(K_TILES) * size_t(WPT);
    size_t base0 = (size_t(expert) * size_t(N_TILES) + size_t(nt0)) * row_stride;
    size_t base1 = has_nt1 ? (base0 + row_stride) : base0;

    for (uint kt = kt_start; kt < kt_end; ++kt) {
        half4 lx0 = live0 ? *reinterpret_cast<const device half4*>(x0 + size_t(kt) * 16u) : half4(half(0.0f));
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            ca[j] = lx0[j];
        }

        size_t k_off = size_t(kt) * size_t(WPT);
        half b0[8], b1[8];
        unpack_nax_pair_cb<BITS, E4M3_U8>(
            trellis + base0 + k_off, trellis + base1 + k_off, lane, hy, dtab, b0, b1);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            cb[i] = b0[i];
            cb[8 + i] = b1[i];
        }
        op.run(ca, cb, cc);
    }

    threadgroup float part[SPT * MAX_M * 32];
    if (live0) {
        uint pbase = (sg * uint(MAX_M) + hy) * 32u + hx;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            part[pbase + uint(j)] = cc[j];
            part[pbase + 16u + uint(j)] = cc[8 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr float kOutScale = E4M3_U8 ? 256.0f : 1.0f;
    constexpr uint N_DIM = uint(N_TILES) * 16u;
    uint col_base = nt0 * 16u;
    for (uint r = sg; r < uint(nrows); r += uint(SPT)) {
        if (col_base + lane < N_DIM) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint sp = 0u; sp < uint(SPT); ++sp) {
                acc += part[(sp * uint(MAX_M) + r) * 32u + lane];
            }
            y_rot[size_t(y_row + int(r)) * size_t(N_DIM) + col_base + lane] = acc * kOutScale;
        }
    }
"""

_NAX_GROUPED_SINGLE_MM_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    uint sb = threadgroup_position_in_grid.y * 4u;
    int y_row = sched[sb];
    int group = sched[sb + 1u];
    short tgp_bm = short(sched[sb + 2u]);
    if (tgp_bm <= 0) {
        return;
    }

    constexpr uint BK_PAD = 72u;
    constexpr uint BN_TILES = uint(BN / 16);
    constexpr bool DOUBLE_BUF = (BN == 32);
    constexpr uint TILE_SZ = 32u * BK_PAD;
    constexpr uint WPT = uint(16 * BITS);
    constexpr uint K_DIM = uint(K_TILES) * 16u;
    constexpr uint N_DIM = uint(N_TILES) * 16u;

    // 4,096 B (vtab_tg_u8) + 9,216 B (Ws[4608]) = 13,312 B (< 16 KiB -> 2 TGs/core on M5 Ultra!)
    threadgroup uchar vtab_tg_u8[4096];
    threadgroup half Ws[4608];

    if (CODEBOOK == 0) {
        const device uint4* vsrc = reinterpret_cast<const device uint4*>(vtab);
        threadgroup uint4* vdst = reinterpret_cast<threadgroup uint4*>(vtab_tg_u8);
        vdst[tid + 0u] = vsrc[tid + 0u];
        vdst[tid + 128u] = vsrc[tid + 128u];
        if (!(DOUBLE_BUF && BITS == 2)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint nt_base = threadgroup_position_in_grid.x * BN_TILES;
    uint sg_m = (sg / uint(WN)) * 16u;
    uint sg_n = (sg % uint(WN)) * 32u;

    short qid = short(lane >> 2);
    short fm = ((qid & 4) | (short(lane >> 1) & 3));
    short fn = ((qid & 2) | short(lane & 1u)) * 4;
    uint hy = uint(fm);
    uint hx = uint(fn);

    int r0 = min(int(sg_m) + int(fm), int(tgp_bm) - 1);
    int r1 = min(r0 + 8, int(tgp_bm) - 1);
    const device half* x_ptr0 = xh + size_t(y_row + max(r0, 0)) * size_t(K_DIM) + uint(fn);
    const device half* x_ptr1 = xh + size_t(y_row + max(r1, 0)) * size_t(K_DIM) + uint(fn);

    vec<float, 8> c0 = vec<float, 8>(0.0f);
    vec<float, 8> c1 = vec<float, 8>(0.0f);

    if (DOUBLE_BUF && CODEBOOK == 0 && BITS == 2) {
        const uint s = (2u * hy + (lane & 1u) + 15u) & 15u;
        const uint s1 = (s + 1u) & 15u;
        const uint sl = (lane & 8u) >> 1;
        size_t row_stride = size_t(K_TILES) * size_t(WPT);
        size_t base0 = (size_t(group) * size_t(N_TILES) + size_t(nt_base)) * row_stride;
        bool has_nt1 = (nt_base + 1u) < uint(N_TILES);
        size_t base1 = has_nt1 ? (base0 + row_stride) : base0;

        uint a0 = 0u, a1 = 0u, b0w = 0u, b1w = 0u;
        if (nt_base < uint(N_TILES) && sg < uint(K_TILES)) {
            size_t koff = size_t(sg) * size_t(WPT);
            const device uint32_t* t0 = reinterpret_cast<const device uint32_t*>(trellis + base0 + koff);
            a0 = t0[s];
            a1 = t0[s1];
            if (has_nt1) {
                const device uint32_t* t1 = reinterpret_cast<const device uint32_t*>(trellis + base1 + koff);
                b0w = t1[s];
                b1w = t1[s1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto store_pair = [&](threadgroup half* ws_dst, uint kt_base, uint r0a, uint r0b, uint r1a, uint r1b) {
            bool vk = (nt_base < uint(N_TILES)) && ((kt_base + sg) < uint(K_TILES));
            threadgroup half* d0 = ws_dst + sg * 16u;
            threadgroup half* d1 = d0 + 16u * BK_PAD;
            if (vk) {
                ulong p = ((ulong(r0a) << 32) | ulong(r0b)) << sl;
                *reinterpret_cast<threadgroup half4*>(d0 + hy * BK_PAD + hx) = half4(
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(p >> 30u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(p >> 28u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(p >> 14u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(p >> 12u))]));
                *reinterpret_cast<threadgroup half4*>(d0 + (hy + 8u) * BK_PAD + hx) = half4(
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(p >> 22u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(p >> 20u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(p >> 6u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(p >> 4u))]));
            } else {
                *reinterpret_cast<threadgroup half4*>(d0 + hy * BK_PAD + hx) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(d0 + (hy + 8u) * BK_PAD + hx) = half4(0.0h);
            }
            if (vk && has_nt1) {
                ulong q = ((ulong(r1a) << 32) | ulong(r1b)) << sl;
                *reinterpret_cast<threadgroup half4*>(d1 + hy * BK_PAD + hx) = half4(
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(q >> 30u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(q >> 28u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(q >> 14u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(q >> 12u))]));
                *reinterpret_cast<threadgroup half4*>(d1 + (hy + 8u) * BK_PAD + hx) = half4(
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(q >> 22u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(q >> 20u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(q >> 6u))]),
                    decode_e4m3_u8_scaled(vtab_tg_u8[lut_e4m3_perm12<2>(ushort(q >> 4u))]));
            } else {
                *reinterpret_cast<threadgroup half4*>(d1 + hy * BK_PAD + hx) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(d1 + (hy + 8u) * BK_PAD + hx) = half4(0.0h);
            }
        };

        store_pair(Ws, 0u, a0, a1, b0w, b1w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kt_base = 0u, it = 0u; kt_base < uint(K_TILES); kt_base += 4u, ++it) {
            bool more = (kt_base + 4u) < uint(K_TILES);
            uint na0 = 0u, na1 = 0u, nb0 = 0u, nb1 = 0u;
            if (more && nt_base < uint(N_TILES) && (kt_base + 4u + sg) < uint(K_TILES)) {
                size_t koff = size_t(kt_base + 4u + sg) * size_t(WPT);
                const device uint32_t* t0 = reinterpret_cast<const device uint32_t*>(trellis + base0 + koff);
                na0 = t0[s];
                na1 = t0[s1];
                if (has_nt1) {
                    const device uint32_t* t1 = reinterpret_cast<const device uint32_t*>(trellis + base1 + koff);
                    nb0 = t1[s];
                    nb1 = t1[s1];
                }
            }

            const threadgroup half* cur_Ws = Ws + (it & 1u) * TILE_SZ;
            if (int(sg_m) < int(tgp_bm)) {
                for (uint kl = 0u; kl < 4u; ++kl) {
                    size_t k_glob = size_t(kt_base + kl) * 16u;
                    if (k_glob < size_t(K_DIM)) {
                        uint k_sub = kl * 16u + uint(fn);
                        const threadgroup half* p0 = cur_Ws + uint(fm) * BK_PAD + k_sub;
                        const threadgroup half* p1 = p0 + 16u * BK_PAD;
                        vec<half, 4> b0_lo = *reinterpret_cast<const threadgroup vec<half, 4>*>(p0);
                        vec<half, 4> b0_hi = *reinterpret_cast<const threadgroup vec<half, 4>*>(p0 + 8u * BK_PAD);
                        vec<half, 4> b1_lo = *reinterpret_cast<const threadgroup vec<half, 4>*>(p1);
                        vec<half, 4> b1_hi = *reinterpret_cast<const threadgroup vec<half, 4>*>(p1 + 8u * BK_PAD);
                        vec<half, 8> b0 = vec<half, 8>(b0_lo[0], b0_lo[1], b0_lo[2], b0_lo[3],
                                                       b0_hi[0], b0_hi[1], b0_hi[2], b0_hi[3]);
                        vec<half, 8> b1 = vec<half, 8>(b1_lo[0], b1_lo[1], b1_lo[2], b1_lo[3],
                                                       b1_hi[0], b1_hi[1], b1_hi[2], b1_hi[3]);
                        vec<half, 4> a_lo = *reinterpret_cast<const device vec<half, 4>*>(x_ptr0 + k_glob);
                        vec<half, 4> a_hi = *reinterpret_cast<const device vec<half, 4>*>(x_ptr1 + k_glob);
                        vec<half, 8> a = vec<half, 8>(a_lo[0], a_lo[1], a_lo[2], a_lo[3],
                                                      a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
                        exl3_nax_mma_16x32x16(c0, c1, a, b0, b1);
                    }
                }
            }
            if (more) {
                store_pair(Ws + ((it + 1u) & 1u) * TILE_SZ, kt_base + 4u, na0, na1, nb0, nb1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint buf = 0u;
        for (uint kt_base = 0u; kt_base < uint(K_TILES); kt_base += 4u) {
            threadgroup half* cur_Ws = DOUBLE_BUF ? (Ws + buf * TILE_SZ) : Ws;
            #pragma clang loop unroll(full)
            for (uint nl = 0u; nl < BN_TILES; ++nl) {
                uint kl = sg;
                uint nt = nt_base + nl;
                uint kt = kt_base + kl;
                threadgroup half* ws_tile = cur_Ws + (nl * 16u) * BK_PAD + kl * 16u;
                if (nt < uint(N_TILES) && kt < uint(K_TILES)) {
                    size_t tile_idx = (size_t(group) * size_t(N_TILES) + size_t(nt)) * size_t(K_TILES) + size_t(kt);
                    unpack_nax_tile_to_ws<CODEBOOK, BITS>(
                        trellis + tile_idx * size_t(WPT), lane, hy, hx, vtab_tg_u8, dtab, ws_tile, BK_PAD);
                } else {
                    *reinterpret_cast<threadgroup half4*>(ws_tile + hy * BK_PAD + hx) = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(ws_tile + (hy + 8u) * BK_PAD + hx) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (int(sg_m) < int(tgp_bm)) {
                for (uint kl = 0u; kl < 4u; ++kl) {
                    size_t k_glob = size_t(kt_base + kl) * 16u;
                    if (k_glob < size_t(K_DIM)) {
                        uint k_sub = kl * 16u + uint(fn);
                        const threadgroup half* p0 = cur_Ws + (sg_n + uint(fm)) * BK_PAD + k_sub;
                        const threadgroup half* p1 = p0 + 16u * BK_PAD;
                        vec<half, 4> b0_lo = *reinterpret_cast<const threadgroup vec<half, 4>*>(p0);
                        vec<half, 4> b0_hi = *reinterpret_cast<const threadgroup vec<half, 4>*>(p0 + 8u * BK_PAD);
                        vec<half, 4> b1_lo = *reinterpret_cast<const threadgroup vec<half, 4>*>(p1);
                        vec<half, 4> b1_hi = *reinterpret_cast<const threadgroup vec<half, 4>*>(p1 + 8u * BK_PAD);
                        vec<half, 8> b0 = vec<half, 8>(b0_lo[0], b0_lo[1], b0_lo[2], b0_lo[3],
                                                       b0_hi[0], b0_hi[1], b0_hi[2], b0_hi[3]);
                        vec<half, 8> b1 = vec<half, 8>(b1_lo[0], b1_lo[1], b1_lo[2], b1_lo[3],
                                                       b1_hi[0], b1_hi[1], b1_hi[2], b1_hi[3]);
                        vec<half, 4> a_lo = *reinterpret_cast<const device vec<half, 4>*>(x_ptr0 + k_glob);
                        vec<half, 4> a_hi = *reinterpret_cast<const device vec<half, 4>*>(x_ptr1 + k_glob);
                        vec<half, 8> a = vec<half, 8>(a_lo[0], a_lo[1], a_lo[2], a_lo[3],
                                                      a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
                        exl3_nax_mma_16x32x16(c0, c1, a, b0, b1);
                    }
                }
            }
            if (DOUBLE_BUF) {
                buf ^= 1u;
            } else {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    constexpr float kOutScale = (CODEBOOK == 0) ? 256.0f : 1.0f;
    uint out_col0 = nt_base * 16u + sg_n + uint(fn);
    uint out_col1 = out_col0 + 16u;
    for (int ri = 0; ri < 2; ++ri) {
        int r_local = int(sg_m) + int(fm) + ri * 8;
        if (r_local < int(tgp_bm)) {
            device float* row_ptr = y_rot + size_t(y_row + r_local) * size_t(N_DIM);
            if (out_col0 + 4u <= N_DIM) {
                *reinterpret_cast<device vec<float, 4>*>(row_ptr + out_col0) =
                    vec<float, 4>(c0[ri * 4 + 0], c0[ri * 4 + 1],
                                  c0[ri * 4 + 2], c0[ri * 4 + 3]) * kOutScale;
            }
            if (out_col1 + 4u <= N_DIM) {
                *reinterpret_cast<device vec<float, 4>*>(row_ptr + out_col1) =
                    vec<float, 4>(c1[ri * 4 + 0], c1[ri * 4 + 1],
                                  c1[ri * 4 + 2], c1[ri * 4 + 3]) * kOutScale;
            }
        }
    }
"""


def _metal_gpu_active() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


def _nax_tensor_ops_active() -> bool:
    return _metal_gpu_active() and _smla_is_available(_SMLA_TENSOR_OPS.name)


@lru_cache(maxsize=1)
def _reconstruct_kernel():
    return mx.fast.metal_kernel(
        name="exl3_reconstruct_rotated",
        input_names=["trellis", "vtab", "dtab"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=_RECONSTRUCT_SOURCE,
    )


@lru_cache(maxsize=1)
def _reconstruct_indexed_kernel():
    return mx.fast.metal_kernel(
        name="exl3_reconstruct_indexed",
        input_names=["trellis", "expert_ids", "vtab", "dtab"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=_RECONSTRUCT_INDEXED_SOURCE,
    )


@lru_cache(maxsize=1)
def _moe_pre_had_dual_kernel():
    return mx.fast.metal_kernel(
        name="exl3_moe_pre_had_dual",
        input_names=["x", "inds", "gate_suh", "up_suh"],
        output_names=["xh_gate", "xh_up"],
        header=_METAL_HEADER,
        source=_MOE_PRE_HAD_DUAL_SOURCE,
    )


@lru_cache(maxsize=1)
def _moe_gate_up_gemv_kernel():
    return mx.fast.metal_kernel(
        name="exl3_moe_gate_up_gemv",
        input_names=["xh_gate", "xh_up", "inds", "gate_trellis", "up_trellis", "dtab"],
        output_names=["gate_rot", "up_rot"],
        header=_METAL_HEADER,
        source=_MOE_GATE_UP_GEMV_SOURCE,
    )


@lru_cache(maxsize=1)
def _moe_mid_act_had_kernel():
    return mx.fast.metal_kernel(
        name="exl3_moe_mid_act_had",
        input_names=["gate_rot", "up_rot", "inds", "gate_svh", "up_svh", "down_suh", "beta", "lbeta"],
        output_names=["h_rot"],
        header=_METAL_HEADER,
        source=_MOE_MID_ACT_HAD_SOURCE,
    )


@lru_cache(maxsize=1)
def _single_gemv_kernel():
    return mx.fast.metal_kernel(
        name="exl3_single_gemv",
        input_names=["xh", "inds", "trellis", "dtab"],
        output_names=["y_rot"],
        header=_METAL_HEADER,
        source=_MOE_SINGLE_GEMV_SOURCE,
    )


@lru_cache(maxsize=1)
def _post_had_combine_kernel():
    return mx.fast.metal_kernel(
        name="exl3_post_had_combine",
        input_names=["y_rot", "inds", "scores", "svh"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=_MOE_POST_HAD_COMBINE_SOURCE,
    )


@lru_cache(maxsize=1)
def _pre_had_single_kernel():
    return mx.fast.metal_kernel(
        name="exl3_pre_had_single",
        input_names=["x", "order", "inds", "suh"],
        output_names=["xh"],
        header=_METAL_HEADER,
        source=_PRE_HAD_SINGLE_SOURCE,
    )


@lru_cache(maxsize=1)
def _expert_offsets_kernel():
    return mx.fast.metal_kernel(
        name="exl3_expert_offsets",
        input_names=["sorted_inds"],
        output_names=["offsets"],
        header=_METAL_HEADER,
        source=_EXPERT_OFFSETS_SOURCE,
    )


@lru_cache(maxsize=1)
def _moe_pre_had_dual_sorted_kernel():
    return mx.fast.metal_kernel(
        name="exl3_moe_pre_had_dual_sorted",
        input_names=["x", "order", "sorted_inds", "gate_suh", "up_suh"],
        output_names=["xh_gate", "xh_up"],
        header=_METAL_HEADER,
        source=_MOE_PRE_HAD_DUAL_SORTED_SOURCE,
    )


@lru_cache(maxsize=1)
def _post_had_combine_sorted_kernel():
    return mx.fast.metal_kernel(
        name="exl3_post_had_combine_sorted",
        input_names=["y_rot", "inv_order", "inds", "scores", "svh"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=_POST_HAD_COMBINE_SORTED_SOURCE,
    )


@lru_cache(maxsize=1)
def _tile_schedule_kernel():
    return mx.fast.metal_kernel(
        name="exl3_tile_schedule",
        input_names=["offsets"],
        output_names=["sched"],
        header=_METAL_HEADER,
        source=_TILE_SCHEDULE_SOURCE,
    )


@lru_cache(maxsize=1)
def _fused_sort_schedule_kernel():
    return mx.fast.metal_kernel(
        name="exl3_fused_sort_schedule_256",
        input_names=["inds"],
        output_names=["order", "inv_order", "sorted_inds", "sched"],
        header=_METAL_HEADER,
        source=_FUSED_SORT_SCHEDULE_256_SOURCE,
    )


@lru_cache(maxsize=1)
def _moe_grouped_gate_up_gemv_kernel():
    return mx.fast.metal_kernel(
        name="exl3_moe_grouped_gate_up_gemv",
        input_names=["xh_gate", "xh_up", "sched", "gate_trellis", "up_trellis", "dtab"],
        output_names=["gate_rot", "up_rot"],
        header=_METAL_HEADER,
        source=_MOE_GROUPED_GATE_UP_GEMV_SOURCE,
    )


@lru_cache(maxsize=1)
def _grouped_single_gemv_kernel():
    return mx.fast.metal_kernel(
        name="exl3_grouped_single_gemv",
        input_names=["xh", "sched", "trellis", "dtab"],
        output_names=["y_rot"],
        header=_METAL_HEADER,
        source=_MOE_GROUPED_SINGLE_GEMV_SOURCE,
    )


@lru_cache(maxsize=1)
def _nax_grouped_gate_up_verify_kernel():
    return mx.fast.metal_kernel(
        name="exl3_nax_grouped_gate_up_verify",
        input_names=["xh_gate", "xh_up", "sched", "gate_trellis", "up_trellis", "dtab"],
        output_names=["gate_rot", "up_rot"],
        header=_NAX_METAL_HEADER,
        source=_NAX_GROUPED_GATE_UP_VERIFY_SOURCE,
    )


@lru_cache(maxsize=1)
def _nax_grouped_single_verify_kernel():
    return mx.fast.metal_kernel(
        name="exl3_nax_grouped_single_verify",
        input_names=["xh", "sched", "trellis", "dtab"],
        output_names=["y_rot"],
        header=_NAX_METAL_HEADER,
        source=_NAX_GROUPED_SINGLE_VERIFY_SOURCE,
    )


@lru_cache(maxsize=1)
def _nax_grouped_single_mm_kernel():
    return mx.fast.metal_kernel(
        name="exl3_nax_grouped_single_mm",
        input_names=["xh", "sched", "trellis", "vtab", "dtab"],
        output_names=["y_rot"],
        header=_NAX_METAL_HEADER,
        source=_NAX_GROUPED_SINGLE_MM_SOURCE,
    )


def _had_dispatch(
    n_blocks: int, m_rows: int
) -> tuple[int, tuple[int, int, int], tuple[int, int, int]]:
    rpt = 8 if m_rows >= 8 else 1
    tgp = 32 * rpt
    return rpt, (n_blocks * tgp, (m_rows + rpt - 1) // rpt, 1), (tgp, 1, 1)


@lru_cache(maxsize=1)
def _zero_offset_i32() -> mx.array:
    return mx.zeros((1,), dtype=mx.int32)


@lru_cache(maxsize=1)
def _dummy_u32() -> mx.array:
    return mx.zeros((1,), dtype=mx.uint32)


@lru_cache(maxsize=1)
def _dummy_f32() -> mx.array:
    return mx.zeros((1,), dtype=mx.float32)


def exl3_reconstruct_rotated(
    trellis: mx.array,
    *,
    bits: int = 2,
    codebook: str = LUT_E4M3,
    out_dtype: mx.Dtype = mx.float16,
) -> mx.array:
    """Decode [..., N_tiles, K_tiles, 16*bits] int16 -> [..., N, K] rotated weights."""
    cb = normalize_codebook(codebook)
    if not _metal_gpu_active() or bits not in (2, 3, 4):
        return _reconstruct_rotated_mlx(
            trellis, bits=bits, codebook=cb, out_dtype=out_dtype
        )

    lead = trellis.shape[:-3]
    nt, kt, wpt = trellis.shape[-3:]
    batch = 1
    for d in lead:
        batch *= d
    trellis_4d = trellis.reshape(batch, nt, kt, wpt)
    vtab = lut_e4m3_value_table_u8()
    dtab = direct_table_f16(cb, bits) if cb != LUT_E4M3 else lut_e4m3_value_table_f16()
    spt = 4
    kt_groups = (kt + spt - 1) // spt
    (out,) = _reconstruct_kernel()(
        inputs=[trellis_4d, vtab, dtab],
        template=[
            ("OUT_T", out_dtype),
            ("CODEBOOK", CODEBOOK_IDS[cb]),
            ("BITS", bits),
            ("N_TILES", nt),
            ("K_TILES", kt),
            ("SPT", spt),
        ],
        grid=(kt_groups * 32 * spt, nt, batch),
        threadgroup=(32 * spt, 1, 1),
        output_shapes=[(batch, nt * 16, kt * 16)],
        output_dtypes=[out_dtype],
    )
    return out.reshape(*lead, nt * 16, kt * 16)


def exl3_reconstruct_selected_experts(
    trellis: mx.array,
    expert_ids: mx.array,
    *,
    bits: int = 2,
    codebook: str = LUT_E4M3,
    out_dtype: mx.Dtype = mx.float16,
) -> mx.array:
    """Decode only ``expert_ids`` [U] from [E, N_tiles, K_tiles, 16*bits] -> [U, N, K]."""
    cb = normalize_codebook(codebook)
    if not _metal_gpu_active() or bits not in (2, 3, 4):
        return exl3_reconstruct_rotated(
            trellis[expert_ids], bits=bits, codebook=cb, out_dtype=out_dtype
        )

    _, nt, kt, _ = trellis.shape
    u_count = expert_ids.size
    vtab = lut_e4m3_value_table_u8()
    dtab = direct_table_f16(cb, bits) if cb != LUT_E4M3 else lut_e4m3_value_table_f16()
    spt = 4
    kt_groups = (kt + spt - 1) // spt
    (out,) = _reconstruct_indexed_kernel()(
        inputs=[trellis, expert_ids.astype(mx.uint32), vtab, dtab],
        template=[
            ("OUT_T", out_dtype),
            ("CODEBOOK", CODEBOOK_IDS[cb]),
            ("BITS", bits),
            ("N_TILES", nt),
            ("K_TILES", kt),
            ("SPT", spt),
        ],
        grid=(kt_groups * 32 * spt, nt, u_count),
        threadgroup=(32 * spt, 1, 1),
        output_shapes=[(u_count, nt * 16, kt * 16)],
        output_dtypes=[out_dtype],
    )
    return out


def exl3_linear_forward(
    x: mx.array,
    trellis: mx.array,
    suh: mx.array,
    svh: mx.array,
    *,
    bits: int = 2,
    codebook: str = LUT_E4M3,
    bias: Optional[mx.array] = None,
    gemv_max_rows: int = 16,
    prefill_chunk_n: int = 4096,
) -> mx.array:
    """EXL3 dense linear forward: ``y = H128(H128(x * suh) @ W_rot.T) * svh + bias``."""
    cb = normalize_codebook(codebook)
    orig_shape = x.shape
    nt, kt, _ = trellis.shape
    out_features = nt * 16
    in_features = kt * 16
    x2d = x.reshape(-1, in_features)
    rows = x2d.shape[0]
    out_dtype = x.dtype

    if (
        _metal_gpu_active()
        and bits in (2, 3, 4)
        and 1 <= rows <= gemv_max_rows
        and in_features % HAD_BLOCK == 0
        and out_features % HAD_BLOCK == 0
    ):
        suh_2d = suh.reshape(1, in_features)
        svh_2d = svh.reshape(1, out_features)
        dummy_inds = _dummy_u32()
        rpt, had_grid, had_tg = _had_dispatch(in_features // HAD_BLOCK, rows)
        (xh,) = _pre_had_single_kernel()(
            inputs=[x2d, dummy_inds, dummy_inds, suh_2d],
            template=[
                ("SORTED", False),
                ("INDEXED", False),
                ("TOP_K", 1),
                ("K_DIM", in_features),
                ("ROWS_PER_TG", rpt),
                ("M_ROWS", rows),
            ],
            grid=had_grid,
            threadgroup=had_tg,
            output_shapes=[(rows, in_features)],
            output_dtypes=[mx.float16],
        )
        dtab, e4m3_u8 = _gemv_direct_table(cb, bits)
        spt = 8 if kt >= 8 else (4 if kt >= 4 else 1)
        (y_rot,) = _single_gemv_kernel()(
            inputs=[xh, dummy_inds, trellis[None, ...], dtab],
            template=[
                ("INDEXED", False),
                ("E4M3_U8", e4m3_u8),
                ("BITS", bits),
                ("N_TILES", nt),
                ("K_TILES", kt),
                ("SPT", spt),
            ],
            grid=(nt * 32 * spt, rows, 1),
            threadgroup=(32 * spt, 1, 1),
            output_shapes=[(rows, out_features)],
            output_dtypes=[mx.float32],
        )
        (y,) = _post_had_combine_kernel()(
            inputs=[y_rot, dummy_inds, _dummy_f32(), svh_2d],
            template=[
                ("OUT_T", out_dtype),
                ("COMBINE", False),
                ("INDEXED", False),
                ("TOP_K", 1),
                ("N_DIM", out_features),
            ],
            grid=((out_features // HAD_BLOCK) * 32, rows, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows, out_features)],
            output_dtypes=[out_dtype],
        )
        if bias is not None:
            y = y + bias.astype(out_dtype)
        return y.reshape(*orig_shape[:-1], out_features)

    if (
        _nax_tensor_ops_active()
        and bits in (2, 3, 4)
        and rows > gemv_max_rows
        and in_features % HAD_BLOCK == 0
        and out_features % HAD_BLOCK == 0
    ):
        suh_2d = suh.reshape(1, in_features)
        svh_2d = svh.reshape(1, out_features)
        dummy_inds = _dummy_u32()
        rpt, had_grid, had_tg = _had_dispatch(in_features // HAD_BLOCK, rows)
        (xh,) = _pre_had_single_kernel()(
            inputs=[x2d, dummy_inds, dummy_inds, suh_2d],
            template=[
                ("SORTED", False),
                ("INDEXED", False),
                ("TOP_K", 1),
                ("K_DIM", in_features),
                ("ROWS_PER_TG", rpt),
                ("M_ROWS", rows),
            ],
            grid=had_grid,
            threadgroup=had_tg,
            output_shapes=[(rows, in_features)],
            output_dtypes=[mx.float16],
        )
        vtab = lut_e4m3_value_table_u8()
        dtab = direct_table_f16(cb, bits) if cb != LUT_E4M3 else lut_e4m3_value_table_f16()
        bm, bn, wn = (64, 32, 1) if rows >= 64 else (32, 64, 2)
        n_blocks = (out_features + bn - 1) // bn
        m_tiles = (rows + bm - 1) // bm
        (sched,) = _tile_schedule_kernel()(
            inputs=[_zero_offset_i32()],
            template=[
                ("NUM_EXPERTS", 1),
                ("M_PAIRS", rows),
                ("BM", bm),
                ("MAX_TILES", m_tiles),
            ],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m_tiles, 4)],
            output_dtypes=[mx.int32],
        )
        (y_rot,) = _nax_grouped_single_mm_kernel()(
            inputs=[xh, sched, trellis[None, ...], vtab, dtab],
            template=[
                ("CODEBOOK", CODEBOOK_IDS[cb]),
                ("BITS", bits),
                ("N_TILES", nt),
                ("K_TILES", kt),
                ("BN", bn),
                ("WN", wn),
            ],
            grid=(n_blocks * 128, m_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, out_features)],
            output_dtypes=[mx.float32],
        )
        (y,) = _post_had_combine_kernel()(
            inputs=[y_rot, dummy_inds, _dummy_f32(), svh_2d],
            template=[
                ("OUT_T", out_dtype),
                ("COMBINE", False),
                ("INDEXED", False),
                ("TOP_K", 1),
                ("N_DIM", out_features),
            ],
            grid=((out_features // HAD_BLOCK) * 32, rows, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows, out_features)],
            output_dtypes=[out_dtype],
        )
        if bias is not None:
            y = y + bias.astype(out_dtype)
        return y.reshape(*orig_shape[:-1], out_features)

    # Fallback CPU / non-NAX prefill path: float16 rotated boundary precision
    compute_dtype = mx.float16 if out_dtype in (mx.float16, mx.bfloat16) else mx.float32
    xh = hadamard_128(x2d.astype(mx.float32) * suh.astype(mx.float32)).astype(compute_dtype)
    chunk_tiles = max(8, prefill_chunk_n // 16)
    if nt <= chunk_tiles:
        w_rot = exl3_reconstruct_rotated(
            trellis, bits=bits, codebook=cb, out_dtype=compute_dtype
        )
        y_rot = xh @ w_rot.T
    else:
        parts = []
        for n0 in range(0, nt, chunk_tiles):
            w_chunk = exl3_reconstruct_rotated(
                trellis[n0 : n0 + chunk_tiles],
                bits=bits,
                codebook=cb,
                out_dtype=compute_dtype,
            )
            parts.append(xh @ w_chunk.T)
        y_rot = mx.concatenate(parts, axis=-1)

    y = (hadamard_128(y_rot.astype(mx.float32)) * svh.astype(mx.float32)).astype(out_dtype)
    if bias is not None:
        y = y + bias.astype(out_dtype)
    return y.reshape(*orig_shape[:-1], out_features)


def exl3_switch_linear_forward(
    x: mx.array,
    indices: mx.array,
    trellis: mx.array,
    suh: mx.array,
    svh: mx.array,
    *,
    bits: int = 2,
    codebook: str = LUT_E4M3,
    bias: Optional[mx.array] = None,
    sorted_indices: bool = False,
    gemv_max_pairs: int = 128,
) -> mx.array:
    """EXL3 routed SwitchLinear forward matching ``mlx_lm.layers.moe.SwitchLinear``."""
    cb = normalize_codebook(codebook)
    _, nt, kt, _ = trellis.shape
    out_features = nt * 16
    in_features = kt * 16
    out_dtype = x.dtype

    batch_x = x.shape[:-2]
    m_dim = x.shape[-2]
    target_batch = mx.broadcast_shapes(batch_x, indices.shape)
    x_b = mx.broadcast_to(x, (*target_batch, m_dim, in_features))
    idx_b = mx.broadcast_to(indices, target_batch)
    if m_dim != 1:
        idx_b = mx.broadcast_to(mx.expand_dims(idx_b, -1), (*target_batch, m_dim))

    x_flat = x_b.reshape(-1, in_features)
    idx_flat = idx_b.reshape(-1).astype(mx.uint32)
    pairs = x_flat.shape[0]

    if (
        _metal_gpu_active()
        and bits in (2, 3, 4)
        and 1 <= pairs <= (16 if _nax_tensor_ops_active() else gemv_max_pairs)
        and in_features % HAD_BLOCK == 0
        and out_features % HAD_BLOCK == 0
    ):
        rpt_p, p_grid, p_tg = _had_dispatch(in_features // HAD_BLOCK, pairs)
        (xh,) = _pre_had_single_kernel()(
            inputs=[x_flat, _dummy_u32(), idx_flat, suh],
            template=[
                ("SORTED", False),
                ("INDEXED", True),
                ("TOP_K", 1),
                ("K_DIM", in_features),
                ("ROWS_PER_TG", rpt_p),
                ("M_ROWS", pairs),
            ],
            grid=p_grid,
            threadgroup=p_tg,
            output_shapes=[(pairs, in_features)],
            output_dtypes=[mx.float16],
        )
        dtab, e4m3_u8 = _gemv_direct_table(cb, bits)
        spt = 8 if kt >= 8 else (4 if kt >= 4 else 1)
        (y_rot,) = _single_gemv_kernel()(
            inputs=[xh, idx_flat, trellis, dtab],
            template=[
                ("INDEXED", True),
                ("E4M3_U8", e4m3_u8),
                ("BITS", bits),
                ("N_TILES", nt),
                ("K_TILES", kt),
                ("SPT", spt),
            ],
            grid=(nt * 32 * spt, pairs, 1),
            threadgroup=(32 * spt, 1, 1),
            output_shapes=[(pairs, out_features)],
            output_dtypes=[mx.float32],
        )
        (y,) = _post_had_combine_kernel()(
            inputs=[y_rot, idx_flat, _dummy_f32(), svh],
            template=[
                ("OUT_T", out_dtype),
                ("COMBINE", False),
                ("INDEXED", True),
                ("TOP_K", 1),
                ("N_DIM", out_features),
            ],
            grid=((out_features // HAD_BLOCK) * 32, pairs, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(pairs, out_features)],
            output_dtypes=[out_dtype],
        )
        y = y.reshape(*target_batch, m_dim, out_features)
        if bias is not None:
            y = y + mx.expand_dims(bias[indices].astype(out_dtype), -2)
        return y

    if (
        _nax_tensor_ops_active()
        and bits in (2, 3, 4)
        and pairs > 16
        and in_features % HAD_BLOCK == 0
        and out_features % HAD_BLOCK == 0
    ):
        num_experts = trellis.shape[0]
        verify_bm = 8
        if not sorted_indices and pairs < 2 * num_experts and pairs <= 256:
            order, inv_order, sorted_inds, sched = _fused_sort_schedule_kernel()(
                inputs=[idx_flat],
                template=[
                    ("M_PAIRS", pairs),
                    ("BM", verify_bm),
                    ("MAX_TILES", pairs),
                ],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(pairs,), (pairs,), (pairs,), (pairs, 4)],
                output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.int32],
            )
            offsets = None
        else:
            if sorted_indices:
                order = mx.arange(pairs, dtype=mx.uint32)
                inv_order = order
                sorted_inds = idx_flat
            else:
                order = mx.argsort(idx_flat).astype(mx.uint32)
                inv_order = mx.argsort(order).astype(mx.uint32)
                sorted_inds = idx_flat[order]
            (offsets,) = _expert_offsets_kernel()(
                inputs=[sorted_inds],
                template=[("M_PAIRS", pairs), ("NUM_EXPERTS", num_experts)],
                grid=(((num_experts + 127) // 128) * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(num_experts,)],
                output_dtypes=[mx.int32],
            )
            sched = None
        rpt_in, in_grid, in_tg = _had_dispatch(in_features // HAD_BLOCK, pairs)
        (xh_sorted,) = _pre_had_single_kernel()(
            inputs=[x_flat, order, sorted_inds, suh],
            template=[
                ("SORTED", not sorted_indices),
                ("INDEXED", True),
                ("TOP_K", 1),
                ("K_DIM", in_features),
                ("ROWS_PER_TG", rpt_in),
                ("M_ROWS", pairs),
            ],
            grid=in_grid,
            threadgroup=in_tg,
            output_shapes=[(pairs, in_features)],
            output_dtypes=[mx.float16],
        )
        if pairs < 2 * num_experts and pairs <= 256:
            dtab, e4m3_u8 = _gemv_direct_table(cb, bits)
            spt = 8 if kt >= 8 else (4 if kt >= 4 else 1)
            if sched is None:
                (sched,) = _tile_schedule_kernel()(
                    inputs=[offsets],
                    template=[
                        ("NUM_EXPERTS", num_experts),
                        ("M_PAIRS", pairs),
                        ("BM", verify_bm),
                        ("MAX_TILES", pairs),
                    ],
                    grid=(256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(pairs, 4)],
                    output_dtypes=[mx.int32],
                )
            nt_pairs = (nt + 1) // 2
            (y_rot_sorted,) = _nax_grouped_single_verify_kernel()(
                inputs=[xh_sorted, sched, trellis, dtab],
                template=[
                    ("E4M3_U8", e4m3_u8),
                    ("BITS", bits),
                    ("N_TILES", nt),
                    ("K_TILES", kt),
                    ("SPT", spt),
                    ("MAX_M", verify_bm),
                ],
                grid=(nt_pairs * 32 * spt, pairs, 1),
                threadgroup=(32 * spt, 1, 1),
                output_shapes=[(pairs, out_features)],
                output_dtypes=[mx.float32],
            )
        else:
            vtab = lut_e4m3_value_table_u8()
            dtab = direct_table_f16(cb, bits) if cb != LUT_E4M3 else lut_e4m3_value_table_f16()
            bm, bn, wn = (64, 32, 1) if pairs > 16 * num_experts else (32, 64, 2)
            n_blocks = (out_features + bn - 1) // bn
            max_row_tiles = min(pairs, (pairs // bm) + min(pairs, num_experts))
            (sched,) = _tile_schedule_kernel()(
                inputs=[offsets],
                template=[
                    ("NUM_EXPERTS", num_experts),
                    ("M_PAIRS", pairs),
                    ("BM", bm),
                    ("MAX_TILES", max_row_tiles),
                ],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(max_row_tiles, 4)],
                output_dtypes=[mx.int32],
            )
            (y_rot_sorted,) = _nax_grouped_single_mm_kernel()(
                inputs=[xh_sorted, sched, trellis, vtab, dtab],
                template=[
                    ("CODEBOOK", CODEBOOK_IDS[cb]),
                    ("BITS", bits),
                    ("N_TILES", nt),
                    ("K_TILES", kt),
                    ("BN", bn),
                    ("WN", wn),
                ],
                grid=(n_blocks * 128, max_row_tiles, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(pairs, out_features)],
                output_dtypes=[mx.float32],
            )
        rpt_out, out_grid, out_tg = _had_dispatch(out_features // HAD_BLOCK, pairs)
        (y,) = _post_had_combine_sorted_kernel()(
            inputs=[y_rot_sorted, inv_order, idx_flat, _dummy_f32(), svh],
            template=[
                ("OUT_T", out_dtype),
                ("COMBINE", False),
                ("SORTED", not sorted_indices),
                ("INDEXED", True),
                ("TOP_K", 1),
                ("N_DIM", out_features),
                ("ROWS_PER_TG", rpt_out),
                ("M_ROWS", pairs),
            ],
            grid=out_grid,
            threadgroup=out_tg,
            output_shapes=[(pairs, out_features)],
            output_dtypes=[out_dtype],
        )
        y = y.reshape(*target_batch, m_dim, out_features)
        if bias is not None:
            y = y + mx.expand_dims(bias[indices].astype(out_dtype), -2)
        return y

    # Fallback CPU / non-NAX path using unique active experts + mx.gather_mm
    compute_dtype = mx.float16 if out_dtype in (mx.float16, mx.bfloat16) else mx.float32
    xh = hadamard_128(
        x_flat.astype(mx.float32) * suh[idx_flat].astype(mx.float32)
    ).astype(compute_dtype)

    # Compact active expert ids on host/device when num_experts is large to cap transient RAM
    num_experts = trellis.shape[0]
    full_bytes = num_experts * out_features * in_features * 2
    if full_bytes <= (256 << 20):
        w_rot = exl3_reconstruct_rotated(
            trellis, bits=bits, codebook=cb, out_dtype=compute_dtype
        )
        y_rot = mx.gather_mm(
            xh[:, None, :],
            w_rot.swapaxes(-1, -2),
            rhs_indices=idx_flat,
            sorted_indices=sorted_indices,
        ).squeeze(1)
    else:
        idx_np = np.asarray(idx_flat)
        uniq_np, inv_np = np.unique(idx_np, return_inverse=True)
        uniq_mx = mx.array(uniq_np.astype(np.uint32))
        inv_mx = mx.array(inv_np.astype(np.uint32))
        # Chunk unique experts to at most 128 experts per batch (~256 MiB transient)
        e_chunk = max(1, (256 << 20) // max(1, out_features * in_features * 2))
        if uniq_np.size <= e_chunk:
            w_sub = exl3_reconstruct_selected_experts(
                trellis, uniq_mx, bits=bits, codebook=cb, out_dtype=compute_dtype
            )
            y_rot = mx.gather_mm(
                xh[:, None, :],
                w_sub.swapaxes(-1, -2),
                rhs_indices=inv_mx,
                sorted_indices=sorted_indices,
            ).squeeze(1)
        else:
            y_parts = mx.zeros((pairs, out_features), dtype=compute_dtype)
            for u0 in range(0, uniq_np.size, e_chunk):
                u1 = min(u0 + e_chunk, uniq_np.size)
                mask_np = (inv_np >= u0) & (inv_np < u1)
                pos_np = np.nonzero(mask_np)[0]
                pos_mx = mx.array(pos_np.astype(np.uint32))
                local_inv = mx.array((inv_np[pos_np] - u0).astype(np.uint32))
                w_sub = exl3_reconstruct_selected_experts(
                    trellis,
                    uniq_mx[u0:u1],
                    bits=bits,
                    codebook=cb,
                    out_dtype=compute_dtype,
                )
                part = mx.gather_mm(
                    xh[pos_mx][:, None, :],
                    w_sub.swapaxes(-1, -2),
                    rhs_indices=local_inv,
                    sorted_indices=False,
                ).squeeze(1)
                y_parts[pos_mx] = part
            y_rot = y_parts

    y = (hadamard_128(y_rot.astype(mx.float32)) * svh[idx_flat].astype(mx.float32)).astype(
        out_dtype
    )
    y = y.reshape(*target_batch, m_dim, out_features)
    if bias is not None:
        y = y + mx.expand_dims(bias[indices].astype(out_dtype), -2)
    return y


@lru_cache(maxsize=64)
def _compiled_moe_fused_fn(
    e4m3_u8: bool,
    bits: int,
    act_id: int,
    beta: float,
    lbeta: float,
    h_dim: int,
    i_dim: int,
    top_k: int,
    combine: bool,
):
    beta_s = scalar(beta)
    lbeta_s = scalar(lbeta)
    ht = h_dim // 16
    it = i_dim // 16
    spt_gu = 8 if ht >= 8 else (4 if ht >= 4 else 1)
    spt_dn = 8 if it >= 8 else (4 if it >= 4 else 1)

    def run(
        x2d,
        inds_flat,
        scores_flat,
        gate_trellis,
        gate_suh,
        gate_svh,
        up_trellis,
        up_suh,
        up_svh,
        down_trellis,
        down_suh,
        down_svh,
        dtab,
    ):
        tokens = x2d.shape[0]
        pairs = inds_flat.size
        out_dtype = mx.result_type(x2d.dtype, scores_flat.dtype) if combine else x2d.dtype

        xh_gate, xh_up = _moe_pre_had_dual_kernel()(
            inputs=[x2d, inds_flat, gate_suh, up_suh],
            template=[("TOP_K", top_k), ("H", h_dim)],
            grid=((h_dim // HAD_BLOCK) * 32, pairs, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(pairs, h_dim), (pairs, h_dim)],
            output_dtypes=[mx.float16, mx.float16],
        )
        gate_rot, up_rot = _moe_gate_up_gemv_kernel()(
            inputs=[xh_gate, xh_up, inds_flat, gate_trellis, up_trellis, dtab],
            template=[
                ("E4M3_U8", e4m3_u8),
                ("BITS", bits),
                ("N_TILES", it),
                ("K_TILES", ht),
                ("SPT", spt_gu),
            ],
            grid=(it * 32 * spt_gu, pairs, 1),
            threadgroup=(32 * spt_gu, 1, 1),
            output_shapes=[(pairs, i_dim), (pairs, i_dim)],
            output_dtypes=[mx.float32, mx.float32],
        )
        rpt_mid, mid_grid, mid_tg = _had_dispatch(i_dim // HAD_BLOCK, pairs)
        (h_rot,) = _moe_mid_act_had_kernel()(
            inputs=[gate_rot, up_rot, inds_flat, gate_svh, up_svh, down_suh, beta_s, lbeta_s],
            template=[
                ("ACT", act_id),
                ("I_DIM", i_dim),
                ("ROWS_PER_TG", rpt_mid),
                ("M_ROWS", pairs),
            ],
            grid=mid_grid,
            threadgroup=mid_tg,
            output_shapes=[(pairs, i_dim)],
            output_dtypes=[mx.float16],
        )
        (y_rot,) = _single_gemv_kernel()(
            inputs=[h_rot, inds_flat, down_trellis, dtab],
            template=[
                ("INDEXED", True),
                ("E4M3_U8", e4m3_u8),
                ("BITS", bits),
                ("N_TILES", ht),
                ("K_TILES", it),
                ("SPT", spt_dn),
            ],
            grid=(ht * 32 * spt_dn, pairs, 1),
            threadgroup=(32 * spt_dn, 1, 1),
            output_shapes=[(pairs, h_dim)],
            output_dtypes=[mx.float32],
        )
        rows_out = tokens if combine else pairs
        (out,) = _post_had_combine_kernel()(
            inputs=[y_rot, inds_flat, scores_flat, down_svh],
            template=[
                ("OUT_T", out_dtype),
                ("COMBINE", combine),
                ("INDEXED", True),
                ("TOP_K", top_k),
                ("N_DIM", h_dim),
            ],
            grid=((h_dim // HAD_BLOCK) * 32, rows_out, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows_out, h_dim)],
            output_dtypes=[out_dtype],
        )
        return out

    return mx.compile(run)


@lru_cache(maxsize=64)
def _compiled_moe_grouped_gemv_fn(
    e4m3_u8: bool,
    bits: int,
    act_id: int,
    beta: float,
    lbeta: float,
    num_experts: int,
    h_dim: int,
    i_dim: int,
    top_k: int,
    combine: bool,
    use_nax_verify: bool = False,
):
    beta_s = scalar(beta)
    lbeta_s = scalar(lbeta)
    ht = h_dim // 16
    it = i_dim // 16
    spt_gu = 8 if ht >= 8 else (4 if ht >= 4 else 1)
    spt_dn_full = 8 if it >= 8 else (4 if it >= 4 else 1)
    off_grid_x = ((num_experts + 127) // 128) * 128
    it_pairs = (it + 1) // 2
    ht_pairs = (ht + 1) // 2

    def run(
        x2d,
        inds_flat,
        scores_flat,
        gate_trellis,
        gate_suh,
        gate_svh,
        up_trellis,
        up_suh,
        up_svh,
        down_trellis,
        down_suh,
        down_svh,
        dtab,
    ):
        tokens = x2d.shape[0]
        pairs = inds_flat.size
        out_dtype = mx.result_type(x2d.dtype, scores_flat.dtype) if combine else x2d.dtype
        bm = min(8, max(1, tokens)) if use_nax_verify else 4

        if pairs <= 256:
            order, inv_order, sorted_inds, sched = _fused_sort_schedule_kernel()(
                inputs=[inds_flat],
                template=[
                    ("M_PAIRS", pairs),
                    ("BM", bm),
                    ("MAX_TILES", pairs),
                ],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(pairs,), (pairs,), (pairs,), (pairs, 4)],
                output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.int32],
            )
        else:
            order = mx.argsort(inds_flat).astype(mx.uint32)
            inv_order = mx.argsort(order).astype(mx.uint32)
            sorted_inds = inds_flat[order]

            (offsets,) = _expert_offsets_kernel()(
                inputs=[sorted_inds],
                template=[("M_PAIRS", pairs), ("NUM_EXPERTS", num_experts)],
                grid=(off_grid_x, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(num_experts,)],
                output_dtypes=[mx.int32],
            )
            (sched,) = _tile_schedule_kernel()(
                inputs=[offsets],
                template=[
                    ("NUM_EXPERTS", num_experts),
                    ("M_PAIRS", pairs),
                    ("BM", bm),
                    ("MAX_TILES", pairs),
                ],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(pairs, 4)],
                output_dtypes=[mx.int32],
            )
        rpt_pre, pre_grid, pre_tg = _had_dispatch(h_dim // HAD_BLOCK, pairs)
        xh_gate, xh_up = _moe_pre_had_dual_sorted_kernel()(
            inputs=[x2d, order, sorted_inds, gate_suh, up_suh],
            template=[
                ("TOP_K", top_k),
                ("H", h_dim),
                ("ROWS_PER_TG", rpt_pre),
                ("M_ROWS", pairs),
            ],
            grid=pre_grid,
            threadgroup=pre_tg,
            output_shapes=[(pairs, h_dim), (pairs, h_dim)],
            output_dtypes=[mx.float16, mx.float16],
        )
        if use_nax_verify:
            gate_rot, up_rot = _nax_grouped_gate_up_verify_kernel()(
                inputs=[xh_gate, xh_up, sched, gate_trellis, up_trellis, dtab],
                template=[
                    ("E4M3_U8", e4m3_u8),
                    ("BITS", bits),
                    ("N_TILES", it),
                    ("K_TILES", ht),
                    ("SPT", spt_gu),
                    ("MAX_M", bm),
                ],
                grid=(it_pairs * 32 * spt_gu, pairs, 1),
                threadgroup=(32 * spt_gu, 1, 1),
                output_shapes=[(pairs, i_dim), (pairs, i_dim)],
                output_dtypes=[mx.float32, mx.float32],
            )
        else:
            gate_rot, up_rot = _moe_grouped_gate_up_gemv_kernel()(
                inputs=[xh_gate, xh_up, sched, gate_trellis, up_trellis, dtab],
                template=[
                    ("E4M3_U8", e4m3_u8),
                    ("BITS", bits),
                    ("N_TILES", it),
                    ("K_TILES", ht),
                    ("SPT", spt_gu),
                ],
                grid=(it * 32 * spt_gu, pairs, 1),
                threadgroup=(32 * spt_gu, 1, 1),
                output_shapes=[(pairs, i_dim), (pairs, i_dim)],
                output_dtypes=[mx.float32, mx.float32],
            )
        rpt_mid, mid_grid, mid_tg = _had_dispatch(i_dim // HAD_BLOCK, pairs)
        (h_rot,) = _moe_mid_act_had_kernel()(
            inputs=[gate_rot, up_rot, sorted_inds, gate_svh, up_svh, down_suh, beta_s, lbeta_s],
            template=[
                ("ACT", act_id),
                ("I_DIM", i_dim),
                ("ROWS_PER_TG", rpt_mid),
                ("M_ROWS", pairs),
            ],
            grid=mid_grid,
            threadgroup=mid_tg,
            output_shapes=[(pairs, i_dim)],
            output_dtypes=[mx.float16],
        )
        if use_nax_verify:
            spt_dn = (4 if it >= 4 else 1) if pairs <= 64 else spt_dn_full
            (y_rot_sorted,) = _nax_grouped_single_verify_kernel()(
                inputs=[h_rot, sched, down_trellis, dtab],
                template=[
                    ("E4M3_U8", e4m3_u8),
                    ("BITS", bits),
                    ("N_TILES", ht),
                    ("K_TILES", it),
                    ("SPT", spt_dn),
                    ("MAX_M", bm),
                ],
                grid=(ht_pairs * 32 * spt_dn, pairs, 1),
                threadgroup=(32 * spt_dn, 1, 1),
                output_shapes=[(pairs, h_dim)],
                output_dtypes=[mx.float32],
            )
        else:
            (y_rot_sorted,) = _grouped_single_gemv_kernel()(
                inputs=[h_rot, sched, down_trellis, dtab],
                template=[
                    ("E4M3_U8", e4m3_u8),
                    ("BITS", bits),
                    ("N_TILES", ht),
                    ("K_TILES", it),
                    ("SPT", spt_dn_full),
                ],
                grid=(ht * 32 * spt_dn_full, pairs, 1),
                threadgroup=(32 * spt_dn_full, 1, 1),
                output_shapes=[(pairs, h_dim)],
                output_dtypes=[mx.float32],
            )
        rows_out = tokens if combine else pairs
        rpt_post, post_grid, post_tg = _had_dispatch(h_dim // HAD_BLOCK, rows_out)
        (out,) = _post_had_combine_sorted_kernel()(
            inputs=[y_rot_sorted, inv_order, inds_flat, scores_flat, down_svh],
            template=[
                ("OUT_T", out_dtype),
                ("COMBINE", combine),
                ("SORTED", True),
                ("INDEXED", True),
                ("TOP_K", top_k),
                ("N_DIM", h_dim),
                ("ROWS_PER_TG", rpt_post),
                ("M_ROWS", rows_out),
            ],
            grid=post_grid,
            threadgroup=post_tg,
            output_shapes=[(rows_out, h_dim)],
            output_dtypes=[out_dtype],
        )
        return out

    return mx.compile(run)


@lru_cache(maxsize=64)
def _compiled_moe_nax_grouped_fn(
    codebook_id: int,
    bits: int,
    act_id: int,
    beta: float,
    lbeta: float,
    num_experts: int,
    h_dim: int,
    i_dim: int,
    top_k: int,
    combine: bool,
):
    beta_s = scalar(beta)
    lbeta_s = scalar(lbeta)
    ht = h_dim // 16
    it = i_dim // 16
    off_grid_x = ((num_experts + 127) // 128) * 128

    def run(
        x2d,
        inds_flat,
        scores_flat,
        gate_trellis,
        gate_suh,
        gate_svh,
        up_trellis,
        up_suh,
        up_svh,
        down_trellis,
        down_suh,
        down_svh,
        vtab,
        dtab,
    ):
        tokens = x2d.shape[0]
        pairs = inds_flat.size
        out_dtype = mx.result_type(x2d.dtype, scores_flat.dtype) if combine else x2d.dtype

        order = mx.argsort(inds_flat).astype(mx.uint32)
        inv_order = mx.argsort(order).astype(mx.uint32)
        sorted_inds = inds_flat[order]

        (offsets,) = _expert_offsets_kernel()(
            inputs=[sorted_inds],
            template=[("M_PAIRS", pairs), ("NUM_EXPERTS", num_experts)],
            grid=(off_grid_x, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_experts,)],
            output_dtypes=[mx.int32],
        )
        bm, bn, wn = (64, 32, 1) if pairs > 16 * num_experts else (32, 64, 2)
        gu_n_blocks = (i_dim + bn - 1) // bn
        dn_n_blocks = (h_dim + bn - 1) // bn
        max_tiles = min(pairs, (pairs // bm) + min(pairs, num_experts))
        (sched,) = _tile_schedule_kernel()(
            inputs=[offsets],
            template=[
                ("NUM_EXPERTS", num_experts),
                ("M_PAIRS", pairs),
                ("BM", bm),
                ("MAX_TILES", max_tiles),
            ],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(max_tiles, 4)],
            output_dtypes=[mx.int32],
        )
        rpt_pre, pre_grid, pre_tg = _had_dispatch(h_dim // HAD_BLOCK, pairs)
        xh_gate, xh_up = _moe_pre_had_dual_sorted_kernel()(
            inputs=[x2d, order, sorted_inds, gate_suh, up_suh],
            template=[
                ("TOP_K", top_k),
                ("H", h_dim),
                ("ROWS_PER_TG", rpt_pre),
                ("M_ROWS", pairs),
            ],
            grid=pre_grid,
            threadgroup=pre_tg,
            output_shapes=[(pairs, h_dim), (pairs, h_dim)],
            output_dtypes=[mx.float16, mx.float16],
        )

        mm_tmpl = [
            ("CODEBOOK", codebook_id),
            ("BITS", bits),
            ("N_TILES", it),
            ("K_TILES", ht),
            ("BN", bn),
            ("WN", wn),
        ]
        (gate_rot,) = _nax_grouped_single_mm_kernel()(
            inputs=[xh_gate, sched, gate_trellis, vtab, dtab],
            template=mm_tmpl,
            grid=(gu_n_blocks * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(pairs, i_dim)],
            output_dtypes=[mx.float32],
        )
        (up_rot,) = _nax_grouped_single_mm_kernel()(
            inputs=[xh_up, sched, up_trellis, vtab, dtab],
            template=mm_tmpl,
            grid=(gu_n_blocks * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(pairs, i_dim)],
            output_dtypes=[mx.float32],
        )

        rpt_mid, mid_grid, mid_tg = _had_dispatch(i_dim // HAD_BLOCK, pairs)
        (h_rot,) = _moe_mid_act_had_kernel()(
            inputs=[gate_rot, up_rot, sorted_inds, gate_svh, up_svh, down_suh, beta_s, lbeta_s],
            template=[
                ("ACT", act_id),
                ("I_DIM", i_dim),
                ("ROWS_PER_TG", rpt_mid),
                ("M_ROWS", pairs),
            ],
            grid=mid_grid,
            threadgroup=mid_tg,
            output_shapes=[(pairs, i_dim)],
            output_dtypes=[mx.float16],
        )

        (y_rot_sorted,) = _nax_grouped_single_mm_kernel()(
            inputs=[h_rot, sched, down_trellis, vtab, dtab],
            template=[
                ("CODEBOOK", codebook_id),
                ("BITS", bits),
                ("N_TILES", ht),
                ("K_TILES", it),
                ("BN", bn),
                ("WN", wn),
            ],
            grid=(dn_n_blocks * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(pairs, h_dim)],
            output_dtypes=[mx.float32],
        )

        rows_out = tokens if combine else pairs
        rpt_post, post_grid, post_tg = _had_dispatch(h_dim // HAD_BLOCK, rows_out)
        (out,) = _post_had_combine_sorted_kernel()(
            inputs=[y_rot_sorted, inv_order, inds_flat, scores_flat, down_svh],
            template=[
                ("OUT_T", out_dtype),
                ("COMBINE", combine),
                ("SORTED", True),
                ("INDEXED", True),
                ("TOP_K", top_k),
                ("N_DIM", h_dim),
                ("ROWS_PER_TG", rpt_post),
                ("M_ROWS", rows_out),
            ],
            grid=post_grid,
            threadgroup=post_tg,
            output_shapes=[(rows_out, h_dim)],
            output_dtypes=[out_dtype],
        )
        return out

    return mx.compile(run)


def _moe_metal_eligible(switch_glu, x: mx.array, indices: mx.array) -> bool:
    if not _metal_gpu_active() or switch_glu.training:
        return False
    if x.dtype not in (mx.bfloat16, mx.float16):
        return False
    act_id = getattr(switch_glu.activation, "metal_act", None)
    if act_id not in (0, 1, 2):
        return False
    gp, up, dp = switch_glu.gate_proj, switch_glu.up_proj, switch_glu.down_proj
    if any("bias" in p for p in (gp, up, dp)):
        return False
    bits = gp.bits
    if bits not in (2, 3, 4) or up.bits != bits or dp.bits != bits:
        return False
    cb = gp.codebook
    if up.codebook != cb or dp.codebook != cb:
        return False
    h_dim = x.shape[-1]
    i_dim = gp.output_dims
    return (
        indices.shape[:-1] == x.shape[:-1]
        and h_dim % HAD_BLOCK == 0
        and i_dim % HAD_BLOCK == 0
    )


def _can_use_nax_grouped_moe(switch_glu, x: mx.array, indices: mx.array) -> bool:
    if not _nax_tensor_ops_active() or not _moe_metal_eligible(switch_glu, x, indices):
        return False
    h_dim = x.shape[-1]
    tokens = x.size // h_dim
    pairs = indices.size
    num_experts = switch_glu.gate_proj.num_experts
    return tokens >= 2 and (tokens > 16 or pairs >= 2 * num_experts)


def _can_use_grouped_gemv_moe(switch_glu, x: mx.array, indices: mx.array, max_tokens: int = 16) -> bool:
    if not _moe_metal_eligible(switch_glu, x, indices):
        return False
    h_dim = x.shape[-1]
    tokens = x.size // h_dim
    pairs = indices.size
    num_experts = switch_glu.gate_proj.num_experts
    if _nax_tensor_ops_active():
        return 2 <= tokens <= max_tokens and pairs < 2 * num_experts
    return 2 <= tokens <= max_tokens


def _can_use_fused_moe(switch_glu, x: mx.array, indices: mx.array) -> bool:
    if not _moe_metal_eligible(switch_glu, x, indices):
        return False
    h_dim = x.shape[-1]
    tokens = x.size // h_dim
    return tokens == 1


def exl3_switch_glu_forward(switch_glu, x: mx.array, indices: mx.array) -> mx.array:
    """EXL3SwitchGLU forward returning ``(..., top_k, hidden_dims)``."""
    if _can_use_nax_grouped_moe(switch_glu, x, indices):
        gp, up, dp = switch_glu.gate_proj, switch_glu.up_proj, switch_glu.down_proj
        act_mod = switch_glu.activation
        beta = float(getattr(act_mod, "beta", 1.0) or 1.0)
        lbeta_raw = getattr(act_mod, "linear_beta", None)
        lbeta = float(lbeta_raw) if lbeta_raw is not None else 0.0
        cb = gp.codebook
        cb_id = CODEBOOK_IDS[cb]
        vtab = lut_e4m3_value_table_u8()
        dtab = direct_table_f16(cb, gp.bits) if cb != LUT_E4M3 else lut_e4m3_value_table_f16()
        h_dim = x.shape[-1]
        i_dim = gp.output_dims
        top_k = indices.shape[-1]
        fn = _compiled_moe_nax_grouped_fn(
            cb_id,
            gp.bits,
            act_mod.metal_act,
            beta,
            lbeta,
            gp.num_experts,
            h_dim,
            i_dim,
            top_k,
            False,
        )
        out = fn(
            x.reshape(-1, h_dim),
            indices.reshape(-1).astype(mx.uint32),
            _dummy_f32(),
            gp.trellis,
            gp.suh,
            gp.svh,
            up.trellis,
            up.suh,
            up.svh,
            dp.trellis,
            dp.suh,
            dp.svh,
            vtab,
            dtab,
        )
        return out.reshape(*indices.shape, h_dim)

    if _can_use_grouped_gemv_moe(switch_glu, x, indices):
        gp, up, dp = switch_glu.gate_proj, switch_glu.up_proj, switch_glu.down_proj
        act_mod = switch_glu.activation
        beta = float(getattr(act_mod, "beta", 1.0) or 1.0)
        lbeta_raw = getattr(act_mod, "linear_beta", None)
        lbeta = float(lbeta_raw) if lbeta_raw is not None else 0.0
        dtab, e4m3_u8 = _gemv_direct_table(gp.codebook, gp.bits)
        h_dim = x.shape[-1]
        i_dim = gp.output_dims
        top_k = indices.shape[-1]
        fn = _compiled_moe_grouped_gemv_fn(
            e4m3_u8,
            gp.bits,
            act_mod.metal_act,
            beta,
            lbeta,
            gp.num_experts,
            h_dim,
            i_dim,
            top_k,
            False,
            _nax_tensor_ops_active(),
        )
        out = fn(
            x.reshape(-1, h_dim),
            indices.reshape(-1).astype(mx.uint32),
            _dummy_f32(),
            gp.trellis,
            gp.suh,
            gp.svh,
            up.trellis,
            up.suh,
            up.svh,
            dp.trellis,
            dp.suh,
            dp.svh,
            dtab,
        )
        return out.reshape(*indices.shape, h_dim)

    if _can_use_fused_moe(switch_glu, x, indices):
        gp, up, dp = switch_glu.gate_proj, switch_glu.up_proj, switch_glu.down_proj
        act_mod = switch_glu.activation
        beta = float(getattr(act_mod, "beta", 1.0) or 1.0)
        lbeta_raw = getattr(act_mod, "linear_beta", None)
        lbeta = float(lbeta_raw) if lbeta_raw is not None else 0.0
        dtab, e4m3_u8 = _gemv_direct_table(gp.codebook, gp.bits)
        h_dim = x.shape[-1]
        i_dim = gp.output_dims
        top_k = indices.shape[-1]
        fn = _compiled_moe_fused_fn(
            e4m3_u8, gp.bits, act_mod.metal_act, beta, lbeta, h_dim, i_dim, top_k, False
        )
        out = fn(
            x.reshape(-1, h_dim),
            indices.reshape(-1).astype(mx.uint32),
            _dummy_f32(),
            gp.trellis,
            gp.suh,
            gp.svh,
            up.trellis,
            up.suh,
            up.svh,
            dp.trellis,
            dp.suh,
            dp.svh,
            dtab,
        )
        return out.reshape(*indices.shape, h_dim)

    return switch_glu._fallback_forward(x, indices)


def exl3_switch_glu_combine(
    switch_glu, x: mx.array, indices: mx.array, scores: mx.array
) -> mx.array:
    """EXL3SwitchGLU fused weighted sum returning ``(..., hidden_dims)``."""
    if _can_use_nax_grouped_moe(switch_glu, x, indices):
        gp, up, dp = switch_glu.gate_proj, switch_glu.up_proj, switch_glu.down_proj
        act_mod = switch_glu.activation
        beta = float(getattr(act_mod, "beta", 1.0) or 1.0)
        lbeta_raw = getattr(act_mod, "linear_beta", None)
        lbeta = float(lbeta_raw) if lbeta_raw is not None else 0.0
        cb = gp.codebook
        cb_id = CODEBOOK_IDS[cb]
        vtab = lut_e4m3_value_table_u8()
        dtab = direct_table_f16(cb, gp.bits) if cb != LUT_E4M3 else lut_e4m3_value_table_f16()
        h_dim = x.shape[-1]
        i_dim = gp.output_dims
        top_k = indices.shape[-1]
        fn = _compiled_moe_nax_grouped_fn(
            cb_id,
            gp.bits,
            act_mod.metal_act,
            beta,
            lbeta,
            gp.num_experts,
            h_dim,
            i_dim,
            top_k,
            True,
        )
        out = fn(
            x.reshape(-1, h_dim),
            indices.reshape(-1).astype(mx.uint32),
            scores.reshape(-1),
            gp.trellis,
            gp.suh,
            gp.svh,
            up.trellis,
            up.suh,
            up.svh,
            dp.trellis,
            dp.suh,
            dp.svh,
            vtab,
            dtab,
        )
        return out.reshape(*x.shape)

    if _can_use_grouped_gemv_moe(switch_glu, x, indices):
        gp, up, dp = switch_glu.gate_proj, switch_glu.up_proj, switch_glu.down_proj
        act_mod = switch_glu.activation
        beta = float(getattr(act_mod, "beta", 1.0) or 1.0)
        lbeta_raw = getattr(act_mod, "linear_beta", None)
        lbeta = float(lbeta_raw) if lbeta_raw is not None else 0.0
        dtab, e4m3_u8 = _gemv_direct_table(gp.codebook, gp.bits)
        h_dim = x.shape[-1]
        i_dim = gp.output_dims
        top_k = indices.shape[-1]
        fn = _compiled_moe_grouped_gemv_fn(
            e4m3_u8,
            gp.bits,
            act_mod.metal_act,
            beta,
            lbeta,
            gp.num_experts,
            h_dim,
            i_dim,
            top_k,
            True,
            _nax_tensor_ops_active(),
        )
        out = fn(
            x.reshape(-1, h_dim),
            indices.reshape(-1).astype(mx.uint32),
            scores.reshape(-1),
            gp.trellis,
            gp.suh,
            gp.svh,
            up.trellis,
            up.suh,
            up.svh,
            dp.trellis,
            dp.suh,
            dp.svh,
            dtab,
        )
        return out.reshape(*x.shape)

    if _can_use_fused_moe(switch_glu, x, indices):
        gp, up, dp = switch_glu.gate_proj, switch_glu.up_proj, switch_glu.down_proj
        act_mod = switch_glu.activation
        beta = float(getattr(act_mod, "beta", 1.0) or 1.0)
        lbeta_raw = getattr(act_mod, "linear_beta", None)
        lbeta = float(lbeta_raw) if lbeta_raw is not None else 0.0
        dtab, e4m3_u8 = _gemv_direct_table(gp.codebook, gp.bits)
        h_dim = x.shape[-1]
        i_dim = gp.output_dims
        top_k = indices.shape[-1]
        fn = _compiled_moe_fused_fn(
            e4m3_u8, gp.bits, act_mod.metal_act, beta, lbeta, h_dim, i_dim, top_k, True
        )
        out = fn(
            x.reshape(-1, h_dim),
            indices.reshape(-1).astype(mx.uint32),
            scores.reshape(-1),
            gp.trellis,
            gp.suh,
            gp.svh,
            up.trellis,
            up.suh,
            up.svh,
            dp.trellis,
            dp.suh,
            dp.svh,
            dtab,
        )
        return out.reshape(*x.shape)

    return (switch_glu._fallback_forward(x, indices) * scores[..., None]).sum(axis=-2)
