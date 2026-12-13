# Copyright © 2026 Apple Inc.

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors.numpy import save_file

from mlx_lm.kernels.exl3 import (
    LUT_E4M3,
    MCG,
    MUL1,
    _reconstruct_rotated_mlx,
    direct_table_e4m3_u8,
    direct_table_f16,
    exl3_reconstruct_rotated,
    exl3_reconstruct_selected_experts,
    hadamard_128,
    tile_position_map_np,
)
from mlx_lm.layers.common import SwiGLU
from mlx_lm.layers.exl3 import (
    EXL3Linear,
    EXL3SwitchGLU,
    EXL3SwitchLinear,
    plan_exl3_extent,
    read_exl3_layer_tensors,
    read_exl3_manifest,
)
from mlx_lm.models.kimi_k3.layers import SiTU
from mlx_lm.utils import compute_bits_per_weight, load_model


def _pack_native_tiles_np(edges: np.ndarray, bits: int = 2) -> np.ndarray:
    """Pack [W, 256] uint8 edge symbols -> [W, 16*bits] int16 native tiles."""
    vals = edges.astype(np.uint64) & ((1 << bits) - 1)
    spans = vals.reshape(-1, 16, 16)
    sym_shifts = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    bitstream = ((spans[..., None] >> sym_shifts) & 1).reshape(-1, 16, bits * 16)
    word_shifts = np.arange(15, -1, -1, dtype=np.uint64)
    words = ((bitstream.reshape(-1, 16, bits, 16) << word_shifts).sum(axis=-1)).astype(
        np.uint16
    )
    flat = words.reshape(-1, 16 * bits)
    flipped = np.ascontiguousarray(
        flat.reshape(-1, 8 * bits, 2)[:, :, ::-1].reshape(-1, 16 * bits)
    )
    return flipped.view(np.int16)


def _float32_to_e4m3_u8_np(arr: np.ndarray) -> np.ndarray:
    """Encode small finite float32 values into float8_e4m3fn bytes via MLX."""
    return np.asarray(mx.to_fp8(mx.array(arr.astype(np.float32))))


def _write_exl3_layer_sidecar(
    root: Path,
    layer_idx: int,
    num_experts: int,
    hidden: int,
    intermediate: int,
    rng: np.random.Generator,
    bits: int = 2,
) -> dict:
    slots = intermediate // 32
    ht = hidden // 16
    it = intermediate // 16
    wpt = 16 * bits

    gate_edges = rng.integers(0, 1 << bits, size=(num_experts * it * ht, 256), dtype=np.uint8)
    up_edges = rng.integers(0, 1 << bits, size=(num_experts * it * ht, 256), dtype=np.uint8)
    down_edges = rng.integers(0, 1 << bits, size=(num_experts * ht * it, 256), dtype=np.uint8)

    gate_t = _pack_native_tiles_np(gate_edges, bits).reshape(num_experts, it, ht, wpt)
    up_t = _pack_native_tiles_np(up_edges, bits).reshape(num_experts, it, ht, wpt)
    down_t = _pack_native_tiles_np(down_edges, bits).reshape(num_experts, ht, it, wpt)

    gate_suh = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(num_experts, hidden))
    up_suh = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(num_experts, hidden))
    down_svh = (rng.uniform(0.02, 0.08, size=(num_experts, hidden))).astype(np.float16)
    rotations = (rng.uniform(0.02, 0.08, size=(slots, num_experts, 3, 32))).astype(np.float16)

    per_expert_bytes = 3 * 2 * ht * wpt * 2
    stride = ((num_experts * per_expert_bytes + 4095) // 4096) * 4096
    codes = np.zeros((slots, stride), dtype=np.uint8)
    for s in range(slots):
        cur = 0
        for e in range(num_experts):
            for mat, arr in ((0, gate_t), (1, up_t), (2, down_t)):
                for p in range(2):
                    plane = arr[e, 2 * s + p] if mat < 2 else arr[e, :, 2 * s + p]
                    raw = np.ascontiguousarray(plane).view(np.uint8).reshape(-1)
                    codes[s, cur : cur + raw.size] = raw
                    cur += raw.size

    fname = f"exl3-layer-{layer_idx:05d}.safetensors"
    save_file(
        {
            "codes": codes,
            "rotations": rotations,
            "gate_suh": gate_suh,
            "up_suh": up_suh,
            "down_svh": down_svh,
        },
        str(root / fname),
        metadata={
            "schema": "exl3-v1",
            "codebook": "lut_e4m3",
            "layer": str(layer_idx),
            "num_experts": str(num_experts),
            "hidden_size": str(hidden),
            "intermediate_size": str(intermediate),
            "slot_channels": "32",
        },
    )
    return {"file": fname, "sha256": "0" * 64}


class _FakeGroup:
    def __init__(self, rank: int, world: int):
        self._rank = rank
        self._world = world

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._world


class TestEXL3(unittest.TestCase):
    def test_reconstruct_rotated_parity_across_rates_and_codebooks(self):
        rng = np.random.default_rng(0)
        for codebook in (LUT_E4M3, MCG, MUL1):
            rates = (2, 3, 4) if codebook == LUT_E4M3 else (2, 4)
            for bits in rates:
                edges = rng.integers(0, 1 << bits, size=(3 * 8 * 8, 256), dtype=np.uint8)
                packed = mx.array(_pack_native_tiles_np(edges, bits).reshape(3, 8, 8, 16 * bits))
                ref = _reconstruct_rotated_mlx(
                    packed, bits=bits, codebook=codebook, out_dtype=mx.float16
                )
                got = exl3_reconstruct_rotated(
                    packed, bits=bits, codebook=codebook, out_dtype=mx.float16
                )
                mx.eval(ref, got)
                diff = float(mx.max(mx.abs(ref - got)).item())
                self.assertEqual(diff, 0.0, f"Mismatch for {codebook} bits={bits}: {diff}")

                sel = mx.array([2, 0], dtype=mx.uint32)
                got_sel = exl3_reconstruct_selected_experts(
                    packed, sel, bits=bits, codebook=codebook, out_dtype=mx.float16
                )
                mx.eval(got_sel)
                self.assertEqual(float(mx.max(mx.abs(ref[sel] - got_sel)).item()), 0.0)

    def test_exl3_linear_and_switch_glu_decode_verify_prefill_parity(self):
        mx.random.seed(42)
        for bits in (2, 3, 4):
            u8_tab = np.asarray(direct_table_e4m3_u8(bits)).astype(np.uint16)
            f16_bits = ((u8_tab & 0x80) << 8) | ((u8_tab & 0x7F) << 7)
            recon = f16_bits.view(np.float16).astype(np.float32) * np.float32(256.0)
            ref_tab = np.asarray(direct_table_f16(LUT_E4M3, bits)).astype(np.float32)
            self.assertTrue(np.array_equal(recon, ref_tab))

        rng = np.random.default_rng(42)
        lin = EXL3Linear(256, 128, bits=2, codebook=LUT_E4M3, bias=True)
        lin.trellis = mx.array(
            _pack_native_tiles_np(rng.integers(0, 4, size=(8 * 16, 256), dtype=np.uint8), 2).reshape(
                8, 16, 32
            )
        )
        lin.suh = mx.array(rng.choice([-1.0, 1.0], size=(256,)).astype(np.float16))
        lin.svh = mx.array(rng.uniform(0.05, 0.15, size=(128,)).astype(np.float16))
        lin.bias = mx.array(rng.normal(0, 0.02, size=(128,)).astype(np.float16))

        # Compare M=1 / M=8 GEMV and M=32 / M=96 NAX prefill against exact pure-MLX reconstruction.
        # At |y| in [8, 16), 1 float16 ULP is 2^-7 = 0.0078125 (< 1e-2) and 1 bfloat16 ULP is 2^-4..2^-5 (< 4e-2).
        x96_f16 = mx.random.normal((1, 96, 256)).astype(mx.float16)
        w_lin_ref = _reconstruct_rotated_mlx(
            lin.trellis, bits=2, codebook=LUT_E4M3, out_dtype=mx.float16
        )
        xh_ref = hadamard_128(x96_f16.astype(mx.float32) * lin.suh.astype(mx.float32)).astype(
            mx.float16
        )
        y96_ref_f16 = (
            hadamard_128((xh_ref @ w_lin_ref.T).astype(mx.float32)) * lin.svh.astype(mx.float32)
            + lin.bias.astype(mx.float32)
        ).astype(mx.float16)

        y96_f16 = lin(x96_f16)
        y32_f16 = lin(x96_f16[:, :32, :])
        y1_f16 = lin(x96_f16[:, :1, :])
        y8_f16 = lin(x96_f16[:, :8, :])
        mx.eval(y96_ref_f16, y96_f16, y32_f16, y1_f16, y8_f16)
        self.assertLess(float(mx.max(mx.abs(y96_ref_f16 - y96_f16)).item()), 1e-2)
        self.assertLess(float(mx.max(mx.abs(y96_ref_f16[:, :32, :] - y32_f16)).item()), 1e-2)
        self.assertLess(float(mx.max(mx.abs(y96_ref_f16[:, :1, :] - y1_f16)).item()), 1e-2)
        self.assertLess(float(mx.max(mx.abs(y96_ref_f16[:, :8, :] - y8_f16)).item()), 1e-2)

        x32 = x96_f16[:, :32, :].astype(mx.bfloat16)
        y32 = lin(x32)
        y1 = lin(x32[:, :1, :])
        y8 = lin(x32[:, :8, :])
        mx.eval(y32, y1, y8)
        self.assertLess(float(mx.max(mx.abs(y32[:, :1, :] - y1)).item()), 4e-2)
        self.assertLess(float(mx.max(mx.abs(y32[:, :8, :] - y8)).item()), 4e-2)

        def _pure_ref_combine(glu_mod, x_in, inds_in, sc_in):
            wg = _reconstruct_rotated_mlx(
                glu_mod.gate_proj.trellis, bits=2, codebook=LUT_E4M3, out_dtype=mx.float32
            )
            wu = _reconstruct_rotated_mlx(
                glu_mod.up_proj.trellis, bits=2, codebook=LUT_E4M3, out_dtype=mx.float32
            )
            wd = _reconstruct_rotated_mlx(
                glu_mod.down_proj.trellis, bits=2, codebook=LUT_E4M3, out_dtype=mx.float32
            )
            t_len = x_in.shape[1]
            tk = inds_in.shape[2]
            xf = x_in.reshape(t_len, 1, 256).astype(mx.float32)
            idx_f = inds_in.reshape(-1)
            xg = hadamard_128(mx.broadcast_to(xf, (t_len, tk, 256)).reshape(-1, 256) * glu_mod.gate_proj.suh[idx_f].astype(mx.float32))
            xu = hadamard_128(mx.broadcast_to(xf, (t_len, tk, 256)).reshape(-1, 256) * glu_mod.up_proj.suh[idx_f].astype(mx.float32))
            gr = mx.gather_mm(xg[:, None, :], wg.swapaxes(-1, -2), rhs_indices=idx_f).squeeze(1)
            ur = mx.gather_mm(xu[:, None, :], wu.swapaxes(-1, -2), rhs_indices=idx_f).squeeze(1)
            g_val = hadamard_128(gr) * glu_mod.gate_proj.svh[idx_f].astype(mx.float32)
            u_val = hadamard_128(ur) * glu_mod.up_proj.svh[idx_f].astype(mx.float32)
            mid = glu_mod.activation(u_val, g_val)
            hr = hadamard_128(mid * glu_mod.down_proj.suh[idx_f].astype(mx.float32))
            yr = mx.gather_mm(hr[:, None, :], wd.swapaxes(-1, -2), rhs_indices=idx_f).squeeze(1)
            y_slot = (hadamard_128(yr) * glu_mod.down_proj.svh[idx_f].astype(mx.float32)).reshape(
                1, t_len, tk, 256
            )
            return (y_slot * sc_in.astype(mx.float32)[..., None]).sum(axis=-2).astype(x_in.dtype)

        for act in (SwiGLU(), SiTU(4.0, 25.0)):
            glu = EXL3SwitchGLU(256, 256, 12, activation=act, bits=2, codebook=LUT_E4M3)
            for proj in (glu.gate_proj, glu.up_proj, glu.down_proj):
                nt, kt = proj.output_dims // 16, proj.input_dims // 16
                proj.trellis = mx.array(
                    _pack_native_tiles_np(
                        rng.integers(0, 4, size=(12 * nt * kt, 256), dtype=np.uint8), 2
                    ).reshape(12, nt, kt, 32)
                )
                proj.suh = mx.array(rng.choice([-1.0, 1.0], size=(12, proj.input_dims)).astype(np.float16))
                proj.svh = mx.array(
                    rng.uniform(0.03, 0.09, size=(12, proj.output_dims)).astype(np.float16)
                )

            # T=128 with top_k=10 -> M_pairs=1280 > 1024 exercises BM=32 NAX grouped prefill;
            # T=8 / T=24 -> M_pairs=80 / 240 <= 1024 exercises BM=16 NAX grouped verify;
            # T=1 exercises 4-way Split-K GEMV decode.
            x_pf_f16 = mx.random.normal((1, 128, 256)).astype(mx.float16)
            inds_pf = mx.array(rng.integers(0, 12, size=(1, 128, 10)), dtype=mx.uint32)
            sc_pf_f16 = mx.softmax(mx.random.normal((1, 128, 10)), axis=-1).astype(mx.float16)

            ref_f16 = _pure_ref_combine(glu, x_pf_f16, inds_pf, sc_pf_f16)
            got1_f16 = glu.combine(x_pf_f16[:, :1], inds_pf[:, :1], sc_pf_f16[:, :1])
            got8_f16 = glu.combine(x_pf_f16[:, :8], inds_pf[:, :8], sc_pf_f16[:, :8])
            got24_f16 = glu.combine(x_pf_f16[:, :24], inds_pf[:, :24], sc_pf_f16[:, :24])
            got128_f16 = glu.combine(x_pf_f16, inds_pf, sc_pf_f16)
            fb24_f16 = (
                glu._fallback_forward(x_pf_f16[:, :24], inds_pf[:, :24])
                * sc_pf_f16[:, :24, :, None]
            ).sum(axis=-2)
            mx.eval(ref_f16, got1_f16, got8_f16, got24_f16, got128_f16, fb24_f16)

            self.assertLess(float(mx.max(mx.abs(ref_f16[:, :1] - got1_f16)).item()), 1e-2)
            self.assertLess(float(mx.max(mx.abs(ref_f16[:, :8] - got8_f16)).item()), 1e-2)
            self.assertLess(float(mx.max(mx.abs(ref_f16[:, :24] - got24_f16)).item()), 1e-2)
            self.assertLess(float(mx.max(mx.abs(ref_f16 - got128_f16)).item()), 1e-2)
            self.assertLess(float(mx.max(mx.abs(ref_f16[:, :24] - fb24_f16)).item()), 1e-2)

            # Sparse-expert verify regime (pairs < 2 * num_experts, 2 <= T <= 16 -> BM=4 grouped dtab GEMV)
            glu_sp = EXL3SwitchGLU(256, 256, 64, activation=act, bits=2, codebook=LUT_E4M3)
            for proj in (glu_sp.gate_proj, glu_sp.up_proj, glu_sp.down_proj):
                nt, kt = proj.output_dims // 16, proj.input_dims // 16
                proj.trellis = mx.array(
                    _pack_native_tiles_np(
                        rng.integers(0, 4, size=(64 * nt * kt, 256), dtype=np.uint8), 2
                    ).reshape(64, nt, kt, 32)
                )
                proj.suh = mx.array(rng.choice([-1.0, 1.0], size=(64, proj.input_dims)).astype(np.float16))
                proj.svh = mx.array(
                    rng.uniform(0.03, 0.09, size=(64, proj.output_dims)).astype(np.float16)
                )
            inds_sp8 = mx.array(rng.integers(0, 20, size=(1, 8, 8)), dtype=mx.uint32)
            sc_sp8_f16 = mx.softmax(mx.random.normal((1, 8, 8)), axis=-1).astype(mx.float16)
            ref_sp8 = _pure_ref_combine(glu_sp, x_pf_f16[:, :8], inds_sp8, sc_sp8_f16)
            got_sp8 = glu_sp.combine(x_pf_f16[:, :8], inds_sp8, sc_sp8_f16)
            fw_sp8 = glu_sp(x_pf_f16[:, :8], inds_sp8)
            mx.eval(ref_sp8, got_sp8, fw_sp8)
            self.assertLess(float(mx.max(mx.abs(ref_sp8 - got_sp8)).item()), 1e-2)
            self.assertLess(
                float(mx.max(mx.abs(ref_sp8 - (fw_sp8 * sc_sp8_f16[..., None]).sum(axis=-2))).item()),
                1e-2,
            )

            x_pf = x_pf_f16.astype(mx.bfloat16)
            sc_pf = sc_pf_f16.astype(mx.bfloat16)
            ref_comb = _pure_ref_combine(glu, x_pf, inds_pf, sc_pf)
            got_1 = glu.combine(x_pf[:, :1], inds_pf[:, :1], sc_pf[:, :1])
            got_8 = glu.combine(x_pf[:, :8], inds_pf[:, :8], sc_pf[:, :8])
            got_128 = glu.combine(x_pf, inds_pf, sc_pf)
            mx.eval(ref_comb, got_1, got_8, got_128)
            # At SiTU output |y| in [8, 16), 1 bfloat16 ULP is 2^-4 = 0.0625 (< 8e-2).
            self.assertLess(float(mx.max(mx.abs(ref_comb[:, :1] - got_1)).item()), 8e-2)
            self.assertLess(float(mx.max(mx.abs(ref_comb[:, :8] - got_8)).item()), 8e-2)
            self.assertLess(float(mx.max(mx.abs(ref_comb - got_128)).item()), 8e-2)

        # Also exercise BITS in (2, 3, 4) and CODEBOOK in (LUT_E4M3, MCG, MUL1) across
        # both Register-Direct M5 NAX BM=8 verify (T=8, E=64) and 13 KiB NAX prefill (T=128, E=4 -> BM=64 BN=32).
        for cb in (LUT_E4M3, MCG, MUL1):
            rates = (2, 3, 4) if cb == LUT_E4M3 else (2, 4)
            for b in rates:
                for n_exp, t_len in ((64, 8), (4, 128)):
                    glu_m = EXL3SwitchGLU(
                        256, 128, n_exp, activation=SiTU(4.0, 25.0), bits=b, codebook=cb
                    )
                    for proj in (glu_m.gate_proj, glu_m.up_proj, glu_m.down_proj):
                        nt, kt = proj.output_dims // 16, proj.input_dims // 16
                        proj.trellis = mx.array(
                            _pack_native_tiles_np(
                                rng.integers(0, 1 << b, size=(n_exp * nt * kt, 256), dtype=np.uint8),
                                b,
                            ).reshape(n_exp, nt, kt, 16 * b)
                        )
                        proj.suh = mx.array(
                            rng.choice([-1.0, 1.0], size=(n_exp, proj.input_dims)).astype(np.float16)
                        )
                        proj.svh = mx.array(
                            rng.uniform(0.03, 0.09, size=(n_exp, proj.output_dims)).astype(np.float16)
                        )
                    xm = mx.random.normal((1, t_len, 256)).astype(mx.float16)
                    im = mx.array(rng.integers(0, n_exp, size=(1, t_len, 4)), dtype=mx.uint32)
                    sm = mx.softmax(mx.random.normal((1, t_len, 4)), axis=-1).astype(mx.float16)
                    got_m = glu_m.combine(xm, im, sm)
                    fb_m = (glu_m._fallback_forward(xm, im) * sm[..., None]).sum(axis=-2)
                    mx.eval(got_m, fb_m)
                    self.assertLess(
                        float(mx.max(mx.abs(got_m - fb_m)).item()),
                        2e-2,
                        f"Mismatch for codebook={cb} bits={b} E={n_exp} T={t_len}",
                    )

    def test_exl3_v1_checkpoint_load_and_tp2_slot_sharding_parity(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Build synthetic KimiK3 checkpoint with layer 0 dense, layer 1 EXL3 MoE,
            # and per-tensor FP8 dense MLP (`scope="mlp_only"`, matching kimi-k3-exl3-fp8m!)
            cfg = {
                "model_type": "kimi_k3",
                "quantization_config": {
                    "quant_method": "exl3",
                    "producer": {"name": "modelopt", "version": "wimshurst-exl3-v1"},
                    "exl3": {"manifest": "exl3-manifest.json", "codec": "EXL3_K2_LUT_E4M3"},
                    "dense_fp8": {"scheme": "per_tensor_e4m3", "scope": "mlp_only"},
                },
                "text_config": {
                    "model_type": "kimi_linear",
                    "vocab_size": 256,
                    "hidden_size": 256,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "intermediate_size": 256,
                    "rms_norm_eps": 1e-5,
                    "max_position_embeddings": 1024,
                    "hidden_act": "situ",
                    "activation_situ_beta": 4.0,
                    "activation_situ_linear_beta": 25.0,
                    "attn_res_block_size": 2,
                    "q_lora_rank": 128,
                    "kv_lora_rank": 128,
                    "qk_nope_head_dim": 32,
                    "qk_rope_head_dim": 16,
                    "v_head_dim": 32,
                    "mla_use_nope": True,
                    "mla_use_output_gate": True,
                    "num_experts": 4,
                    "num_experts_per_token": 2,
                    "num_shared_experts": 1,
                    "moe_intermediate_size": 256,
                    "moe_router_activation_func": "sigmoid",
                    "moe_renormalize": True,
                    "routed_scaling_factor": 1.0,
                    "first_k_dense_replace": 1,
                    "moe_layer_freq": 1,
                    "use_grouped_topk": True,
                    "num_expert_group": 1,
                    "topk_group": 1,
                    "routed_expert_hidden_size": 256,
                    "latent_moe_use_norm": True,
                    "tie_word_embeddings": True,
                    "linear_attn_config": {
                        "kda_layers": [1],
                        "full_attn_layers": [2],
                        "num_heads": 4,
                        "head_dim": 64,
                        "short_conv_kernel_size": 4,
                        "use_full_rank_gate": False,
                        "gate_lower_bound": -5.0,
                    },
                },
            }
            (root / "config.json").write_text(json.dumps(cfg, indent=2))
            layer_info = _write_exl3_layer_sidecar(root, 1, 4, 256, 256, rng, bits=2)
            manifest_raw = {
                "kind": "exl3-manifest",
                "schema": "exl3-v1",
                "codebook": "lut_e4m3",
                "geometry": {
                    "num_experts": 4,
                    "hidden_size": 256,
                    "intermediate_size": 256,
                    "slot_channels": 32,
                    "num_slots": 8,
                    "moe_layer_indices": [1],
                },
                "rates": {"structure": "uniform", "bits": 2},
                "hadamard": {
                    "intermediate_hadamard": False,
                    "per_expert_input_rotations": True,
                },
                "layout": {
                    "row_alignment": 4096,
                    "extent_alignment_slots": 2,
                    "extent_barriers": [],
                },
                "layers": {"1": layer_info},
            }
            (root / "exl3-manifest.json").write_text(json.dumps(manifest_raw, indent=2))

            # Build matching main dense safetensors (with 1 FP8 dense MLP tensor >= 65536 elems)
            from mlx_lm.models.kimi_k3 import Model as K3Model, ModelArgs as K3Args

            tmpl = K3Model(K3Args.from_dict(cfg))
            mx.eval(tmpl.parameters())
            from mlx.utils import tree_flatten

            main_tensors = {}
            for k, v in tree_flatten(tmpl.parameters()):
                if ".switch_mlp." in k:
                    continue
                # Map internal mlx_lm KimiK3 key names to checkpoint names where needed
                ck = k
                if ck.startswith("model.language_model."):
                    ck = "language_model.model." + ck[len("model.language_model.") :]
                ck = ck.replace(".mlp.shared_experts.", ".block_sparse_moe.shared_experts.")
                ck = ck.replace(".mlp.routed_expert_", ".block_sparse_moe.routed_expert_")
                ck = ck.replace(".mlp.gate.", ".block_sparse_moe.gate.")
                ck = ck.replace(".mlp.e_score_correction_bias", ".block_sparse_moe.e_score_correction_bias")
                arr_np = np.asarray(v.astype(mx.float32))
                if (
                    ck.startswith("language_model.model.")
                    and ck.endswith(".weight")
                    and arr_np.ndim == 2
                    and arr_np.size >= 65536
                    and ".self_attn." not in ck
                    and "embed_tokens" not in ck
                    and "routed_expert_" not in ck
                    and "block_sparse_moe.gate" not in ck
                ):
                    scale = np.float32(max(float(np.max(np.abs(arr_np))) / 448.0, 1e-6))
                    main_tensors[ck] = _float32_to_e4m3_u8_np(arr_np / scale)
                    main_tensors[ck[: -len(".weight")] + ".weight_scale"] = np.array(
                        scale, dtype=np.float32
                    )
                else:
                    main_tensors[ck] = arr_np.astype(
                        np.float32
                        if ck.endswith(("A_log", "dt_bias", "e_score_correction_bias"))
                        else np.float16
                    )

            # Split embed_q + unembed_out back into kv_b_proj as in HF checkpoints
            ap = "language_model.model.layers.1.self_attn"
            eq = main_tensors.pop(f"{ap}.embed_q.weight")       # [4, 128, 32] -> swapaxes -> [4, 32, 128]
            uo = main_tensors.pop(f"{ap}.unembed_out.weight")   # [4, 32, 128]
            kv_b = np.concatenate([np.swapaxes(eq, -1, -2), uo], axis=1).reshape(4 * 64, 128)
            main_tensors[f"{ap}.kv_b_proj.weight"] = kv_b.astype(np.float16)

            save_file(main_tensors, str(root / "model-00001-of-00001.safetensors"))

            loaded, _ = load_model(root, strict=True)
            self.assertIsInstance(
                loaded.model.language_model.layers[1].mlp.switch_mlp, EXL3SwitchGLU
            )
            bpw = compute_bits_per_weight(loaded)
            self.assertGreater(bpw, 2.0)
            self.assertLess(bpw, 16.0)

            y_full = loaded(mx.array([[1, 2, 3, 4]], dtype=mx.int32))
            mx.eval(y_full)
            self.assertEqual(y_full.shape, (1, 4, 256))

            # Verify TP=2 direct slot loading (r0 + r1) matches TP=1 EXL3SwitchGLU output!
            manifest = read_exl3_manifest(root)
            glu_tp1 = loaded.model.language_model.layers[1].mlp.switch_mlp
            x_in = mx.random.normal((1, 5, 256)).astype(mx.bfloat16)
            inds = mx.array([[[0, 2], [1, 3], [2, 0], [3, 1], [0, 1]]], dtype=mx.uint32)
            sc = mx.full((1, 5, 2), 0.5, dtype=mx.bfloat16)
            ref_tp1 = glu_tp1.combine(x_in, inds, sc)
            mx.eval(ref_tp1)

            parts = []
            for rank in (0, 1):
                s0, cnt = plan_exl3_extent(8, 32, 2, rank)
                t_dict = read_exl3_layer_tensors(
                    root, manifest, 1, first_slot=s0, slot_count=cnt
                )
                glu_r = EXL3SwitchGLU(
                    256,
                    cnt * 32,
                    4,
                    activation=SiTU(4.0, 25.0),
                    bits=2,
                    codebook=LUT_E4M3,
                    pre_sharded_world=2,
                )
                glu_r.load_weights(list(t_dict.items()), strict=True)
                glu_r.shard(_FakeGroup(rank, 2))  # idempotent when pre_sharded_world == 2
                parts.append(glu_r.combine(x_in, inds, sc))
            sum_tp2 = parts[0] + parts[1]
            mx.eval(sum_tp2)
            self.assertLess(float(mx.max(mx.abs(ref_tp1 - sum_tp2)).item()), 2e-2)

            # Also verify pre-sliced sidecars (metadata first_slot=4, slot_count=4) match slicing [4:8]!
            from safetensors import safe_open

            full_sidecar = root / layer_info["file"]
            with safe_open(str(full_sidecar), framework="np", device="cpu") as f:
                orig_meta = dict(f.metadata() or {})
                sliced_tensors = {
                    "codes": f.get_slice("codes")[4:8],
                    "rotations": f.get_slice("rotations")[4:8],
                    "gate_suh": f.get_tensor("gate_suh"),
                    "up_suh": f.get_tensor("up_suh"),
                    "down_svh": f.get_tensor("down_svh"),
                }
            orig_meta["first_slot"] = "4"
            orig_meta["slot_count"] = "4"
            save_file(sliced_tensors, str(full_sidecar), metadata=orig_meta)
            t_presliced = read_exl3_layer_tensors(
                root, manifest, 1, first_slot=4, slot_count=4
            )
            glu_r1_pre = EXL3SwitchGLU(
                256, 128, 4, activation=SiTU(4.0, 25.0), bits=2, codebook=LUT_E4M3, pre_sharded_world=2
            )
            glu_r1_pre.load_weights(list(t_presliced.items()), strict=True)
            out_r1_pre = glu_r1_pre.combine(x_in, inds, sc)
            mx.eval(out_r1_pre)
            self.assertEqual(float(mx.max(mx.abs(parts[1] - out_r1_pre)).item()), 0.0)

    def test_glm_moe_dsa_dense_native_block_fp8_and_mtp_sidecar_load(self):
        """Mirror our sealed wimshurst/GLM-5.3-EXL3 layout (dense_native 128x128 FP8 + MTP layer)."""
        rng = np.random.default_rng(19)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "model_type": "glm_moe_dsa",
                "vocab_size": 256,
                "hidden_size": 256,
                "intermediate_size": 256,
                "moe_intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_nextn_predict_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "n_shared_experts": 1,
                "n_routed_experts": 4,
                "routed_scaling_factor": 2.5,
                "kv_lora_rank": 128,
                "q_lora_rank": 128,
                "qk_rope_head_dim": 16,
                "v_head_dim": 32,
                "qk_nope_head_dim": 32,
                "index_head_dim": 64,
                "index_n_heads": 4,
                "index_topk": 16,
                "indexer_rope_interleave": True,
                "indexer_types": ["full", "shared"],
                "topk_method": "noaux_tc",
                "scoring_func": "sigmoid",
                "norm_topk_prob": True,
                "n_group": 1,
                "topk_group": 1,
                "num_experts_per_tok": 2,
                "moe_layer_freq": 1,
                "first_k_dense_replace": 1,
                "max_position_embeddings": 1024,
                "rms_norm_eps": 1e-5,
                "attention_bias": False,
                "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
                "quantization_config": {
                    "quant_method": "exl3",
                    "producer": {"name": "modelopt", "version": "wimshurst-exl3-v1"},
                    "exl3": {"manifest": "exl3-manifest.json", "codec": "EXL3_K2_LUT_E4M3"},
                    "dense_native": True,
                    "dense_quantization_config": {
                        "quant_method": "fp8",
                        "fmt": "e4m3",
                        "activation_scheme": "dynamic",
                        "weight_block_size": [128, 128],
                    },
                },
            }
            (root / "config.json").write_text(json.dumps(cfg, indent=2))
            # Layer 1 is the active MoE layer; layer 2 is the MTP NextN sidecar (ignored cleanly).
            l1 = _write_exl3_layer_sidecar(root, 1, 4, 256, 256, rng, bits=2)
            l2 = _write_exl3_layer_sidecar(root, 2, 4, 256, 256, rng, bits=2)
            manifest_raw = {
                "kind": "exl3-manifest",
                "schema": "exl3-v1",
                "codebook": "lut_e4m3",
                "geometry": {
                    "num_experts": 4,
                    "hidden_size": 256,
                    "intermediate_size": 256,
                    "slot_channels": 32,
                    "num_slots": 8,
                    "moe_layer_indices": [1, 2],
                },
                "rates": {"structure": "uniform", "bits": 2},
                "hadamard": {
                    "intermediate_hadamard": False,
                    "per_expert_input_rotations": True,
                },
                "layout": {
                    "row_alignment": 4096,
                    "extent_alignment_slots": 2,
                    "extent_barriers": [],
                },
                "layers": {"1": l1, "2": l2},
            }
            (root / "exl3-manifest.json").write_text(json.dumps(manifest_raw, indent=2))

            from mlx.utils import tree_flatten
            from mlx_lm.models.glm_moe_dsa import Model as GlmModel, ModelArgs as GlmArgs

            tmpl = GlmModel(GlmArgs.from_dict(cfg))
            mx.eval(tmpl.parameters())
            main_tensors = {}
            for k, v in tree_flatten(tmpl.parameters()):
                if ".switch_mlp." in k:
                    continue
                arr_np = np.asarray(v.astype(mx.float32))
                if (
                    k.startswith("model.layers.")
                    and k.endswith(".weight")
                    and arr_np.ndim == 2
                    and arr_np.shape[0] >= 128
                    and arr_np.shape[1] >= 128
                    and ".mlp.gate." not in k
                ):
                    m, n = arr_np.shape
                    br, bc = (m + 127) // 128, (n + 127) // 128
                    scales = np.full((br, bc), 0.02, dtype=np.float32)
                    q = np.clip(arr_np / 0.02, -448.0, 448.0)
                    main_tensors[k] = _float32_to_e4m3_u8_np(q)
                    main_tensors[k + "_scale_inv"] = scales
                else:
                    main_tensors[k] = arr_np.astype(
                        np.float32 if "e_score_correction_bias" in k else np.float16
                    )

            for l_idx in (0, 1):
                ap = f"model.layers.{l_idx}.self_attn"
                eq = main_tensors.pop(f"{ap}.embed_q.weight")
                uo = main_tensors.pop(f"{ap}.unembed_out.weight")
                kv_b = np.concatenate([np.swapaxes(eq, -1, -2), uo], axis=1).reshape(4 * 64, 128)
                main_tensors[f"{ap}.kv_b_proj.weight"] = kv_b.astype(np.float16)

            # Include MTP NextN layer 2 dense tensors (block-FP8 + BF16) to verify sanitize drops them cleanly.
            main_tensors["model.layers.2.eh_proj.weight"] = np.zeros((256, 512), dtype=np.float16)
            main_tensors["model.layers.2.mlp.shared_experts.down_proj.weight"] = _float32_to_e4m3_u8_np(
                np.zeros((256, 256), dtype=np.float32)
            )
            main_tensors["model.layers.2.mlp.shared_experts.down_proj.weight_scale_inv"] = np.ones(
                (2, 2), dtype=np.float32
            )

            save_file(main_tensors, str(root / "model-00001-of-00001.safetensors"))

            loaded_tp1, _ = load_model(root, strict=True)
            self.assertIsInstance(loaded_tp1.model.layers[1].mlp.switch_mlp, EXL3SwitchGLU)
            toks = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
            y_tp1 = loaded_tp1(toks)
            mx.eval(y_tp1)
            self.assertEqual(y_tp1.shape, (1, 4, 256))

            # Also verify load_model(..., tensor_group=_FakeGroup(rank, 2)) pre-shards EXL3SwitchGLU slots!
            loaded_r0, _ = load_model(root, strict=True, tensor_group=_FakeGroup(0, 2))
            self.assertEqual(
                loaded_r0.model.layers[1].mlp.switch_mlp.gate_proj.output_dims, 128
            )

    def test_kimi_k3_fused_attn_res_norm_mix(self):
        """Verify fused pointer-direct AttnRes + RMSNorm matches reference across K=0..8."""
        import mlx.nn as nn
        from mlx_lm.models.kimi_k3.layers import ResidualBlocks, attn_res_mix, attn_res_norm_mix

        mx.random.seed(77)
        eps = 1e-5
        for D in (1024, 2048):
            norm = nn.RMSNorm(D, eps=eps)
            norm.weight = (mx.random.normal((D,)) * 0.1 + 1.0).astype(mx.bfloat16)
            w_eff = (mx.random.normal((D,)) * 0.05).astype(mx.float32)
            rb_fused = ResidualBlocks(eps)
            rb_ref = ResidualBlocks(eps)
            for k in range(9):
                x = (mx.random.normal((1, 5, D)) * 0.2).astype(mx.bfloat16)
                append_now = k < 8
                out_fused = attn_res_norm_mix(
                    rb_fused, x, w_eff, norm, eps, use_kernel=True, append_block=append_now
                )
                h_ref = attn_res_mix(rb_ref, x, w_eff, eps, use_kernel=False)
                if append_now:
                    rb_ref.append(x)
                out_ref = norm(h_ref)
                mx.eval(out_fused, out_ref)
                diff = float(
                    mx.max(mx.abs(out_fused.astype(mx.float32) - out_ref.astype(mx.float32))).item()
                )
                self.assertLess(diff, 7e-2, f"Mismatch at D={D}, K={k}: {diff}")
            self.assertEqual(rb_fused.raw.shape, (8, 1, 5, D))
            self.assertEqual(rb_fused.inv_rms.shape, (8, 1, 5))


if __name__ == "__main__":
    unittest.main()
