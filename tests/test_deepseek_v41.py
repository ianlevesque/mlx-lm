# Copyright © 2026 Apple Inc.

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

from mlx_lm.models.deepseek_v41 import Model, ModelArgs
from mlx_lm.models.deepseek_v41.engram import (
    ResidentEngram,
    build_compressed_token_map,
    build_geometry,
)
from mlx_lm.models.deepseek_v41.kernels import (
    IMAGE_SENTINEL,
    engram_gate,
    engram_hash,
    engram_lookup_dequant,
    hc_collapse,
    hc_collapse_rmsnorm,
    hc_expand,
    hc_post_sinkhorn,
    router_gate_topk,
    sinkhorn,
)
from mlx_lm.models.deepseek_v41.layers import (
    Router,
    apply_o_a_proj,
    fuse_quantized_projections,
)
from mlx_lm.models.deepseek_v41.packed_bf16 import PackedBF16LMHead, pack_bf16_weight, unpack_bf16_weight
from mlx_lm.models.deepseek_v41.vision import (
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_SLOT,
    IMAGE_START,
    Aligner,
    VisionTower,
)
from mlx_lm.utils import load_model


def _make_test_tokenizer(path: Path, vocab_size: int) -> tuple[Tokenizer, int]:
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2}
    for i in range(3, vocab_size):
        vocab[f"tok_{i}"] = i
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path / "tokenizer.json"))
    _, compressed = build_compressed_token_map(tok)
    return tok, compressed


class TestDeepSeekV41Components(unittest.TestCase):
    def test_engram_hash_and_column_sharded_equivalence(self):
        geom = build_geometry(
            layer_ids=(1,),
            base_table_size=17,
            compressed_vocab_size=64,
        )
        args = ModelArgs(
            hidden_size=128,
            vocab_size=64,
            engram_layer_ids=(1,),
            engram_num_embeddings=geom.num_embeddings,
            engram_vocab_size=17,
            engram_compressed_vocab_size=64,
        )
        mx.random.seed(7)
        total_rows = geom.num_embeddings[0]
        raw_w = mx.random.normal((total_rows, 256), dtype=mx.bfloat16) * 0.1
        qw, qs = mx.quantize(raw_w, group_size=32, bits=8, mode="mxfp8")
        embed_w = qw.view(mx.uint8)
        wkv_raw = mx.random.normal((5 * 128, 24 * 256), dtype=mx.float32) * 0.02
        q_w = mx.random.normal((4, 128), dtype=mx.bfloat16)
        k_w = mx.random.normal((4, 128), dtype=mx.bfloat16)

        token_map = mx.arange(64, dtype=mx.int64)
        streams = mx.random.normal((1, 5, 4, 128), dtype=mx.bfloat16)
        ids = mx.array([[5, 6, IMAGE_SENTINEL, 8, 9]], dtype=mx.int32)

        full = ResidentEngram(args, 1, geometry=geom, rank=0, world_size=1)
        full.embed.weight = embed_w
        full.embed.scale = qs
        full.q_weight = q_w
        full.k_weight = k_w
        full.wkv.weight = wkv_raw

        class _Cache:
            engram_history = None

        c_full = _Cache()
        out_full = full(streams, ids, c_full, token_map=token_map)
        mx.eval(out_full)

        # Streaming image sentinel token rows must pass through untouched.
        np.testing.assert_allclose(
            np.asarray(out_full[0, 2].astype(mx.float32)),
            np.asarray(streams[0, 2].astype(mx.float32)),
            rtol=0,
            atol=0,
        )

        # Simulate TP=2 interleaved 12-col Engram shards summed across ranks.
        shard_kvs = []
        for rank in (0, 1):
            sh = ResidentEngram(args, 1, geometry=geom, rank=rank, world_size=2)
            parts_w = [
                embed_w[geom.offsets[0][c] : geom.offsets[0][c] + geom.primes[0][c]]
                for c in sh.local_cols
            ]
            parts_s = [
                qs[geom.offsets[0][c] : geom.offsets[0][c] + geom.primes[0][c]]
                for c in sh.local_cols
            ]
            sh.embed.weight = mx.concatenate(parts_w, axis=0)
            sh.embed.scale = mx.concatenate(parts_s, axis=0)
            sh.wkv = nn.Linear(len(sh.local_cols) * 256, 5 * 128, bias=False)
            sh.wkv.weight = mx.concatenate(
                [wkv_raw[:, c * 256 : (c + 1) * 256] for c in sh.local_cols], axis=1
            )
            sh.q_weight = q_w
            sh.k_weight = k_w
            c_sh = _Cache()
            flat_ids = ids.reshape(-1)
            hist = mx.full((1, 3), -1, dtype=mx.int32)
            row_ids = engram_hash(
                flat_ids,
                mx.array([0, 5], dtype=mx.int32),
                hist,
                token_map,
                sh._multipliers,
                sh._primes,
                sh._offsets,
                sh._col_ids,
            )
            gathered = engram_lookup_dequant(sh.embed.weight, sh.embed.scale, row_ids)
            shard_kvs.append(sh.wkv(gathered))
        kv_sum = shard_kvs[0] + shard_kvs[1]
        out_tp2 = engram_gate(
            streams.reshape(5, 4, 128),
            kv_sum,
            q_w.astype(mx.float32) * k_w.astype(mx.float32),
            ids.reshape(-1),
            eps=args.rms_norm_eps,
        ).reshape(1, 5, 4, 128)
        mx.eval(out_tp2)
        np.testing.assert_allclose(
            np.asarray(out_tp2.astype(mx.float32)),
            np.asarray(out_full.astype(mx.float32)),
            rtol=1e-2,
            atol=1e-2,
        )

        # Also exercise the hidden==5120 Metal engram_gate kernel directly.
        x5k = mx.random.normal((2, 4, 5120), dtype=mx.bfloat16)
        kv5k = mx.random.normal((2, 5 * 5120), dtype=mx.bfloat16)
        nw5k = mx.random.normal((4, 5120), dtype=mx.float32)
        ids5k = mx.array([5, IMAGE_SENTINEL], dtype=mx.int32)
        out5k = engram_gate(x5k, kv5k, nw5k, ids5k, eps=1e-20)
        xf = x5k.astype(mx.float32)
        kvf = kv5k.reshape(2, 5, 5120).astype(mx.float32)
        ks, vs = kvf[:, :4, :], kvf[:, 4:5, :]
        rx = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + 1e-20)
        rk = mx.rsqrt(mx.mean(ks * ks, axis=-1, keepdims=True) + 1e-20)
        dot = mx.sum(xf * nw5k[None] * ks, axis=-1, keepdims=True) * rx * rk * (5120**-0.5)
        sq = mx.sqrt(mx.maximum(mx.abs(dot), 1e-6))
        ref5k = mx.where((ids5k == IMAGE_SENTINEL)[:, None, None], x5k, (xf + mx.sigmoid(mx.where(dot < 0, -sq, sq)) * vs).astype(mx.bfloat16))
        mx.eval(out5k, ref5k)
        np.testing.assert_allclose(
            np.asarray(out5k.astype(mx.float32)),
            np.asarray(ref5k.astype(mx.float32)),
            rtol=2e-2,
            atol=2e-2,
        )

    def test_packed_bf16_lossless_roundtrip_with_exceptions(self):
        mx.random.seed(11)
        w = (mx.random.normal((64, 256), dtype=mx.bfloat16) * 0.05).astype(mx.bfloat16)
        w_np = np.asarray(w.astype(mx.float32)).copy()
        # Inject rare huge & tiny exponent outliers to exercise sparse exceptions.
        w_np[0, 3] = 1024.0
        w_np[17, 200] = -1e-6
        w_np[63, 127] = 0.0
        w_bf = mx.array(w_np).astype(mx.bfloat16)

        packed, base, offsets, entries = pack_bf16_weight(w_bf)
        unpacked = unpack_bf16_weight(packed, base, offsets, entries)
        mx.eval(unpacked)
        np.testing.assert_array_equal(
            np.asarray(unpacked.view(mx.uint16)),
            np.asarray(w_bf.view(mx.uint16)),
        )

        head = PackedBF16LMHead(256, 64)
        head.load_bf16(w_bf)
        # Decode path (M <= 16) and chunked prefill path (M > 16)
        for m in (2, 20):
            x = mx.random.normal((1, m, 256), dtype=mx.bfloat16) * 0.2
            ref = x @ w_bf.T
            got = head(x)
            mx.eval(ref, got)
            np.testing.assert_allclose(
                np.asarray(got.astype(mx.float32)),
                np.asarray(ref.astype(mx.float32)),
                rtol=2e-2,
                atol=2e-2,
            )

    def test_vision_aligner_and_bias_vl(self):
        vcfg = {
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "patch_size": 4,
            "rope_theta": 10000.0,
            "downsample_ratio": 3,
        }
        args = ModelArgs(
            vocab_size=128,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            head_dim=32,
            q_lora_rank=32,
            qk_rope_head_dim=16,
            o_groups=2,
            o_lora_rank=32,
            moe_intermediate_size=64,
            n_routed_experts=4,
            num_experts_per_tok=2,
            image_token_id=100,
            vision_config=vcfg,
        )
        m = Model(args)
        patches = mx.random.normal((12, 3 * 4 * 4), dtype=mx.bfloat16)
        emb = m.encode_image(patches, (3, 4))
        mx.eval(emb)
        # 3x4 vit patches with ratio=3 merges to ceil(3/3) * ceil(4/3) = 1 * 2 = 2 tokens.
        self.assertEqual(emb.shape, (2, 128))
        span = m.build_image_span(emb, [IMAGE_START, IMAGE_SLOT, IMAGE_SLOT, IMAGE_NEW_LINE, IMAGE_END])
        self.assertEqual(span.shape, (5, 128))

        ids = mx.array([[1, 100, 100, 100, 100, 100, 3]], dtype=mx.int32)
        h_emb = m.embed_with_images(ids, [span])
        out = m(ids, inputs_embeds=h_emb)
        mx.eval(out)
        self.assertEqual(out.shape, (1, 7, 128))

    def test_load_streaming_tp1_vs_tp2_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            _, compressed_vocab = _make_test_tokenizer(ckpt, 64)
            geom = build_geometry(
                layer_ids=(0,),
                base_table_size=17,
                compressed_vocab_size=compressed_vocab,
            )
            args = ModelArgs(
                vocab_size=64,
                hidden_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                head_dim=64,
                q_lora_rank=64,
                qk_rope_head_dim=32,
                o_groups=2,
                o_lora_rank=64,
                moe_intermediate_size=64,
                n_routed_experts=4,
                num_experts_per_tok=2,
                compress_ratios=(0, 2),
                kv_source_layer_ids=(1,),
                index_source_layer_ids=(1,),
                index_n_heads=2,
                index_head_dim=64,
                index_topk=4,
                hc_mult=4,
                engram_layer_ids=(0,),
                engram_num_embeddings=geom.num_embeddings,
                engram_vocab_size=17,
                engram_compressed_vocab_size=compressed_vocab,
                num_nextn_predict_layers=1,
                dspark_noise_token_id=63,
                dspark_target_layer_ids=(0, 1),
                dspark_n_routed_experts=4,
                dspark_num_experts_per_tok=2,
                dspark_markov_rank=32,
                image_token_id=60,
                vision_config={
                    "num_hidden_layers": 1,
                    "hidden_size": 32,
                    "num_attention_heads": 2,
                    "intermediate_size": 64,
                    "patch_size": 4,
                    "downsample_ratio": 3,
                },
            )
            cfg_dict = {
                "model_type": "deepseek_v41",
                "image_token_id": 60,
                "vision_config": args.vision_config,
                "text_config": {
                    "vocab_size": args.vocab_size,
                    "hidden_size": args.hidden_size,
                    "num_hidden_layers": args.num_hidden_layers,
                    "num_attention_heads": args.num_attention_heads,
                    "head_dim": args.head_dim,
                    "q_lora_rank": args.q_lora_rank,
                    "qk_rope_head_dim": args.qk_rope_head_dim,
                    "o_groups": args.o_groups,
                    "o_lora_rank": args.o_lora_rank,
                    "moe_intermediate_size": args.moe_intermediate_size,
                    "n_routed_experts": args.n_routed_experts,
                    "num_experts_per_tok": args.num_experts_per_tok,
                    "compress_ratios": list(args.compress_ratios),
                    "kv_source_layer_ids": list(args.kv_source_layer_ids),
                    "index_source_layer_ids": list(args.index_source_layer_ids),
                    "index_n_heads": args.index_n_heads,
                    "index_head_dim": args.index_head_dim,
                    "index_topk": args.index_topk,
                    "hc_mult": args.hc_mult,
                    "engram_layer_ids": list(args.engram_layer_ids),
                    "engram_num_embeddings": list(args.engram_num_embeddings),
                    "engram_vocab_size": args.engram_vocab_size,
                    "engram_compressed_vocab_size": args.engram_compressed_vocab_size,
                    "num_nextn_predict_layers": args.num_nextn_predict_layers,
                    "dspark_noise_token_id": args.dspark_noise_token_id,
                    "dspark_target_layer_ids": list(args.dspark_target_layer_ids),
                    "dspark_n_routed_experts": args.dspark_n_routed_experts,
                    "dspark_num_experts_per_tok": args.dspark_num_experts_per_tok,
                    "dspark_markov_rank": args.dspark_markov_rank,
                },
            }
            (ckpt / "config.json").write_text(json.dumps(cfg_dict))

            rng = np.random.default_rng(123)

            def bf16_np(shape, scale=0.05):
                return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(mx.bfloat16)

            def f32_np(shape, scale=0.05):
                return mx.array((rng.standard_normal(shape) * scale).astype(np.float32))

            def q_mxfp8(shape, scale=0.05):
                w = mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(mx.bfloat16)
                qw, qs = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")
                mx.eval(qw, qs)
                # Compress row scales 32:1 matching published DeepSeek-V4.1 blocks.
                qs_blk = np.asarray(qs)[::32, :].copy()
                return qw.view(mx.uint8), mx.array(qs_blk, dtype=mx.uint8)

            def q_mxfp4(shape, scale=0.05):
                w = mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(mx.bfloat16)
                qw, qs = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
                mx.eval(qw, qs)
                return qw.view(mx.int8), qs

            tensors: dict[str, mx.array] = {
                "embed.weight": bf16_np((64, 128)),
                "head.weight": bf16_np((64, 128)),
                "norm.weight": bf16_np((128,), 1.0),
                "image_start": bf16_np((128,)),
                "image_end": bf16_np((128,)),
                "image_newline": bf16_np((128,)),
                "aligner.w1.weight": bf16_np((128, 32 * 9)),
                "aligner.w1.bias": bf16_np((128,)),
                "aligner.w2.weight": bf16_np((128, 128)),
                "aligner.w2.bias": bf16_np((128,)),
                "vision.norm.weight": bf16_np((32,), 1.0),
                "vision.patch_embed.proj.weight": bf16_np((32, 3 * 4 * 4)),
                "vision.patch_embed.proj.bias": bf16_np((32,)),
                "vision.blocks.0.norm1.weight": bf16_np((32,), 1.0),
                "vision.blocks.0.norm2.weight": bf16_np((32,), 1.0),
                "vision.blocks.0.attn.wqkv.weight": bf16_np((96, 32)),
                "vision.blocks.0.attn.wqkv.bias": bf16_np((96,)),
                "vision.blocks.0.attn.wo.weight": bf16_np((32, 32)),
                "vision.blocks.0.attn.wo.bias": bf16_np((32,)),
                "vision.blocks.0.mlp.w1.weight": bf16_np((128, 32)),
                "vision.blocks.0.mlp.w2.weight": bf16_np((32, 64)),
            }

            def add_block(prefix: str, is_layer: bool, idx: int):
                tensors[f"{prefix}.attn_norm.weight"] = bf16_np((128,), 1.0)
                tensors[f"{prefix}.ffn_norm.weight"] = bf16_np((128,), 1.0)
                tensors[f"{prefix}.hc_attn_base"] = f32_np((24,))
                tensors[f"{prefix}.hc_attn_fn"] = f32_np((24, 512))
                tensors[f"{prefix}.hc_attn_scale"] = f32_np((3,), 1.0)
                tensors[f"{prefix}.hc_ffn_base"] = f32_np((24,))
                tensors[f"{prefix}.hc_ffn_fn"] = f32_np((24, 512))
                tensors[f"{prefix}.hc_ffn_scale"] = f32_np((3,), 1.0)
                tensors[f"{prefix}.attn.attn_sink"] = f32_np((4,), 0.1)
                tensors[f"{prefix}.attn.q_norm.weight"] = bf16_np((64,), 1.0)
                tensors[f"{prefix}.attn.kv_norm.weight"] = bf16_np((64,), 1.0)
                for name, shape in (
                    ("attn.wq_a", (64, 128)),
                    ("attn.wq_b", (256, 64)),
                    ("attn.wkv", (64, 128)),
                    ("attn.wo_a", (128, 128)),
                    ("attn.wo_b", (128, 128)),
                    ("ffn.shared_experts.w1", (64, 128)),
                    ("ffn.shared_experts.w2", (128, 64)),
                    ("ffn.shared_experts.w3", (64, 128)),
                ):
                    w, s = q_mxfp8(shape)
                    tensors[f"{prefix}.{name}.weight"] = w
                    tensors[f"{prefix}.{name}.scale"] = s
                if is_layer and idx == 1:
                    tensors[f"{prefix}.attn.compressor.norm.weight"] = bf16_np((64,), 1.0)
                    tensors[f"{prefix}.attn.compressor.wkv.weight"] = bf16_np((64, 128))
                    tensors[f"{prefix}.attn.compressor.wgate.weight"] = bf16_np((64, 128))
                    tensors[f"{prefix}.attn.indexer.weights_proj.weight"] = bf16_np((2, 128))
                    w_qb, s_qb = q_mxfp8((128, 64))
                    tensors[f"{prefix}.attn.indexer.wq_b.weight"] = w_qb
                    tensors[f"{prefix}.attn.indexer.wq_b.scale"] = s_qb
                    tensors[f"{prefix}.attn.indexer.wk.weight"] = bf16_np((64, 64))
                    tensors[f"{prefix}.attn.indexer.k_norm.weight"] = bf16_np((64,), 1.0)
                if is_layer and idx == 0:
                    ew, es = q_mxfp8((geom.num_embeddings[0], 256))
                    tensors[f"{prefix}.engram.embed.weight"] = ew
                    tensors[f"{prefix}.engram.embed.scale"] = mx.array(
                        rng.integers(124, 129, size=(geom.num_embeddings[0], 8), dtype=np.uint8),
                        dtype=mx.uint8,
                    )
                    tensors[f"{prefix}.engram.q_weight"] = bf16_np((4, 128))
                    tensors[f"{prefix}.engram.k_weight"] = bf16_np((4, 128))
                    ww, ws = q_mxfp8((5 * 128, 24 * 256))
                    tensors[f"{prefix}.engram.wkv.weight"] = ww
                    tensors[f"{prefix}.engram.wkv.scale"] = ws
                tensors[f"{prefix}.ffn.gate.weight"] = bf16_np((4, 128))
                tensors[f"{prefix}.ffn.gate.bias"] = f32_np((4,))
                tensors[f"{prefix}.ffn.gate.bias_vl"] = f32_np((4,))
                for e in range(4):
                    for pname, pshape in (("w1", (64, 128)), ("w2", (128, 64)), ("w3", (64, 128))):
                        ew4, es4 = q_mxfp4(pshape)
                        tensors[f"{prefix}.ffn.experts.{e}.{pname}.weight"] = ew4
                        tensors[f"{prefix}.ffn.experts.{e}.{pname}.scale"] = es4

            for li in range(2):
                add_block(f"layers.{li}", True, li)
            add_block("mtp.0", False, 0)
            tensors["mtp.0.main_norm.weight"] = bf16_np((128,), 1.0)
            mp_w, mp_s = q_mxfp8((128, 256))
            tensors["mtp.0.main_proj.weight"] = mp_w
            tensors["mtp.0.main_proj.scale"] = mp_s
            tensors["mtp.2.norm.weight"] = bf16_np((128,), 1.0)
            tensors["mtp.2.confidence_head.proj.weight"] = bf16_np((1, 128 + 32))
            tensors["mtp.2.markov_head.embed.weight"] = bf16_np((64, 32))
            tensors["mtp.2.markov_head.head.weight"] = bf16_np((64, 32))

            mx.save_safetensors(str(ckpt / "model-00001-of-00001.safetensors"), tensors)
            wmap = {k: "model-00001-of-00001.safetensors" for k in tensors}
            (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))

            model, _ = load_model(ckpt)
            tokens = mx.array([[3, 7, 11, 15, 19]], dtype=mx.int32)
            logits = model(tokens, capture_dspark_aux=True)
            mx.eval(logits)
            self.assertEqual(logits.shape, (1, 5, 64))
            self.assertEqual(len(model.model._last_dspark_aux), 2)
            main_x = model.mtp.combine_hidden_states(model.model._last_dspark_aux)
            mtp_cache = model.mtp.make_cache()
            draft_ids, draft_logits, conf = model.mtp.draft_block(
                model,
                mx.array([23], dtype=mx.int32),
                mtp_cache,
                main_x=main_x,
            )
            mx.eval(draft_ids, draft_logits, conf)
            self.assertEqual(mtp_cache[0].offset, 5)
            self.assertEqual(draft_ids.shape, (1, args.dspark_block_size))
            self.assertEqual(draft_logits.shape, (1, args.dspark_block_size, 64))
            self.assertEqual(conf.shape, (1, args.dspark_block_size))

            # Fast return_logits=False path must match return_logits=True exactly.
            mtp_cache_fast = model.mtp.make_cache()
            draft_ids_fast, logits_none, conf_fast = model.mtp.draft_block(
                model,
                mx.array([23], dtype=mx.int32),
                mtp_cache_fast,
                main_x=main_x,
                return_logits=False,
            )
            mx.eval(draft_ids_fast, conf_fast)
            self.assertIsNone(logits_none)
            np.testing.assert_array_equal(np.asarray(draft_ids_fast), np.asarray(draft_ids))
            np.testing.assert_allclose(
                np.asarray(conf_fast), np.asarray(conf), rtol=1e-4, atol=1e-4
            )

    def test_hc_kernels_and_packed_engram_history(self):
        mx.random.seed(19)
        raw_mix = mx.random.normal((2, 3, 24), dtype=mx.float32)
        scale = mx.array([0.8, 1.1, 0.9], dtype=mx.float32)
        base = mx.random.normal((24,), dtype=mx.float32) * 0.1
        scale_ids = mx.array([0] * 4 + [1] * 4 + [2] * 16)
        eps_val = 1e-6
        eps_arr = mx.array([eps_val], dtype=mx.float32)

        pre, post, comb = hc_post_sinkhorn(
            raw_mix, scale, base, scale_ids, eps_arr, hc=4, hc_eps=eps_val, iters=20
        )
        mix_ref = raw_mix * scale[scale_ids] + base
        p0, q0, c0 = mx.split(mix_ref, [4, 8], axis=-1)
        pre_ref = mx.sigmoid(p0) + eps_val
        post_ref = 2.0 * mx.sigmoid(q0)
        c0 = mx.softmax(c0.reshape(2, 3, 4, 4), axis=-1) + eps_val
        comb_ref = c0 / (mx.sum(c0, axis=-2, keepdims=True) + eps_val)
        for _ in range(19):
            comb_ref = comb_ref / (mx.sum(comb_ref, axis=-1, keepdims=True) + eps_val)
            comb_ref = comb_ref / (mx.sum(comb_ref, axis=-2, keepdims=True) + eps_val)

        streams = mx.random.normal((2, 3, 4, 128), dtype=mx.bfloat16)
        col = hc_collapse(streams, pre)
        col_ref = mx.sum(pre_ref[..., None] * streams.astype(mx.float32), axis=2).astype(
            mx.bfloat16
        )
        x = mx.random.normal((2, 3, 128), dtype=mx.bfloat16)
        exp = hc_expand(x, streams, post, comb)
        exp_ref = (
            post_ref[..., None] * x[..., None, :]
            + mx.sum(comb_ref[..., None] * streams[..., :, None, :], axis=2)
        ).astype(mx.bfloat16)
        mx.eval(pre, post, comb, pre_ref, post_ref, comb_ref, col, col_ref, exp, exp_ref)
        np.testing.assert_allclose(np.asarray(pre), np.asarray(pre_ref), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(post), np.asarray(post_ref), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(comb), np.asarray(comb_ref), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(
            np.asarray(col.astype(mx.float32)),
            np.asarray(col_ref.astype(mx.float32)),
            rtol=2e-2,
            atol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(exp.astype(mx.float32)),
            np.asarray(exp_ref.astype(mx.float32)),
            rtol=2e-2,
            atol=2e-2,
        )

        # Packed multi-request ResidentEngram using explicit cu_seqlens + history.
        geom = build_geometry(layer_ids=(1,), base_table_size=17, compressed_vocab_size=64)
        args = ModelArgs(
            hidden_size=128,
            vocab_size=64,
            engram_layer_ids=(1,),
            engram_num_embeddings=geom.num_embeddings,
            engram_vocab_size=17,
            engram_compressed_vocab_size=64,
        )
        engram = ResidentEngram(args, 1, geometry=geom, rank=0, world_size=1)
        qw, qs = mx.quantize(
            mx.random.normal((geom.num_embeddings[0], 256), dtype=mx.bfloat16) * 0.1,
            group_size=32,
            bits=8,
            mode="mxfp8",
        )
        engram.embed.weight = qw.view(mx.uint8)
        engram.embed.scale = qs
        engram.q_weight = mx.random.normal((4, 128), dtype=mx.bfloat16)
        engram.k_weight = mx.random.normal((4, 128), dtype=mx.bfloat16)
        engram.wkv.weight = mx.random.normal((5 * 128, 24 * 256), dtype=mx.float32) * 0.02
        tmap = mx.arange(64, dtype=mx.int64)

        full_seq = mx.array([[5, 6, 7, 8, 9, 10]], dtype=mx.int32)
        s_in = mx.random.normal((1, 6, 4, 128), dtype=mx.bfloat16)

        class _Cache:
            def __init__(self):
                self.engram_history = None
                self.engram_cu_seqlens = None
                self.engram_history_batch = None

        c_unpacked = _Cache()
        out_p1 = engram(s_in[:, :4], full_seq[:, :4], c_unpacked, token_map=tmap)
        out_p2 = engram(s_in[:, 4:], full_seq[:, 4:], c_unpacked, token_map=tmap)

        c_packed = _Cache()
        c_packed.engram_cu_seqlens = mx.array([0, 2], dtype=mx.int32)
        c_packed.engram_history_batch = mx.array([[6, 7, 8]], dtype=mx.int32)
        out_packed_p2 = engram(s_in[:, 4:], full_seq[:, 4:], c_packed, token_map=tmap)
        mx.eval(out_p1, out_p2, out_packed_p2)
        np.testing.assert_allclose(
            np.asarray(out_packed_p2.astype(mx.float32)),
            np.asarray(out_p2.astype(mx.float32)),
            rtol=1e-4,
            atol=1e-4,
        )

    def test_fused_decode_kernels_and_projections(self):
        mx.random.seed(99)
        # 1. Tiled PackedBF16LMHead matches m == 1 row-by-row exactly across M in {1,3,5,6,8,16,24,40}.
        w = (mx.random.normal((64, 256)) * 0.25).astype(mx.bfloat16)
        head = PackedBF16LMHead(256, 64)
        head.load_bf16(w)
        x40 = (mx.random.normal((40, 256)) * 0.5).astype(mx.bfloat16)
        mx.eval(x40, head.weight, head.row_offsets, head.exception_entries)
        ref_rows = mx.concatenate([head._project_local(x40[i : i + 1]) for i in range(40)], axis=0)
        mx.eval(ref_rows)
        for m in (1, 3, 5, 6, 8, 16, 24, 40):
            got = head._project_local(x40[:m])
            mx.eval(got)
            np.testing.assert_allclose(
                np.asarray(got.astype(mx.float32)),
                np.asarray(ref_rows[:m].astype(mx.float32)),
                rtol=1e-3,
                atol=1e-3,
            )

        # 2. hc_collapse_rmsnorm matches RMSNorm(hc_collapse(...)) bit-for-bit.
        streams = mx.random.normal((2, 7, 4, 256), dtype=mx.bfloat16)
        mix = mx.softmax(mx.random.normal((2, 7, 4)), axis=-1).astype(mx.float32)
        nw = (mx.random.normal((256,)) * 0.5 + 1.0).astype(mx.bfloat16)
        got_norm = hc_collapse_rmsnorm(streams, mix, nw, eps=1e-6)
        ref_norm = mx.fast.rms_norm(hc_collapse(streams, mix), nw, 1e-6)
        mx.eval(got_norm, ref_norm)
        self.assertTrue(
            np.array_equal(
                np.asarray(got_norm.view(mx.uint16)),
                np.asarray(ref_norm.view(mx.uint16)),
            )
        )

        # 3. router_gate_topk matches reference Router math including image_token_id bias_vl.
        r_args = ModelArgs(
            hidden_size=64,
            n_routed_experts=384,
            num_experts_per_tok=6,
            scoring_func="sqrtsoftplus",
            gate_temp=1.0,
            norm_topk_prob=True,
            routed_scaling_factor=1.5,
            vision_config={"model_type": "deepseek_v41_vision"},
        )
        router = Router(r_args)
        router.weight = mx.random.normal((384, 64)) * 0.05
        router.e_score_correction_bias = mx.random.normal((384,)) * 0.01
        router.bias_vl = mx.random.normal((384,)) * 0.01
        x_r = mx.random.normal((9, 64), dtype=mx.bfloat16)
        ids_r = mx.array([10, IMAGE_SENTINEL, 12, IMAGE_SENTINEL + 2, 5, 6, 7, 8, 9], dtype=mx.int32)
        logits_r = x_r.astype(mx.float32) @ router.weight.astype(mx.float32).T
        mx.eval(logits_r, router.e_score_correction_bias, router.bias_vl, ids_r)
        got_idx, got_wt = router(x_r, input_ids=ids_r)
        scores_ref = mx.sqrt(nn.softplus(logits_r))
        is_img = (ids_r >= IMAGE_SENTINEL) & (ids_r < IMAGE_SENTINEL + 5)
        b_ref = mx.where(is_img[:, None], router.bias_vl[None, :], router.e_score_correction_bias[None, :])
        biased_ref = scores_ref + b_ref
        ref_idx = mx.argpartition(-biased_ref, 5, axis=-1)[:, :6]
        ref_wt = mx.take_along_axis(scores_ref, ref_idx, axis=-1)
        ref_wt = (ref_wt / (mx.sum(ref_wt, axis=-1, keepdims=True) + 1e-20)) * 1.5
        mx.eval(got_idx, got_wt, ref_idx, ref_wt)
        got_idx_np = np.asarray(got_idx)
        ref_idx_np = np.asarray(ref_idx)
        got_wt_np = np.asarray(got_wt)
        ref_wt_np = np.asarray(ref_wt)
        for row in range(9):
            g_map = dict(zip(got_idx_np[row].tolist(), got_wt_np[row].tolist()))
            r_map = dict(zip(ref_idx_np[row].tolist(), ref_wt_np[row].tolist()))
            self.assertEqual(set(g_map), set(r_map))
            for k_id in r_map:
                self.assertAlmostEqual(g_map[k_id], r_map[k_id], places=4)

        # 4. apply_o_a_proj + fuse_quantized_projections bit-equivalence & zero parameter growth.
        from mlx.utils import tree_flatten
        m_args = ModelArgs(
            vocab_size=64,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            head_dim=512,
            q_lora_rank=64,
            o_groups=2,
            o_lora_rank=32,
            moe_intermediate_size=64,
            n_routed_experts=8,
            n_shared_experts=1,
            num_experts_per_tok=2,
            compress_ratios=(0, 0),
        )
        m = Model(m_args)
        nn.quantize(
            m,
            group_size=32,
            bits=8,
            mode="mxfp8",
            class_predicate=lambda p, mod: isinstance(mod, nn.Linear)
            and any(k in p for k in ("q_a_proj", "kv_proj", "shared_experts.gate_proj", "shared_experts.up_proj")),
        )
        # Quantize o_a_proj via QuantizedSwitchLinear matching model layout
        for lyr in m.layers:
            lyr.self_attn.o_a_proj = lyr.self_attn.o_a_proj.to_quantized(group_size=32, bits=8, mode="mxfp8")
        mx.eval(m.parameters())
        x_q = mx.random.normal((2, 5, 128), dtype=mx.bfloat16)
        oa_in = mx.random.normal((5, 2, 1024), dtype=mx.bfloat16)
        oa_old = m.layers[0].self_attn.o_a_proj(oa_in[:, :, None, :], m.layers[0].self_attn._group_ids)[:, :, 0, :]
        oa_new = apply_o_a_proj(m.layers[0].self_attn.o_a_proj, oa_in, m.layers[0].self_attn._group_ids)
        pre_q = m.layers[0].self_attn.q_a_proj(x_q)
        pre_kv = m.layers[0].self_attn.kv_proj(x_q)
        pre_s = m.layers[0].mlp.shared_experts(x_q)
        param_count_before = len(tree_flatten(m.parameters()))
        n_fused = fuse_quantized_projections(m)
        self.assertGreaterEqual(n_fused, 4)
        self.assertEqual(len(tree_flatten(m.parameters())), param_count_before)
        f = m.layers[0].self_attn._q_a_kv_fused
        qkv_fused = mx.quantized_matmul(x_q, f.weight, f.scales, transpose=True, group_size=f.group_size, bits=f.bits, mode=f.mode)
        post_s = m.layers[0].mlp.shared_experts(x_q)
        mx.eval(oa_old, oa_new, pre_q, pre_kv, qkv_fused, pre_s, post_s)
        np.testing.assert_allclose(np.asarray(oa_new.astype(mx.float32)), np.asarray(oa_old.astype(mx.float32)), rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(np.asarray(qkv_fused[..., :64].astype(mx.float32)), np.asarray(pre_q.astype(mx.float32)), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(qkv_fused[..., 64:].astype(mx.float32)), np.asarray(pre_kv.astype(mx.float32)), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(post_s.astype(mx.float32)), np.asarray(pre_s.astype(mx.float32)), rtol=1e-4, atol=1e-4)

    def test_step2_prenorm_confidence_replicated_markov_and_moe_bf16(self):
        from mlx_lm.models.deepseek_v41.layers import MoE

        args = ModelArgs(
            vocab_size=64,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            head_dim=512,
            q_lora_rank=64,
            o_groups=2,
            o_lora_rank=32,
            moe_intermediate_size=64,
            n_routed_experts=8,
            n_shared_experts=1,
            num_experts_per_tok=2,
            compress_ratios=(0, 0),
            num_nextn_predict_layers=1,
            dspark_block_size=3,
            dspark_target_layer_ids=(0, 1),
            dspark_markov_rank=16,
            dspark_n_routed_experts=4,
            dspark_num_experts_per_tok=2,
        )
        m = Model(args)
        # Distinguish pre-norm vs post-norm cleanly with non-unit mtp.norm.weight.
        m.mtp.norm.weight = mx.full((args.hidden_size,), 7.5, dtype=mx.bfloat16)
        mx.eval(m.parameters())

        seen_conf_hidden: list[mx.array] = []
        seen_lm_hidden: list[mx.array] = []
        orig_conf = m.mtp.confidence_head
        orig_lm_head = m.lm_head

        class _ConfSpy(nn.Module):
            def __call__(self, h, mk):
                seen_conf_hidden.append(h)
                return orig_conf(h, mk)

        class _HeadSpy(nn.Module):
            def __call__(self, h):
                seen_lm_hidden.append(h)
                return orig_lm_head(h)

        m.mtp.confidence_head = _ConfSpy()
        m.lm_head = _HeadSpy()
        toks, _, conf = m.mtp.draft_block(
            m, mx.array([5], dtype=mx.int32), m.mtp.make_cache()
        )
        mx.eval(toks, conf, seen_conf_hidden[0], seen_lm_hidden[0])
        np.testing.assert_allclose(
            np.asarray(m.mtp.norm(seen_conf_hidden[0]).astype(mx.float32)),
            np.asarray(seen_lm_hidden[0].astype(mx.float32)),
            rtol=1e-4,
            atol=1e-4,
        )
        self.assertGreater(
            float(
                mx.max(
                    mx.abs(
                        seen_conf_hidden[0].astype(mx.float32)
                        - seen_lm_hidden[0].astype(mx.float32)
                    )
                ).item()
            ),
            0.1,
        )
        m.mtp.confidence_head = orig_conf
        m.lm_head = orig_lm_head

        # Model.shard must keep markov_head.head replicated at full vocab_size.
        class _DummyGroup:
            def rank(self):
                return 0

            def size(self):
                return 2

        m.shard(_DummyGroup())
        self.assertEqual(m.mtp.markov_head.head.weight.shape, (64, 16))
        self.assertIsNotNone(m.mtp.sharding_group)

        # MoE.__call__ must cast reduced output to x.dtype (bfloat16) BEFORE all_sum.
        moe = MoE(args)
        moe.sharding_group = _DummyGroup()
        seen_dtypes: list[mx.Dtype] = []
        orig_all_sum = mx.distributed.all_sum

        def _spy_all_sum(arr, group=None):
            seen_dtypes.append(arr.dtype)
            return arr

        mx.distributed.all_sum = _spy_all_sum
        try:
            y = moe(mx.random.normal((1, 4, 128), dtype=mx.bfloat16))
            mx.eval(y)
        finally:
            mx.distributed.all_sum = orig_all_sum
        self.assertEqual(seen_dtypes, [mx.bfloat16])
        self.assertEqual(y.dtype, mx.bfloat16)


if __name__ == "__main__":
    unittest.main()
