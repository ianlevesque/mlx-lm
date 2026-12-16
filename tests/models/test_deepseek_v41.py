# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx

from mlx_lm.layers.rope import YarnRoPE
from mlx_lm.models import deepseek_v41


class TestDeepseekV41(unittest.TestCase):
    def test_rope_inverse(self):
        rope = YarnRoPE(
            dims=4,
            traditional=True,
            base=160000.0,
            scaling_factor=2.0,
            original_max_position_embeddings=16,
            mscale=0.0,
            mscale_all_dim=0.0,
        )
        for shape in ((1, 5, 8), (1, 5, 2, 8)):
            x = mx.random.normal(shape)
            y = deepseek_v41.layers._apply_rope(
                x, rope, rope_dim=4, offset=4, scale=2.0
            )
            y = deepseek_v41.layers._apply_rope(
                y, rope, rope_dim=4, offset=4, scale=2.0, inverse=True
            )
            self.assertTrue(mx.allclose(y, x, atol=1e-5))

    def test_cached_matches_forward(self):
        args = deepseek_v41.ModelArgs(
            vocab_size=128,
            hidden_size=64,
            num_hidden_layers=6,
            num_attention_heads=4,
            head_dim=32,
            q_lora_rank=32,
            qk_rope_head_dim=8,
            o_groups=2,
            o_lora_rank=16,
            moe_intermediate_size=32,
            n_routed_experts=8,
            num_experts_per_tok=2,
            sliding_window=4,
            compress_ratios=(0, 2, 2, 2, 1, 1),
            kv_source_layer_ids=(1, 4),
            index_source_layer_ids=(1, 2, 4, 5),
            index_n_heads=4,
            index_head_dim=32,
            index_topk=3,
            candidate_source_layer_id=4,
            candidate_topk_blocks=2,
            candidate_block_size=2,
        )
        mx.random.seed(0)
        with mx.config.scoped_update(MLX_ENABLE_TF32=0):
            model = deepseek_v41.Model(args)
            tokens = mx.random.randint(0, args.vocab_size, (2, 16))
            full = model(tokens)

            cache = model.make_cache()
            steps = []
            for start, end in ((0, 7), (7, 15), (15, 16)):
                steps.append(model(tokens[:, start:end], cache=cache))
            self.assertTrue(
                mx.allclose(mx.concatenate(steps, axis=1), full, rtol=1e-4, atol=1e-4)
            )

    def test_packed_bf16_lm_head_tiled_and_greedy(self):
        from mlx_lm.models.deepseek_v41.packed_bf16 import (
            PackedBF16LMHead,
            _resolve_gathered_greedy_winners,
        )

        mx.random.seed(1)
        hidden_size, vocab_size = 256, 35
        weight = (mx.random.normal((vocab_size, hidden_size)) * 0.25).astype(
            mx.bfloat16
        )
        # Duplicate row 2 onto row 19 to verify deterministic lowest-index tie-break.
        rows = [weight[i] for i in range(vocab_size)]
        rows[19] = weight[2]
        weight = mx.stack(rows, axis=0)

        head = PackedBF16LMHead(hidden_size, vocab_size)
        head.load_bf16(weight)

        for m in (1, 2, 5, 12, 17, 24, 32, 37):
            with self.subTest(m=m):
                x = (mx.random.normal((m, hidden_size)) * 0.5).astype(mx.bfloat16)
                logits = head(x)
                ref = x @ weight.T
                self.assertTrue(mx.allclose(logits, ref, atol=1e-3, rtol=1e-3))
                greedy = head.project_greedy_tokens(x)
                self.assertEqual(greedy.shape, (m,))
                self.assertEqual(greedy.dtype, mx.int32)
                self.assertTrue(
                    mx.array_equal(greedy, mx.argmax(ref, axis=-1).astype(mx.int32))
                )

        # Simulate TP=2 gathered score/id reduction including negative tie & higher rank 1.
        scores = mx.array([[-1.5, 2.0, -3.0], [-1.5, 2.0, -2.0]], dtype=mx.float32)
        gidx = mx.array([[4, 17, 1], [22, 30, 19]], dtype=mx.int32)
        winners = _resolve_gathered_greedy_winners(scores, gidx, vocab_size=35)
        self.assertEqual(winners.tolist(), [4, 17, 19])

    def test_switch_glu_and_switch_mlp_sort_threshold(self):
        from unittest.mock import patch

        from mlx_lm.layers.moe import QuantizedSwitchLinear, SwitchGLU, SwitchMLP, _metal_nax_available
        from mlx_lm.layers.common import SwiGLU

        _metal_nax_available.cache_clear()
        with patch.object(mx.metal, "is_available", return_value=True), patch(
            "mlx_lm.layers.moe._get_metal_device_info",
            return_value={"architecture": "applegpu_g17g"},
        ):
            self.assertTrue(_metal_nax_available())
        _metal_nax_available.cache_clear()
        with patch.object(mx.metal, "is_available", return_value=True), patch(
            "mlx_lm.layers.moe._get_metal_device_info",
            return_value={"architecture": "applegpu_g16p"},
        ):
            self.assertFalse(_metal_nax_available())
        _metal_nax_available.cache_clear()

        mx.random.seed(2)
        glu = SwitchGLU(32, 32, num_experts=16, activation=SwiGLU())
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(glu, proj_name)
            setattr(glu, proj_name, proj.to_quantized(group_size=32, bits=4, mode="mxfp4"))
        mlp = SwitchMLP(32, 32, num_experts=16)
        mlp.fc1 = mlp.fc1.to_quantized(group_size=32, bits=4, mode="mxfp4")
        mlp.fc2 = mlp.fc2.to_quantized(group_size=32, bits=4, mode="mxfp4")
        self.assertIsInstance(mlp.fc1, QuantizedSwitchLinear)

        x = mx.random.normal((48, 32)).astype(mx.bfloat16)
        idx = mx.random.randint(0, 16, (48, 4))  # 192 pairs >= 192
        with patch("mlx_lm.layers.moe._metal_nax_available", return_value=True):
            y_glu = glu(x, idx)
            y_mlp = mlp(x, idx)
        self.assertEqual(y_glu.shape, (48, 4, 32))
        self.assertEqual(y_mlp.shape, (48, 4, 32))

        from mlx_lm.layers.moe import _should_sort_experts

        large_proj = QuantizedSwitchLinear(32, 32, num_experts=384, bias=False, group_size=32, bits=4, mode="mxfp4")
        with patch("mlx_lm.layers.moe._metal_nax_available", return_value=True):
            self.assertFalse(_should_sort_experts(large_proj, mx.zeros((192,), dtype=mx.int32)))
            self.assertTrue(_should_sort_experts(large_proj, mx.zeros((384,), dtype=mx.int32)))

    def test_router_weight_f32_cache_and_invalidation(self):
        from mlx_lm.models.deepseek_v41.config import ModelArgs
        from mlx_lm.models.deepseek_v41.layers import Router

        args = ModelArgs(hidden_size=32, n_routed_experts=8, num_experts_per_tok=2)
        router = Router(args)
        mx.random.seed(5)
        w1 = (mx.random.normal((8, 32)) * 0.25).astype(mx.bfloat16)
        router.weight = w1
        x = (mx.random.normal((4, 32)) * 0.5).astype(mx.bfloat16)
        idx1, sc1 = router(x)
        mx.eval(idx1, sc1)

        w2 = (mx.random.normal((8, 32)) * 0.25).astype(mx.bfloat16)
        router.weight = w2
        idx2, sc2 = router(x)
        ref_logits = x.astype(mx.float32) @ w2.astype(mx.float32).T
        ref_scores = mx.sigmoid(ref_logits)
        ref_idx = mx.argpartition(-ref_scores, 1, axis=-1)[..., :2]
        mx.eval(idx2, sc2, ref_idx)
        self.assertEqual(idx2.shape, (4, 2))
        self.assertEqual(sc2.shape, (4, 2))
        self.assertEqual(set(idx2[0].tolist()), set(ref_idx[0].tolist()))
        self.assertFalse(mx.array_equal(sc1, sc2))

    def test_unpacked_lm_head_fast_path_and_shard(self):
        import os
        from types import SimpleNamespace
        from unittest.mock import patch

        from mlx_lm.models.deepseek_v41 import model as dsv41_model_mod
        from mlx_lm.models.deepseek_v41.packed_bf16 import PackedBF16LMHead

        mx.random.seed(7)
        hidden_size, vocab_size = 128, 36
        weight = (mx.random.normal((vocab_size, hidden_size)) * 0.25).astype(
            mx.bfloat16
        )

        with patch.dict(os.environ, {"MLX_DSV41_UNPACKED_LM_HEAD": "1"}):
            head = PackedBF16LMHead(hidden_size, vocab_size)
            self.assertEqual(head.weight.dtype, mx.bfloat16)
            head.load_bf16(weight)
            self.assertEqual(head.weight.dtype, mx.bfloat16)
            self.assertEqual(head.weight.shape, (vocab_size, hidden_size))
            self.assertFalse(head._has_exceptions)

            x0 = mx.zeros((0, hidden_size), dtype=mx.bfloat16)
            self.assertEqual(head._project_local(x0).shape, (0, vocab_size))

            for m in (1, 4, 17):
                x = (mx.random.normal((m, hidden_size)) * 0.5).astype(mx.bfloat16)
                ref = x @ weight.T
                logits = head(x)
                self.assertEqual(logits.dtype, mx.bfloat16)
                self.assertTrue(mx.allclose(logits, ref, atol=1e-5, rtol=1e-5))
                greedy = head.project_greedy_tokens(x)
                self.assertTrue(
                    mx.array_equal(greedy, mx.argmax(ref, axis=-1).astype(mx.int32))
                )

            args = deepseek_v41.ModelArgs(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                num_hidden_layers=6,
                num_attention_heads=4,
                head_dim=32,
                q_lora_rank=32,
                qk_rope_head_dim=8,
                o_groups=2,
                o_lora_rank=16,
                moe_intermediate_size=32,
                n_routed_experts=8,
                num_experts_per_tok=2,
                sliding_window=4,
                compress_ratios=(0, 2, 2, 2, 1, 1),
                kv_source_layer_ids=(1, 4),
                index_source_layer_ids=(1, 2, 4, 5),
                candidate_source_layer_id=4,
                candidate_topk_blocks=2,
                candidate_block_size=2,
            )
            model = deepseek_v41.Model(args)
            model.lm_head.load_bf16(weight)
            fake_group = SimpleNamespace(size=lambda: 2, rank=lambda: 1)
            with patch.object(
                dsv41_model_mod, "shard_linear", side_effect=lambda mod, *_a, **_kw: mod
            ), patch.object(dsv41_model_mod, "shard_inplace", return_value=None):
                model.shard(group=fake_group)

            self.assertEqual(model.lm_head.local_vocab_size, 18)
            self.assertEqual(model.lm_head.weight.dtype, mx.bfloat16)
            self.assertEqual(model.lm_head.weight.shape, (18, hidden_size))
            x = (mx.random.normal((3, hidden_size)) * 0.5).astype(mx.bfloat16)
            self.assertTrue(
                mx.allclose(
                    model.lm_head._project_local(x),
                    x @ weight[18:36].T,
                    atol=1e-5,
                    rtol=1e-5,
                )
            )

    def test_dspark_replicated_vocab_heads_and_fused_mtp_kv_proj(self):
        import os
        from types import SimpleNamespace
        from unittest.mock import patch

        from mlx_lm.models.deepseek_v41 import layers as dsv41_layers
        from mlx_lm.models.deepseek_v41 import model as dsv41_model_mod
        from mlx_lm.models.deepseek_v41.packed_bf16 import PackedBF16LMHead

        mx.random.seed(11)
        args = deepseek_v41.ModelArgs(
            vocab_size=64,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            head_dim=64,
            q_lora_rank=32,
            qk_rope_head_dim=8,
            o_groups=2,
            o_lora_rank=16,
            moe_intermediate_size=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            sliding_window=4,
            compress_ratios=(0, 1, 1, 1),
            kv_source_layer_ids=(1,),
            index_source_layer_ids=(),
            candidate_source_layer_id=0,
            num_nextn_predict_layers=3,
            dspark_block_size=3,
            dspark_target_layer_ids=(1, 2),
            dspark_n_routed_experts=4,
            dspark_num_experts_per_tok=2,
        )
        fake_group = SimpleNamespace(size=lambda: 2, rank=lambda: 1)

        with patch.dict(
            os.environ,
            {
                "MLX_DSV41_UNPACKED_LM_HEAD": "1",
                "MLX_DSV41_REPLICATE_VOCAB_HEADS": "1",
            },
        ):
            model_ref = deepseek_v41.Model(args)
            head_w = (mx.random.normal((args.vocab_size, args.hidden_size)) * 0.25).astype(
                mx.bfloat16
            )
            mk_embed_w = (
                mx.random.normal((args.vocab_size, args.dspark_markov_rank)) * 0.25
            ).astype(mx.bfloat16)
            mk_head_w = (
                mx.random.normal((args.vocab_size, args.dspark_markov_rank)) * 0.25
            ).astype(mx.bfloat16)
            mp_w = (
                mx.random.normal((args.hidden_size, args.hidden_size * 2)) * 0.1
            ).astype(mx.bfloat16)

            model_ref.lm_head.load_bf16(head_w)
            model_ref.mtp.markov_head.embed.weight = mk_embed_w
            model_ref.mtp.markov_head.head.weight = mk_head_w
            model_ref.mtp.main_proj.weight = mp_w

            # Constructor with tensor_group leaves lm_head unsharded when flag is enabled.
            model_init = deepseek_v41.Model(args, tensor_group=fake_group)
            self.assertIsInstance(model_init.lm_head, PackedBF16LMHead)
            self.assertIsNone(model_init.lm_head.sharding_group)
            self.assertEqual(model_init.lm_head.local_vocab_size, args.vocab_size)
            self.assertEqual(
                model_init.mtp.markov_head.head.weight.shape[0], args.vocab_size
            )
            self.assertEqual(model_init.mtp.main_proj.weight.shape[0], args.hidden_size)

            # Model.shard() also keeps lm_head, markov_head.head, and main_proj unsharded.
            model_tp = deepseek_v41.Model(args)
            model_tp.model.embed_tokens.weight = model_ref.model.embed_tokens.weight
            model_tp.lm_head.load_bf16(head_w)
            model_tp.mtp.main_norm.weight = model_ref.mtp.main_norm.weight
            model_tp.mtp.main_proj.weight = mp_w
            model_tp.mtp.norm.weight = model_ref.mtp.norm.weight
            model_tp.mtp.markov_head.embed.weight = mk_embed_w
            model_tp.mtp.markov_head.head.weight = mk_head_w
            model_tp.mtp.confidence_head.proj.weight = (
                model_ref.mtp.confidence_head.proj.weight
            )
            with patch.object(
                dsv41_model_mod, "shard_linear", side_effect=lambda mod, *_a, **_kw: mod
            ), patch.object(dsv41_model_mod, "shard_inplace", return_value=None):
                model_tp.shard(group=fake_group)

            self.assertIsNone(model_tp.lm_head.sharding_group)
            self.assertEqual(model_tp.lm_head.local_vocab_size, args.vocab_size)
            self.assertEqual(
                model_tp.mtp.markov_head.head.weight.shape[0], args.vocab_size
            )
            self.assertEqual(model_tp.mtp.main_proj.weight.shape[0], args.hidden_size)
            self.assertIs(model_tp.mtp.sharding_group, fake_group)

            x = (mx.random.normal((1, 2, args.hidden_size)) * 0.5).astype(mx.bfloat16)
            ref_logits = model_ref.lm_head(x)
            ref_greedy = model_ref.lm_head.project_greedy_tokens(x)
            aux = [
                (mx.random.normal((1, 2, args.hidden_size)) * 0.25).astype(mx.bfloat16)
                for _ in range(2)
            ]
            ref_main = model_ref.mtp.combine_hidden_states(aux)

            for m_ref_layer, m_tp_layer in zip(
                model_ref.mtp.layers, model_tp.mtp.layers, strict=True
            ):
                m_ref_layer.draft_block = lambda s, p, **_kw: (s, p)
                m_tp_layer.draft_block = lambda s, p, **_kw: (s, p)

            anchor = mx.array([7], dtype=mx.int32)
            ref_toks, ref_draft_logits, ref_conf = model_ref.mtp.draft_block(
                model_ref, anchor, model_ref.mtp.make_cache()
            )
            mx.eval(ref_logits, ref_greedy, ref_main, ref_toks, ref_draft_logits, ref_conf)

            with patch.object(
                mx.distributed,
                "all_gather",
                side_effect=AssertionError("unexpected all_gather"),
            ):
                got_logits = model_tp.lm_head(x)
                got_greedy = model_tp.lm_head.project_greedy_tokens(x)
                got_main = model_tp.mtp.combine_hidden_states(aux)
                got_toks, got_draft_logits, got_conf = model_tp.mtp.draft_block(
                    model_tp, anchor, model_tp.mtp.make_cache()
                )
                mx.eval(
                    got_logits,
                    got_greedy,
                    got_main,
                    got_toks,
                    got_draft_logits,
                    got_conf,
                )

            self.assertTrue(mx.allclose(got_logits, ref_logits, atol=1e-5, rtol=1e-5))
            self.assertTrue(mx.array_equal(got_greedy, ref_greedy))
            self.assertTrue(mx.allclose(got_main, ref_main, atol=1e-5, rtol=1e-5))
            self.assertTrue(mx.array_equal(got_toks, ref_toks))
            self.assertTrue(
                mx.allclose(got_draft_logits, ref_draft_logits, atol=1e-5, rtol=1e-5)
            )
            self.assertTrue(mx.allclose(got_conf, ref_conf, atol=1e-5, rtol=1e-5))

        for layer in model_ref.mtp.layers:
            attn = layer.self_attn
            attn.q_a_proj = attn.q_a_proj.to_quantized(group_size=32, bits=8, mode="mxfp8")
            attn.kv_proj = attn.kv_proj.to_quantized(group_size=32, bits=8, mode="mxfp8")
            mlp = layer.mlp
            for name in ("gate_proj", "up_proj"):
                setattr(
                    mlp.shared_experts,
                    name,
                    getattr(mlp.shared_experts, name).to_quantized(
                        group_size=32, bits=8, mode="mxfp8"
                    ),
                )
        model_stub = SimpleNamespace(
            model=SimpleNamespace(layers=[]), mtp=model_ref.mtp
        )
        dsv41_layers.fuse_quantized_projections(model_stub)
        self.assertIsNotNone(getattr(model_ref.mtp, "_kv_proj_fused", None))
        self.assertEqual(model_ref.mtp._kv_proj_splits, (64, 64, 64))

    def test_compiled_greedy_tp2_helpers_match_general_resolver(self) -> None:
        from mlx_lm.models.deepseek_v41.packed_bf16 import (
            _compiled_local_max_pair,
            _compiled_resolve_greedy_tp2,
            _resolve_gathered_greedy_winners,
        )

        # Cover distinct maxima, exact cross-rank ties (rank 0 must win), and negative logits.
        logits_r0 = mx.array(
            [
                [-1.0, 5.0, -3.0, 2.0],
                [2.5, -1.0, 0.0, 1.0],
                [-12.0, -4.5, -8.0, -9.0],
                [0.0, 3.0, 3.0, -1.0],
            ],
            dtype=mx.bfloat16,
        )
        logits_r1 = mx.array(
            [
                [1.0, 5.0, 4.0, 0.0],   # exact tie with r0 idx 1 (=5.0) -> r0 wins!
                [2.5, 4.0, -2.0, 0.0],  # r1 idx 1+4=5 (=4.0) beats r0
                [-5.0, -4.5, -6.0, -7.0],  # exact negative tie at -4.5 -> r0 wins!
                [1.0, 2.0, -float("inf"), -float("inf")],
            ],
            dtype=mx.bfloat16,
        )
        m0, g0 = _compiled_local_max_pair(logits_r0, 0)
        m1, g1 = _compiled_local_max_pair(logits_r1, 4)
        p0 = mx.stack([m0.view(mx.int32), g0], axis=-1)
        p1 = mx.stack([m1.view(mx.int32), g1], axis=-1)
        # Exercise partial trailing shard where valid == 0 emits (-inf, offset).
        empty_pair = mx.stack(
            [
                mx.full((4,), -float("inf"), dtype=mx.float32).view(mx.int32),
                mx.full((4,), 4, dtype=mx.int32),
            ],
            axis=-1,
        )
        gathered = mx.stack([p0, p1], axis=0)
        got = _compiled_resolve_greedy_tp2(
            gathered[0, :, 0].view(mx.float32),
            gathered[1, :, 0].view(mx.float32),
            gathered[0, :, 1],
            gathered[1, :, 1],
            vocab_size=8,
        )
        ref = _resolve_gathered_greedy_winners(
            gathered[:, :, 0].view(mx.float32),
            gathered[:, :, 1],
            vocab_size=8,
        )
        g_empty = mx.stack([p0, empty_pair], axis=0)
        got_empty = _compiled_resolve_greedy_tp2(
            g_empty[0, :, 0].view(mx.float32),
            g_empty[1, :, 0].view(mx.float32),
            g_empty[0, :, 1],
            g_empty[1, :, 1],
            vocab_size=4,
        )
        ref_empty = _resolve_gathered_greedy_winners(
            g_empty[:, :, 0].view(mx.float32),
            g_empty[:, :, 1],
            vocab_size=4,
        )
        mx.eval(got, ref, got_empty, ref_empty)
        self.assertTrue(mx.array_equal(got, ref))
        self.assertEqual(got.tolist(), [1, 5, 1, 1])
        self.assertTrue(mx.array_equal(got_empty, ref_empty))
        self.assertEqual(got_empty.tolist(), [1, 0, 1, 1])


if __name__ == "__main__":
    unittest.main()
