# Copyright © 2026 Apple Inc.

import math
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_inplace, shard_linear

from mlx_lm.layers.distributed import PipelineMixin
from mlx_lm.models.deepseek_v41 import checkpoint
from mlx_lm.models.deepseek_v41.config import ModelArgs
from mlx_lm.models.deepseek_v41.engram import Geometry, ResidentEngram, build_geometry
from mlx_lm.models.deepseek_v41.layers import (
    DecoderLayer,
    LayerCache,
    append,
    collapse,
)
from mlx_lm.models.deepseek_v41.packed_bf16 import PackedBF16LMHead
from mlx_lm.models.deepseek_v41.vision import (
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_SLOT,
    IMAGE_START,
    Aligner,
    VisionTower,
)

__all__ = [
    "DSparkMTP",
    "Model",
    "TextModel",
]

# The shared state that grows each step, kept in the LayerCache field of that name.
_CACHE_FIELDS = ("compress_kv", "index_k")

# A view at a byte offset that is not a multiple of its item size reads the
# wrong bytes, so each part of a message starts at a multiple of 8 bytes.
_ALIGN = 8


def _shared_reads(args: ModelArgs, layer: int) -> dict[str, int]:
    """The shared state a layer reads, as {key: layer that writes it}."""
    ratios = args.compress_ratios
    if layer >= len(ratios) or not ratios[layer]:
        return {}
    kv, index = set(args.kv_source_layer_ids), set(args.index_source_layer_ids)

    def last(match: Callable[[int], bool]) -> Optional[int]:
        return max((j for j in range(layer + 1) if match(j)), default=None)

    reads = {"compress_kv": last(lambda j: j in kv and ratios[j])}
    if layer in index:
        reads["index_k"] = last(lambda j: j in kv and j in index)
        source = args.candidate_source_layer_id
        if 0 <= source < layer and args.candidate_topk_blocks > 0:
            reads["candidates"] = source
    else:
        reads["topk_idx"] = last(lambda j: j in index)
    return {key: source for key, source in reads.items() if source is not None}


def _entries(args: ModelArgs, source: Optional[int], position: int) -> int:
    """The compressed entries of kv source `source` after `position` tokens."""
    return position // args.compress_ratios[source] if source is not None else 0


def _index_keys(args: ModelArgs, layer: int, position: int) -> int:
    """The index keys that index layer `layer` scores after `position` tokens."""
    return _entries(args, _shared_reads(args, layer).get("index_k"), position)


def _window_indices(*, previous: int, length: int, window: int) -> mx.array:
    """The window rows each query attends to, -1 for none. The window holds
    the previous rows, then the new ones."""
    width = min(window, previous + length)
    end = previous + mx.arange(length)
    start = mx.maximum(end - window + 1, 0)
    indices = start[:, None] + mx.arange(width)[None, :]
    return mx.where(indices > end[:, None], -1, indices)


def _layout(
    args: ModelArgs,
    crossing: dict[str, int],
    batch: int,
    length: int,
    start_pos: int,
    dtype: mx.Dtype,
) -> list[tuple[str, tuple[int, ...], mx.Dtype]]:
    """The parts of the message at a stage boundary, as (key, shape, dtype).

    The compressed KV and the index keys have the dtype of the streams, because
    the next stage cannot know the dtype the stage before makes them in.
    """
    end = start_pos + length
    layout = [
        ("streams", (batch, length, args.hc_mult, args.hidden_size), dtype),
        ("pre_mix", (batch, length, args.hc_mult), mx.float32),
    ]
    for key, source in crossing.items():
        if key in _CACHE_FIELDS:
            # Only the new entries: the next stage keeps the earlier ones.
            new = _entries(args, source, end) - _entries(args, source, start_pos)
            width = args.head_dim if key == "compress_kv" else args.index_head_dim
            layout.append((key, (batch, new, width), dtype))
        elif key == "candidates":
            # One flag for each candidate block.
            block = args.candidate_block_size
            blocks = (_index_keys(args, source, end) + block - 1) // block
            layout.append((key, (batch, length, blocks), mx.bool_))
        else:
            topk = min(args.index_topk, _index_keys(args, source, end))
            layout.append((key, (batch, length, topk), mx.int32))
    return layout


def _nbytes(shape: tuple[int, ...], dtype: mx.Dtype) -> int:
    """The bytes of one part in a message, with its padding."""
    size = math.prod(shape) * dtype.size
    return (size + _ALIGN - 1) // _ALIGN * _ALIGN


def _unpack(
    packed: mx.array, layout: list[tuple[str, tuple[int, ...], mx.Dtype]]
) -> dict[str, mx.array]:
    parts = {}
    start = 0
    for key, shape, dtype in layout:
        data = packed[start : start + math.prod(shape) * dtype.size]
        parts[key] = data.reshape(*shape[:-1], shape[-1] * dtype.size).view(dtype)
        start += _nbytes(shape, dtype)
    return parts


def _pack(parts: list[mx.array]) -> mx.array:
    """The bytes of all parts in one array: two sends can run in a different
    order than the two receives on the other rank."""
    data = []
    for part in parts:
        flat = part.view(mx.uint8).reshape(-1)
        pad = _nbytes(part.shape, part.dtype) - flat.size
        data.append(mx.pad(flat, (0, pad)) if pad else flat)
    return mx.concatenate(data)


def _crossing(args: ModelArgs, boundary: int) -> dict[str, int]:
    """The shared state that layers from `boundary` on read from layers before
    it, as {key: layer that writes it}."""
    crossing = {}
    for layer in range(boundary, args.num_hidden_layers):
        for key, source in _shared_reads(args, layer).items():
            if source < boundary:
                crossing[key] = source
    return crossing


class DSparkMarkovHead(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embed = nn.Embedding(args.vocab_size, args.dspark_markov_rank)
        self.head = nn.Linear(args.dspark_markov_rank, args.vocab_size, bias=False)

    def embed_tokens(self, token_ids: mx.array) -> mx.array:
        return self.embed(token_ids)

    def bias(self, markov_embed: mx.array) -> mx.array:
        return self.head(markov_embed)


class DSparkConfidenceHead(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.proj = nn.Linear(
            args.hidden_size + args.dspark_markov_rank, 1, bias=False
        )

    def __call__(self, hidden: mx.array, markov_embed: mx.array) -> mx.array:
        joined = mx.concatenate(
            [hidden.astype(mx.float32), markov_embed.astype(mx.float32)], axis=-1
        )
        return self.proj(joined).squeeze(-1)


class DSparkMTP(nn.Module):
    def __init__(
        self,
        args: ModelArgs,
        *,
        sharding_group: Optional[mx.distributed.Group] = None,
    ):
        super().__init__()
        self.args = args
        n_targets = max(1, len(args.dspark_target_layer_ids))
        self.main_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.main_proj = nn.Linear(
            args.hidden_size * n_targets, args.hidden_size, bias=False
        )
        self.layers = [
            DecoderLayer(args, args.num_hidden_layers + i, is_mtp=True)
            for i in range(args.num_nextn_predict_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.markov_head = DSparkMarkovHead(args)
        self.confidence_head = DSparkConfidenceHead(args)
        self.sharding_group = sharding_group

    def combine_hidden_states(self, aux_hidden_states: list[mx.array]) -> mx.array:
        projected = self.main_proj(mx.concatenate(aux_hidden_states, axis=-1))
        group = self.sharding_group
        if (
            group is not None
            and group.size() > 1
            and projected.shape[-1] != self.args.hidden_size
        ):
            world = group.size()
            gathered = mx.distributed.all_gather(projected, group=group)
            projected = (
                gathered.reshape(world, *projected.shape)
                .moveaxis(0, -2)
                .reshape(*projected.shape[:-1], world * projected.shape[-1])
            )
        return self.main_norm(projected)

    def make_cache(self) -> list[LayerCache]:
        return [LayerCache(self.args.sliding_window) for _ in self.layers]

    def ingest_kv(
        self,
        main_x: mx.array,
        cache: list[LayerCache],
    ) -> None:
        """Append projected target hidden states into every MTP layer's window cache."""
        if main_x.shape[1] == 0:
            return
        start_pos = cache[0].offset
        for layer, layer_cache in zip(self.layers, cache, strict=True):
            layer.self_attn.ingest_window_kv(
                main_x, start_pos=start_pos, cache=layer_cache
            )

    def draft_block(
        self,
        target_model: "Model",
        anchor_ids: mx.array,
        cache: list[LayerCache],
        *,
        main_x: Optional[mx.array] = None,
        num_draft_tokens: Optional[int] = None,
        return_logits: bool = True,
    ) -> tuple[mx.array, Optional[mx.array], mx.array]:
        """Run one parallel DSpark block forward and Markov chain readout.

        Returns ``(draft_token_ids [B, K], logits [B, K, V] | None, confidence_logits [B, K])``.
        """
        if main_x is not None:
            self.ingest_kv(main_x, cache)
        start_pos = cache[0].offset
        block_size = int(self.args.dspark_block_size)
        n_draft = (
            block_size
            if num_draft_tokens is None
            else min(int(num_draft_tokens), block_size)
        )
        batch = int(anchor_ids.shape[0])
        draft_ids = mx.full(
            (batch, block_size), self.args.dspark_noise_token_id, dtype=mx.int32
        )
        draft_ids[:, 0] = anchor_ids.astype(mx.int32)
        emb = target_model.model.embed_tokens(draft_ids)
        streams = mx.broadcast_to(
            emb[:, :, None, :],
            (batch, block_size, self.args.hc_mult, self.args.hidden_size),
        )
        pre_mix = mx.zeros((batch, block_size, self.args.hc_mult), dtype=mx.float32)
        pre_mix[..., 0] = 1.0
        for layer, layer_cache in zip(self.layers, cache, strict=True):
            streams, pre_mix = layer.draft_block(
                streams, pre_mix, start_pos=start_pos, cache=layer_cache
            )
        pre_hidden = collapse(streams, pre_mix)[:, :n_draft, :]
        hidden = self.norm(pre_hidden)

        group = self.sharding_group
        sharded_vocab = (
            group is not None
            and group.size() > 1
            and isinstance(target_model.lm_head, PackedBF16LMHead)
            and self.markov_head.head.weight.shape[0] == target_model.lm_head.local_vocab_size
        )
        prev = anchor_ids.astype(mx.int32)
        out_toks: list[mx.array] = []
        logits_steps: list[mx.array] = []
        markov_embeds: list[mx.array] = []

        if sharded_vocab:
            assert group is not None
            world, rank = group.size(), group.rank()
            local_v = target_model.lm_head.local_vocab_size
            base_local = (
                target_model.lm_head._project_local(
                    hidden.reshape(-1, hidden.shape[-1])
                )
                .reshape(batch, n_draft, local_v)
                .astype(mx.float32)
            )
            for i in range(n_draft):
                m_emb = self.markov_head.embed_tokens(prev)
                markov_embeds.append(m_emb[:, None, :])
                step_local = base_local[:, i, :] + self.markov_head.bias(
                    m_emb
                ).astype(mx.float32)
                if return_logits:
                    gathered = mx.distributed.all_gather(step_local, group=group)
                    step_full = (
                        gathered.reshape(world, batch, local_v)
                        .transpose(1, 0, 2)
                        .reshape(batch, world * local_v)
                    )[:, : self.args.vocab_size]
                    logits_steps.append(step_full[:, None, :])
                    prev = mx.argmax(step_full, axis=-1).astype(mx.int32)
                else:
                    offset = rank * local_v
                    valid = max(0, min(local_v, self.args.vocab_size - offset))
                    if valid == 0:
                        local_max = mx.full((batch,), -float("inf"), dtype=mx.float32)
                        global_idx = mx.full((batch,), offset, dtype=mx.int32)
                    else:
                        active = step_local if valid == local_v else step_local[:, :valid]
                        local_idx = mx.argmax(active, axis=-1).astype(mx.int32)
                        local_max = mx.take_along_axis(
                            active, local_idx[:, None], axis=-1
                        ).squeeze(-1)
                        global_idx = local_idx + offset
                    pair = mx.stack([local_max.view(mx.int32), global_idx], axis=-1)
                    gathered = mx.distributed.all_gather(pair, group=group).reshape(
                        world, batch, 2
                    )
                    scores = gathered[:, :, 0].view(mx.float32)
                    ids_all = gathered[:, :, 1]
                    max_score = mx.max(scores, axis=0, keepdims=True)
                    sentinel = self.args.vocab_size + 1
                    winner = mx.min(
                        mx.where(scores == max_score, ids_all, sentinel), axis=0
                    ).astype(mx.int32)
                    prev = mx.where(winner <= self.args.vocab_size, winner, ids_all[0])
                out_toks.append(prev[:, None])
        else:
            base_logits = target_model.lm_head(hidden).astype(mx.float32)
            if (
                base_logits.shape[-1] != self.args.vocab_size
                and group is not None
                and group.size() > 1
            ):
                world = group.size()
                local_v = base_logits.shape[-1]
                gathered = mx.distributed.all_gather(base_logits, group=group)
                base_logits = (
                    gathered.reshape(world, batch, n_draft, local_v)
                    .transpose(1, 2, 0, 3)
                    .reshape(batch, n_draft, world * local_v)
                )[:, :, : self.args.vocab_size]
            for i in range(n_draft):
                m_emb = self.markov_head.embed_tokens(prev)
                markov_embeds.append(m_emb[:, None, :])
                step_logits = base_logits[:, i, :] + self.markov_head.bias(
                    m_emb
                ).astype(mx.float32)
                if return_logits:
                    logits_steps.append(step_logits[:, None, :])
                prev = mx.argmax(step_logits, axis=-1).astype(mx.int32)
                out_toks.append(prev[:, None])

        markov_stack = mx.concatenate(markov_embeds, axis=1)
        conf_logits = self.confidence_head(pre_hidden, markov_stack)
        return (
            mx.concatenate(out_toks, axis=1),
            mx.concatenate(logits_steps, axis=1) if return_logits else None,
            conf_logits,
        )

    def __call__(
        self,
        main_x: mx.array,
        cache: Optional[list[LayerCache]] = None,
        *,
        input_ids: Optional[mx.array] = None,
    ) -> mx.array:
        batch, length, _ = main_x.shape
        cache = cache or self.make_cache()
        start_pos = cache[0].offset
        previous = 0 if cache[0].window is None else cache[0].window.shape[1]
        window_idx = _window_indices(
            previous=previous, length=length, window=self.args.sliding_window
        )
        window_idx = mx.broadcast_to(window_idx, (batch, *window_idx.shape))
        streams = mx.broadcast_to(
            main_x[:, :, None, :],
            (batch, length, self.args.hc_mult, self.args.hidden_size),
        )
        pre_mix = mx.zeros((batch, length, self.args.hc_mult), dtype=mx.float32)
        pre_mix[..., 0] = 1.0
        shared: dict[str, Optional[mx.array]] = {}
        for layer, layer_cache in zip(self.layers, cache, strict=True):
            streams, pre_mix = layer(
                streams,
                pre_mix,
                start_pos=start_pos,
                window_idx=window_idx,
                cache=layer_cache,
                shared=shared,
                input_ids=input_ids,
            )
        return self.norm(collapse(streams, pre_mix))


class TextModel(PipelineMixin, nn.Module):
    def __init__(
        self,
        args: ModelArgs,
        *,
        tensor_group: Optional[mx.distributed.Group] = None,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        rank = tensor_group.rank() if tensor_group is not None else 0
        world = tensor_group.size() if tensor_group is not None else 1
        geometry: Optional[Geometry] = (
            build_geometry(
                layer_ids=args.engram_layer_ids,
                base_table_size=args.engram_vocab_size,
                compressed_vocab_size=args.engram_compressed_vocab_size,
            )
            if args.has_engram
            else None
        )
        engram_set = set(args.engram_layer_ids)
        self.layers = [
            DecoderLayer(
                args,
                i,
                engram=(
                    ResidentEngram(
                        args,
                        i,
                        geometry=geometry,
                        rank=rank,
                        world_size=world,
                        sharding_group=tensor_group,
                    )
                    if i in engram_set
                    else None
                ),
            )
            for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.args = args
        self._engram_token_map: Optional[mx.array] = None
        self._last_dspark_aux: list[mx.array] = []
        self._capture_dspark_aux_override: bool = False

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[list[LayerCache]] = None,
        *,
        inputs_embeds: Optional[mx.array] = None,
        capture_dspark_aux: bool = False,
    ) -> mx.array:
        h = inputs_embeds if inputs_embeds is not None else self.embed_tokens(inputs)
        batch, length, _ = h.shape
        layers = self.pipeline_layers
        cache = cache or self.make_cache()
        start_pos = cache[0].offset
        # Every layer's window holds the same rows, so all use the same indices.
        previous = 0 if cache[0].window is None else cache[0].window.shape[1]
        window_idx = _window_indices(
            previous=previous, length=length, window=self.args.sliding_window
        )
        window_idx = mx.broadcast_to(window_idx, (batch, *window_idx.shape))

        streams = mx.broadcast_to(
            h[:, :, None, :], (batch, length, self.args.hc_mult, self.args.hidden_size)
        )
        pre_mix = mx.zeros((batch, length, self.args.hc_mult), dtype=mx.float32)
        pre_mix[..., 0] = 1.0
        rank, size = self.pipeline_rank, self.pipeline_size
        shared = {}
        if rank < size - 1:
            streams, pre_mix = self._receive(streams, start_pos, cache[0], shared)

        capture_aux = capture_dspark_aux or self._capture_dspark_aux_override
        target_aux = set(self.args.dspark_target_layer_ids) if capture_aux else set()
        captured_aux: list[mx.array] = []
        for layer, layer_cache in zip(layers, cache, strict=True):
            streams, pre_mix = layer(
                streams,
                pre_mix,
                start_pos=start_pos,
                window_idx=window_idx,
                cache=layer_cache,
                shared=shared,
                input_ids=inputs,
                token_map=self._engram_token_map,
                aux_out=captured_aux if layer.layer_idx in target_aux else None,
            )
        self._last_dspark_aux = captured_aux

        if rank > 0:
            sent = self._send(streams, pre_mix, start_pos, shared)
            streams, pre_mix = mx.depends([streams, pre_mix], sent)
            # Prefill only evaluates the cache, which must still send.
            cache[-1].window = mx.depends(cache[-1].window, sent)
        out = collapse(streams, pre_mix)
        if size > 1:
            # Rank 0 runs the last layers, and every rank needs its output.
            out = mx.distributed.all_gather(out)[:batch]
        return self.norm(out)

    def make_cache(self) -> list[LayerCache]:
        return [LayerCache(self.args.sliding_window) for _ in self.pipeline_layers]

    def _receive(
        self,
        like: mx.array,
        start_pos: int,
        cache: LayerCache,
        shared: dict[str, Optional[mx.array]],
    ) -> tuple[mx.array, mx.array]:
        """Receive the streams and pre_mix, and put the shared state in `shared`."""
        batch, length = like.shape[:2]
        layout = _layout(
            self.args, self._shared_in, batch, length, start_pos, like.dtype
        )
        size = sum(_nbytes(shape, dtype) for _, shape, dtype in layout)
        packed = mx.distributed.recv((size,), mx.uint8, self.pipeline_rank + 1)
        parts = _unpack(packed, layout)
        streams = parts.pop("streams")
        pre_mix = parts.pop("pre_mix")
        for key, part in parts.items():
            if key in _CACHE_FIELDS:
                # The first layer never writes this field, so it keeps the
                # entries of the source in the stage before.
                if part.shape[1]:
                    setattr(cache, key, append(getattr(cache, key), part))
                shared[key] = getattr(cache, key)
            elif key == "candidates":
                keys = _index_keys(self.args, self._shared_in[key], start_pos + length)
                mask = mx.repeat(part, self.args.candidate_block_size, axis=-1)
                shared[key] = mask[..., :keys] if keys else None
            else:
                shared[key] = part
        return streams, pre_mix

    def _send(
        self,
        streams: mx.array,
        pre_mix: mx.array,
        start_pos: int,
        shared: dict[str, Optional[mx.array]],
    ) -> mx.array:
        """Send the streams, pre_mix and the shared state the next stages read."""
        batch, length = streams.shape[:2]
        layout = _layout(
            self.args, self._shared_out, batch, length, start_pos, streams.dtype
        )
        state = {**shared, "streams": streams, "pre_mix": pre_mix}
        parts = []
        for key, shape, dtype in layout:
            part = state.get(key)
            if part is None:
                # Not written yet, so the layout has no entries either.
                part = mx.zeros(shape, dtype)
            elif key in _CACHE_FIELDS:
                # It holds all entries so far; send only the new ones.
                part = part[:, part.shape[1] - shape[1] :]
            elif key == "candidates":
                part = part[..., :: self.args.candidate_block_size]
            if part.shape != shape or part.dtype != dtype:
                raise ValueError(
                    f"The next pipeline stage expects {key} as {dtype} {shape}, "
                    f"not {part.dtype} {part.shape}."
                )
            parts.append(part)
        return mx.distributed.send(_pack(parts), self.pipeline_rank - 1)

    def pipeline(
        self, group: mx.distributed.Group, split: Optional[list[int]] = None
    ) -> None:
        super().pipeline(group, split)
        self._shared_in = _crossing(self.args, self.start_idx)
        self._shared_out = _crossing(self.args, self.end_idx)


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(
        self,
        config: ModelArgs,
        *,
        tensor_group: Optional[mx.distributed.Group] = None,
    ):
        super().__init__()
        self.args = config
        self.model_type = config.model_type
        self._is_tp_sharded = tensor_group is not None and tensor_group.size() > 1
        self.model = TextModel(config, tensor_group=tensor_group)
        if config.hidden_size % 128 == 0:
            self.lm_head: nn.Module = PackedBF16LMHead(
                config.hidden_size, config.vocab_size
            )
            self.lm_head.sharding_group = tensor_group
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.has_vision and config.vision_config is not None:
            self.vision = VisionTower(config.vision_config)
            self.aligner = Aligner(config, config.vision_config)
            self.image_start = mx.zeros((config.hidden_size,), dtype=mx.bfloat16)
            self.image_end = mx.zeros((config.hidden_size,), dtype=mx.bfloat16)
            self.image_newline = mx.zeros((config.hidden_size,), dtype=mx.bfloat16)
        if config.has_dspark:
            self.mtp = DSparkMTP(config, sharding_group=tensor_group)

    def encode_image(self, patches: mx.array, vit_grid: tuple[int, int]) -> mx.array:
        if not self.args.has_vision:
            raise ValueError("Model was initialized without vision_config")
        h, w = vit_grid
        feat = self.vision(patches, h, w)
        return self.aligner(feat, h, w)

    def build_image_span(
        self,
        image_embeds: mx.array,
        types: Any,
    ) -> mx.array:
        """Scatter aligned ViT rows and delimiter embeddings for one image span."""
        parts = []
        img_idx = 0
        for role in list(map(int, types)):
            if role == IMAGE_SLOT:
                parts.append(image_embeds[img_idx : img_idx + 1])
                img_idx += 1
            elif role == IMAGE_START:
                parts.append(self.image_start[None, :])
            elif role == IMAGE_NEW_LINE:
                parts.append(self.image_newline[None, :])
            elif role == IMAGE_END:
                parts.append(self.image_end[None, :])
            else:
                raise ValueError(f"Unknown DeepSeek-V4.1 image role: {role}")
        return mx.concatenate(parts, axis=0)

    def embed_with_images(
        self,
        inputs: mx.array,
        image_spans: list[mx.array],
    ) -> mx.array:
        """Replace ``args.image_token_id`` positions in ``embed_tokens(inputs)``."""
        h = self.model.embed_tokens(inputs)
        if not image_spans:
            return h
        batch, length, dim = h.shape
        flat_ids = inputs.reshape(-1).tolist()
        img_concat = mx.concatenate(image_spans, axis=0).astype(h.dtype)
        flat_h = h.reshape(-1, dim)
        img_slots = [idx for idx, tok in enumerate(flat_ids) if tok == self.args.image_token_id]
        if len(img_slots) != img_concat.shape[0]:
            raise ValueError(
                f"Expected {len(img_slots)} image placeholder tokens in inputs, got {img_concat.shape[0]} spans"
            )
        if img_slots:
            idx_arr = mx.array(img_slots, dtype=mx.int32)
            flat_h[idx_arr] = img_concat
        return flat_h.reshape(batch, length, dim)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[list[LayerCache]] = None,
        *,
        inputs_embeds: Optional[mx.array] = None,
        capture_dspark_aux: bool = False,
    ) -> mx.array:
        hidden = self.model(
            inputs,
            cache,
            inputs_embeds=inputs_embeds,
            capture_dspark_aux=capture_dspark_aux,
        )
        return self.lm_head(hidden)

    @classmethod
    def load_streaming(
        cls,
        model_path: Any,
        config: dict[str, Any],
        *,
        tensor_group: Optional[mx.distributed.Group] = None,
    ) -> "Model":
        return checkpoint.load_streaming(
            cls, model_path, config, tensor_group=tensor_group
        )

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return checkpoint.sanitize(self, weights)

    @property
    def cast_predicate(self) -> Callable[[str], bool]:
        # The reference runtime keeps these in float32.
        keep = (
            "attn_hc.",
            "ffn_hc.",
            "sinks",
            "e_score_correction_bias",
            "bias_vl",
            "compressor.",
            "confidence_head.",
        )

        def predicate(k: str) -> bool:
            return not any(s in k for s in keep)

        return predicate

    def shard(self, group: Optional[mx.distributed.Group] = None) -> None:
        if self._is_tp_sharded:
            return
        group = group or mx.distributed.init()
        size, rank = group.size(), group.rank()
        if size <= 1:
            return
        heads, groups = self.args.num_attention_heads, self.args.o_groups
        if heads % size or groups % size:
            raise ValueError(
                f"Tensor parallelism over {size} ranks needs {size} to divide the "
                f"{heads} attention heads and the {groups} output groups."
            )
        all_layers = list(self.layers) + (
            list(self.mtp.layers) if hasattr(self, "mtp") else []
        )
        for layer in all_layers:
            attn = layer.self_attn
            attn.q_b_proj = shard_linear(attn.q_b_proj, "all-to-sharded", group=group)
            # An output group reads only its own heads, so a rank keeps whole groups.
            shard_inplace(attn.o_a_proj, lambda path, weight: 0, group=group)
            attn.o_b_proj = shard_linear(attn.o_b_proj, "sharded-to-all", group=group)
            attn.num_heads //= size
            attn.o_groups //= size
            attn._group_ids = mx.arange(attn.o_groups)[None]
            attn.sinks = attn.sinks[rank * attn.num_heads : (rank + 1) * attn.num_heads]

            layer.mlp.sharding_group = group
            for mlp in (layer.mlp.experts.switch_mlp, layer.mlp.shared_experts):
                shard_inplace(mlp.gate_proj, "all-to-sharded", group=group)
                shard_inplace(mlp.up_proj, "all-to-sharded", group=group)
                shard_inplace(mlp.down_proj, "sharded-to-all", group=group)

        if isinstance(self.lm_head, PackedBF16LMHead):
            local_v = self.lm_head.vocab_size // size
            if (
                self.lm_head.vocab_size % size == 0
                and self.lm_head.weight.shape[0] == self.lm_head.vocab_size
            ):
                start, end = rank * local_v, (rank + 1) * local_v
                self.lm_head.weight = self.lm_head.weight[start:end]
                if self.lm_head.weight.dtype == mx.uint8:
                    base_off = int(self.lm_head.row_offsets[start].item())
                    end_off = int(self.lm_head.row_offsets[end].item())
                    self.lm_head.row_offsets = (
                        self.lm_head.row_offsets[start : end + 1] - base_off
                    )
                    self.lm_head.exception_entries = (
                        self.lm_head.exception_entries[base_off:end_off]
                        if end_off > base_off
                        else mx.zeros((1,), dtype=mx.int32)
                    )
                self.lm_head.local_vocab_size = local_v
            self.lm_head.sharding_group = group
            self.lm_head.refresh_exception_flag()
        else:
            self.lm_head = shard_linear(self.lm_head, "all-to-sharded", group=group)
        if hasattr(self, "mtp"):
            if (
                self.args.hidden_size % size == 0
                and self.mtp.main_proj.weight.shape[0] == self.args.hidden_size
            ):
                self.mtp.main_proj = shard_linear(
                    self.mtp.main_proj, "all-to-sharded", group=group
                )
            if (
                isinstance(self.lm_head, PackedBF16LMHead)
                and self.lm_head.local_vocab_size * size == self.args.vocab_size
                and self.mtp.markov_head.head.weight.shape[0] == self.args.vocab_size
            ):
                self.mtp.markov_head.head = shard_linear(
                    self.mtp.markov_head.head, "all-to-sharded", group=group
                )
            self.mtp.sharding_group = group
        self._is_tp_sharded = True

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.pipeline_layers

    def make_cache(self) -> list[LayerCache]:
        return self.model.make_cache()
