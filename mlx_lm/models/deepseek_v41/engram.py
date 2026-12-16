# Copyright © 2026 Apple Inc.

from dataclasses import dataclass
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.models.deepseek_v41.config import ModelArgs
from mlx_lm.models.deepseek_v41.kernels import (
    ENGRAM_HEADS,
    engram_gate,
    engram_hash,
    engram_lookup_dequant,
)

__all__ = [
    "Geometry",
    "ResidentEngram",
    "build_compressed_token_map",
    "build_geometry",
]


@dataclass(frozen=True)
class Geometry:
    """Host-only immutable Engram hash geometry across resident layers."""

    layer_ids: tuple[int, ...]
    primes: tuple[tuple[int, ...], ...]
    offsets: tuple[tuple[int, ...], ...]
    multipliers: tuple[tuple[int, ...], ...]
    num_embeddings: tuple[int, ...]
    compressed_vocab_size: int


def _is_prime_64(n: int) -> bool:
    """Deterministic Miller-Rabin primality test for 0 <= n < 2**64."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def build_geometry(
    *,
    layer_ids: tuple[int, ...] = (1, 14),
    base_table_size: int = 16_000_000,
    compressed_vocab_size: int = 99_092,
) -> Geometry:
    """Generate 2/3/4-gram, eight-head geometry with globally unreused primes."""
    layer_ids = tuple(int(i) for i in layer_ids)
    if (
        not layer_ids
        or len(set(layer_ids)) != len(layer_ids)
        or any(i < 0 for i in layer_ids)
    ):
        raise ValueError("layer_ids must be unique nonnegative actual layer IDs")
    if base_table_size < 2 or not 0 < compressed_vocab_size < (1 << 62):
        raise ValueError("invalid table or compressed vocabulary size")
    seen: set[int] = set()
    primes, offsets, multipliers, totals = [], [], [], []
    bound = max(1, (((1 << 63) - 1) // compressed_vocab_size) // 2)
    for layer in layer_ids:
        sizes = []
        for _ in range(3):
            current = base_table_size - 1
            for _ in range(8):
                current += 1
                while current in seen or not _is_prime_64(current):
                    current += 1
                seen.add(current)
                sizes.append(current)
        cumulative, total = [], 0
        for size in sizes:
            cumulative.append(total)
            total += size
        if total * 256 > (1 << 63) - 1:
            raise ValueError("table extent exceeds signed int64 indexing")
        rng = np.random.Generator(np.random.PCG64(10007 * layer))
        values = rng.integers(0, bound, size=4, dtype=np.int64) * 2 + 1
        primes.append(tuple(sizes))
        offsets.append(tuple(cumulative))
        multipliers.append(tuple(int(v) for v in values))
        totals.append(total)
    return Geometry(
        layer_ids=layer_ids,
        primes=tuple(primes),
        offsets=tuple(offsets),
        multipliers=tuple(multipliers),
        num_embeddings=tuple(totals),
        compressed_vocab_size=compressed_vocab_size,
    )


def build_compressed_token_map(tokenizer: Any) -> tuple[list[int], int]:
    """Compress vocabulary tokens using DeepSeek-V4.1's raw-decode normalization."""
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    vocab_size = (
        len(tokenizer) if hasattr(tokenizer, "__len__") else backend.get_vocab_size()
    )
    keys: dict[str, int] = {}
    lookup: list[int] = []
    for token_id in range(vocab_size):
        text = backend.decode([token_id], skip_special_tokens=False)
        key = (
            backend.id_to_token(token_id)
            if "\ufffd" in text
            else normalizer.normalize_str(text) or text
        )
        if key not in keys:
            keys[key] = len(keys)
        lookup.append(keys[key])
    return lookup, len(keys)


class _EngramEmbedTable(nn.Module):
    """Holds compacted FP8+UE8M0 Engram rows as MLX parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = mx.zeros((1, 256), dtype=mx.uint8)
        self.scale = mx.zeros((1, 8), dtype=mx.uint8)


class ResidentEngram(nn.Module):
    """Unified-memory-resident column-sharded Engram layer for DeepSeek-V4.1."""

    def __init__(
        self,
        args: ModelArgs,
        layer_id: int,
        *,
        geometry: Optional[Geometry] = None,
        rank: int = 0,
        world_size: int = 1,
        sharding_group: Optional[mx.distributed.Group] = None,
    ) -> None:
        super().__init__()
        if (args.engram_max_ngram_size, args.engram_n_heads, args.engram_head_dim) != (
            4,
            8,
            256,
        ):
            raise ValueError(
                "V4.1 Engram requires 4-gram, 8-head, head_dim=256 geometry"
            )
        if ENGRAM_HEADS % world_size != 0:
            raise ValueError(
                f"TP world_size={world_size} must divide {ENGRAM_HEADS} Engram columns"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"Invalid rank {rank} for world_size={world_size}")

        self.layer_id = int(layer_id)
        self.hidden_size = args.hidden_size
        self.hc_mult = args.hc_mult
        self.eps = args.rms_norm_eps
        self.sharding_group = sharding_group
        self._norm_weights_cache: tuple[int, int, mx.array] | None = None

        geom = geometry or build_geometry(
            layer_ids=args.engram_layer_ids,
            base_table_size=args.engram_vocab_size,
            compressed_vocab_size=args.engram_compressed_vocab_size,
        )
        self.layer_hash_index = geom.layer_ids.index(self.layer_id)
        if (
            args.engram_num_embeddings
            and self.layer_hash_index < len(args.engram_num_embeddings)
            and geom.num_embeddings[self.layer_hash_index]
            != args.engram_num_embeddings[self.layer_hash_index]
        ):
            raise ValueError(
                f"Engram layer {layer_id} table size {geom.num_embeddings[self.layer_hash_index]} "
                f"does not match config {args.engram_num_embeddings[self.layer_hash_index]}"
            )

        self.global_primes = geom.primes[self.layer_hash_index]
        self.global_offsets = geom.offsets[self.layer_hash_index]
        self.global_rows = geom.num_embeddings[self.layer_hash_index]
        self.local_cols = tuple(range(rank, ENGRAM_HEADS, world_size))
        local_primes = [self.global_primes[c] for c in self.local_cols]
        local_offsets = []
        running = 0
        for p in local_primes:
            local_offsets.append(running)
            running += p
        self.local_rows = running

        # Leading underscore keeps constant metadata buffers out of parameter dict.
        self._multipliers = mx.array(
            geom.multipliers[self.layer_hash_index], dtype=mx.int64
        )
        self._primes = mx.array(local_primes, dtype=mx.int64)
        self._offsets = mx.array(local_offsets, dtype=mx.int64)
        self._col_ids = mx.array(self.local_cols, dtype=mx.int32)

        self.embed = _EngramEmbedTable()
        self.q_weight = mx.zeros((self.hc_mult, self.hidden_size), dtype=mx.bfloat16)
        self.k_weight = mx.zeros((self.hc_mult, self.hidden_size), dtype=mx.bfloat16)
        self.wkv = nn.Linear(
            len(self.local_cols) * args.engram_head_dim,
            (self.hc_mult + 1) * self.hidden_size,
            bias=False,
        )

    def __call__(
        self,
        streams: mx.array,
        input_ids: mx.array,
        cache: Any,
        *,
        token_map: mx.array,
    ) -> mx.array:
        batch, length, hc_mult, hidden = streams.shape
        if length == 0:
            return streams

        flat_ids = input_ids.reshape(-1).astype(mx.int32)
        packed_starts = getattr(cache, "engram_cu_seqlens", None)
        packed_history = getattr(cache, "engram_history_batch", None)
        if packed_starts is not None and packed_history is not None:
            starts = packed_starts
            history = packed_history
        else:
            starts = mx.arange(batch + 1, dtype=mx.int32) * length
            if cache.engram_history is None or cache.engram_history.shape != (batch, 3):
                history = mx.full((batch, 3), -1, dtype=mx.int32)
            else:
                history = cache.engram_history
            combined = mx.concatenate([history, input_ids.astype(mx.int32)], axis=1)
            cache.engram_history = combined[:, -3:]

        row_ids = engram_hash(
            flat_ids,
            starts,
            history,
            token_map,
            self._multipliers,
            self._primes,
            self._offsets,
            self._col_ids,
        )

        local_rows = engram_lookup_dequant(self.embed.weight, self.embed.scale, row_ids)
        kv = self.wkv(local_rows)
        if self.sharding_group is not None and self.sharding_group.size() > 1:
            kv = mx.distributed.all_sum(kv, group=self.sharding_group)
        q_w, k_w = self.q_weight, self.k_weight
        cache = self._norm_weights_cache
        if cache is not None and cache[0] == id(q_w) and cache[1] == id(k_w):
            norm_weights = cache[2]
        else:
            norm_weights = q_w.astype(mx.float32) * k_w.astype(mx.float32)
            self._norm_weights_cache = (id(q_w), id(k_w), norm_weights)
        gated = engram_gate(
            streams.reshape(batch * length, hc_mult, hidden),
            kv,
            norm_weights,
            flat_ids,
            eps=self.eps,
        )
        return gated.reshape(batch, length, hc_mult, hidden)
