# Copyright © 2026 Apple Inc.

from dataclasses import dataclass
from typing import Any, Optional, Union

from mlx_lm.models.base import BaseModelArgs

__all__ = [
    "ModelArgs",
]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "deepseek_v41"
    vocab_size: int = 129280
    hidden_size: int = 5120
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    head_dim: int = 512
    q_lora_rank: int = 1280
    qk_rope_head_dim: int = 64
    o_groups: int = 8
    o_lora_rank: int = 1024
    moe_intermediate_size: int = 2304
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    scoring_func: str = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-20

    sliding_window: int = 128
    compress_ratios: tuple[int, ...] = ()
    kv_source_layer_ids: tuple[int, ...] = ()
    index_source_layer_ids: tuple[int, ...] = ()
    compress_rope_theta: float = 160000.0
    candidate_source_layer_id: int = -1
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512

    rope_theta: float = 10000.0
    rope_scaling: Optional[dict[str, Union[float, str]]] = None
    max_position_embeddings: int = 1048576
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    # Resident Engram tables (layers.{1,14})
    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[int, ...] = ()
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 99092

    # Embedded DSpark (mtp.{0,1,2})
    num_nextn_predict_layers: int = 0
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: tuple[int, ...] = ()
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_num_experts_per_tok: int = 3

    # Vision / Multimodal
    image_token_id: int = 129264
    vision_config: Optional[dict[str, Any]] = None

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "ModelArgs":
        merged: dict[str, Any] = {}
        if "text_config" in params:
            merged.update(params["text_config"])
        else:
            merged.update(params)
        for key in ("model_type", "image_token_id", "vision_config"):
            if key in params:
                merged[key] = params[key]
        return super().from_dict(merged)

    def __post_init__(self) -> None:
        self.compress_ratios = tuple(int(x) for x in self.compress_ratios)
        self.kv_source_layer_ids = tuple(int(x) for x in self.kv_source_layer_ids)
        self.index_source_layer_ids = tuple(int(x) for x in self.index_source_layer_ids)
        self.engram_layer_ids = tuple(int(x) for x in self.engram_layer_ids)
        self.engram_num_embeddings = tuple(int(x) for x in self.engram_num_embeddings)
        self.dspark_target_layer_ids = tuple(int(x) for x in self.dspark_target_layer_ids)

    @property
    def has_engram(self) -> bool:
        return bool(self.engram_layer_ids)

    @property
    def has_vision(self) -> bool:
        return self.vision_config is not None

    @property
    def has_dspark(self) -> bool:
        return self.num_nextn_predict_layers > 0 and bool(self.dspark_target_layer_ids)
