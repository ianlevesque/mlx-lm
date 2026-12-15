# Copyright © 2026 Apple Inc.

import math
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.models.deepseek_v41.config import ModelArgs
from mlx_lm.models.deepseek_v41.kernels import IMAGE_SENTINEL

__all__ = [
    "IMAGE_END",
    "IMAGE_NEW_LINE",
    "IMAGE_SLOT",
    "IMAGE_START",
    "Aligner",
    "VisionTower",
    "preprocess_image",
]

IMAGE_START, IMAGE_SLOT, IMAGE_NEW_LINE, IMAGE_END = range(4)


def _solve_resize_ratio(
    height: int,
    width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int]:
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(
        math.floor(max_w_float) * cell / width,
        math.floor(max_h_float) * cell / height,
    )
    return (
        math.floor(height * beta / patch_size) * patch_size,
        math.floor(width * beta / patch_size) * patch_size,
    )


def preprocess_image(
    image: Any, vision_config: dict[str, Any]
) -> tuple[mx.array, tuple[int, int], tuple[int, int], np.ndarray]:
    """Convert PIL image into normalized BF16 ViT patches, grids, and role types."""
    from PIL import ImageOps

    p = int(vision_config.get("patch_size", 14))
    ratio = int(vision_config.get("downsample_ratio", 3))
    max_tokens = int(vision_config.get("max_image_tokens", 1024))
    min_pixels = int(vision_config.get("min_pixels", 295936))
    max_wh_ratio = vision_config.get("max_wh_ratio", None)

    image = image.convert("RGB")
    width, height = image.size
    if max_wh_ratio is not None and width > height * max_wh_ratio:
        width = int(height * max_wh_ratio)
    if 0 < width * height < min_pixels:
        scale = (min_pixels / (width * height)) ** 0.5
        width = int(width * scale)
        height = int(height * scale)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    n_llm_h = math.ceil((best_height // p) / ratio)
    n_llm_w = math.ceil((best_width // p) / ratio)
    if n_llm_h * (n_llm_w + 1) + 2 > max_tokens:
        best_height, best_width = _solve_resize_ratio(
            height, width, p, ratio, max_tokens
        )
        n_llm_h = math.ceil((best_height // p) / ratio)
        n_llm_w = math.ceil((best_width // p) / ratio)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    if max_wh_ratio is not None and image.width >= max_wh_ratio * image.height:
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
    pixels = np.asarray(image, dtype=np.uint8)
    patches_np = np.ascontiguousarray(
        pixels.reshape(n_vit_h, p, n_vit_w, p, 3)
        .transpose(0, 2, 4, 1, 3)
        .reshape(n_vit_h * n_vit_w, 3 * p * p)
    )
    patches_f = ((patches_np.astype(np.float32) / 255.0) - 0.5) / 0.5
    patches = mx.array(patches_f).astype(mx.bfloat16)
    types = [IMAGE_START]
    types += ([IMAGE_SLOT] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return patches, (n_vit_h, n_vit_w), (n_llm_h, n_llm_w), np.array(types, dtype=np.int32)


def _apply_vision_2d_rope(
    q: mx.array,
    k: mx.array,
    *,
    height: int,
    width: int,
    inv_freq: mx.array,
) -> tuple[mx.array, mx.array]:
    """2-D split-half RoPE matching DeepSeek-V4.1's ViT kernel."""
    rows = height * width
    head_dim = q.shape[-1]
    half = head_dim // 2
    quarter = head_dim // 4

    pos_r = mx.arange(rows, dtype=mx.float32) // width
    pos_c = mx.arange(rows, dtype=mx.float32) % width
    ang_r = pos_r[:, None] * inv_freq[None, :]
    ang_c = pos_c[:, None] * inv_freq[None, :]
    angles = mx.concatenate([ang_r, ang_c], axis=-1)[:, None, :]  # [rows, 1, half]
    cos = mx.cos(angles)
    sin = mx.sin(angles)

    def rotate(x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        x1 = xf[..., :half]
        x2 = xf[..., half:]
        return mx.concatenate(
            [x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1
        ).astype(x.dtype)

    return rotate(q), rotate(k)


class _PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * patch_size * patch_size, hidden_size, bias=True)

    def __call__(self, patches: mx.array) -> mx.array:
        return self.proj(patches)


class _VisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.wqkv = nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        self.wo = nn.Linear(hidden_size, hidden_size, bias=True)

    def __call__(
        self,
        x: mx.array,
        *,
        height: int,
        width: int,
        inv_freq: mx.array,
    ) -> mx.array:
        rows = x.shape[0]
        qkv = self.wqkv(x)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(rows, self.num_heads, self.head_dim)
        k = k.reshape(rows, self.num_heads, self.head_dim)
        v = v.reshape(rows, self.num_heads, self.head_dim)
        q, k = _apply_vision_2d_rope(
            q, k, height=height, width=width, inv_freq=inv_freq
        )
        # Bidirectional full attention across one image's patches.
        attn = mx.fast.scaled_dot_product_attention(
            q.transpose(1, 0, 2)[None],
            k.transpose(1, 0, 2)[None],
            v.transpose(1, 0, 2)[None],
            scale=self.head_dim**-0.5,
        )
        out = attn[0].transpose(1, 0, 2).reshape(rows, -1)
        return self.wo(out)


class _VisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        gate, up = mx.split(self.w1(x), 2, axis=-1)
        return self.w2(nn.silu(gate) * up)


class _VisionBlock(nn.Module):
    def __init__(
        self, hidden_size: int, num_heads: int, intermediate_size: int
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=1e-6)
        self.attn = _VisionAttention(hidden_size, num_heads)
        self.norm2 = nn.RMSNorm(hidden_size, eps=1e-6)
        self.mlp = _VisionMLP(hidden_size, intermediate_size)

    def __call__(
        self,
        x: mx.array,
        *,
        height: int,
        width: int,
        inv_freq: mx.array,
    ) -> mx.array:
        x = x + self.attn(self.norm1(x), height=height, width=width, inv_freq=inv_freq)
        return x + self.mlp(self.norm2(x))


class VisionTower(nn.Module):
    """DeepSeek-V4.1 32-layer BF16 Vision Transformer with 2D RoPE."""

    def __init__(self, vision_config: dict[str, Any]) -> None:
        super().__init__()
        self.hidden_size = int(vision_config.get("hidden_size", 1024))
        self.num_heads = int(vision_config.get("num_attention_heads", 16))
        self.intermediate_size = int(vision_config.get("intermediate_size", 2816))
        self.num_layers = int(vision_config.get("num_hidden_layers", 32))
        self.patch_size = int(vision_config.get("patch_size", 14))
        self.rope_theta = float(vision_config.get("rope_theta", 10000.0))

        self.patch_embed = _PatchEmbed(self.patch_size, self.hidden_size)
        self.blocks = [
            _VisionBlock(self.hidden_size, self.num_heads, self.intermediate_size)
            for _ in range(self.num_layers)
        ]
        self.norm = nn.RMSNorm(self.hidden_size, eps=1e-6)

        head_dim = self.hidden_size // self.num_heads
        self._inv_freq = 1.0 / (
            self.rope_theta
            ** (mx.arange(0, head_dim // 2, 2, dtype=mx.float32) / (head_dim // 2))
        )

    def __call__(self, patches: mx.array, height: int, width: int) -> mx.array:
        x = self.patch_embed(patches.reshape(height * width, -1))
        for block in self.blocks:
            x = block(x, height=height, width=width, inv_freq=self._inv_freq)
        return self.norm(x)


class Aligner(nn.Module):
    """Spatial 3x3 channel-major merger + GELU MLP projecting ViT -> LLM hidden."""

    def __init__(self, args: ModelArgs, vision_config: dict[str, Any]) -> None:
        super().__init__()
        self.ratio = int(vision_config.get("downsample_ratio", 3))
        v_dim = int(vision_config.get("hidden_size", 1024))
        self.w1 = nn.Linear(v_dim * self.ratio * self.ratio, args.hidden_size, bias=True)
        self.w2 = nn.Linear(args.hidden_size, args.hidden_size, bias=True)

    def __call__(self, x: mx.array, height: int, width: int) -> mx.array:
        r = self.ratio
        c = x.shape[-1]
        grid = x.reshape(height, width, c)
        pad_h = (-height) % r
        pad_w = (-width) % r
        if pad_h or pad_w:
            grid = mx.pad(grid, [(0, pad_h), (0, pad_w), (0, 0)])
        mh = (height + pad_h) // r
        mw = (width + pad_w) // r
        # Channel-major merge: out[..., c * r^2 + ki * r + kj] = x[i*r + ki, j*r + kj, c]
        blocks = grid.reshape(mh, r, mw, r, c).transpose(0, 2, 4, 1, 3)
        merged = blocks.reshape(mh * mw, c * r * r)
        return self.w2(nn.gelu(self.w1(merged)))
