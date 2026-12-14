"""Spatially-grounded Qwen3.5-4B Actor-Critic with 2D visual pointer head.

Replaces v1's blind `nn.Linear(32, 4096)` target head with a 2D spatial decoder
over Qwen's 12x12 visual token grid (extracted from the final language layer
hidden states so every spatial patch has attended to both the board pixels and
the rules/corps text briefing), fused with fixed 2D coordinates and queried via
scaled dot-product attention by each actor slot. Also adds Value & Margin heads.
"""
from __future__ import annotations

import math
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_vlm.trainer.peft.adapter_utils import linear_to_lora_layers
from mlx_vlm.utils import prepare_inputs

from clausewitz.llm.vision import MLXVLMStaffBackend
from research.independent.qwen import SLOTS, resolve_source
from .observation import RULES_V2, draw_v2, prompt_v2
from .orders import CELLS, HORIZON

GRID_OUT = 64
SPATIAL_DIM = 32


def _make_coord_grid(size: int = GRID_OUT) -> mx.array:
    """Fixed 2D sinusoidal + normalized coordinate features [1, size, size, 6]."""
    lin = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    feats = np.stack(
        [
            xx,
            yy,
            np.sin(math.pi * xx),
            np.cos(math.pi * xx),
            np.sin(math.pi * yy),
            np.cos(math.pi * yy),
        ],
        axis=-1,
    )
    return mx.array(feats[None, ...])


def _bilinear_resize_nhwc(x: mx.array, out_h: int, out_w: int) -> mx.array:
    """Differentiable bilinear resize for NHWC tensors in pure MLX."""
    b, h, w, c = x.shape
    ys = mx.linspace(0.0, float(h - 1), out_h)
    xs = mx.linspace(0.0, float(w - 1), out_w)
    y0 = mx.floor(ys).astype(mx.int32)
    x0 = mx.floor(xs).astype(mx.int32)
    y1 = mx.minimum(y0 + 1, h - 1)
    x1 = mx.minimum(x0 + 1, w - 1)
    wy = (ys - y0.astype(mx.float32))[None, :, None, None]
    wx = (xs - x0.astype(mx.float32))[None, None, :, None]

    # Gather rows then columns: [B, out_h, w, C] -> [B, out_h, out_w, C]
    r0 = mx.take(x, y0, axis=1)
    r1 = mx.take(x, y1, axis=1)
    top = (1.0 - wx) * mx.take(r0, x0, axis=2) + wx * mx.take(r0, x1, axis=2)
    bot = (1.0 - wx) * mx.take(r1, x0, axis=2) + wx * mx.take(r1, x1, axis=2)
    return (1.0 - wy) * top + wy * bot


class SpatialPointerDecoder(nn.Module):
    """Decodes Qwen's 12x12 visual token grid into a 64x64x32 spatial key map."""

    def __init__(self, hidden_size: int, key_dim: int = SPATIAL_DIM) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, 64, bias=True)
        self.conv1 = nn.Conv2d(64, 48, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(48 + 6, key_dim, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(key_dim, key_dim, kernel_size=1)
        self._coords = _make_coord_grid(GRID_OUT)

    def __call__(self, vis_grid: mx.array) -> mx.array:
        # vis_grid: [1, gh, gw, hidden_size]
        x = nn.silu(self.proj(vis_grid))
        x = _bilinear_resize_nhwc(x, 32, 32)
        x = nn.silu(self.conv1(x))
        x = _bilinear_resize_nhwc(x, GRID_OUT, GRID_OUT)
        x = mx.concatenate([x, self._coords], axis=-1)
        x = nn.silu(self.conv2(x))
        x = self.conv3(x)  # [1, 64, 64, key_dim]
        return x.reshape(CELLS, -1)  # [4096, key_dim]


class ActorCriticV2(nn.Module):
    def __init__(self, base, lora_layers: int = 4, lora_rank: int = 8) -> None:
        super().__init__()
        self.base = base
        self.image_token_index = int(base.config.image_token_index)
        base.freeze()
        linear_to_lora_layers(
            base.language_model,
            lora_layers,
            {"rank": lora_rank, "scale": float(lora_rank * 2), "dropout": 0.0},
        )
        base.vision_tower.merger.unfreeze()
        width = int(base.language_model.args.hidden_size)

        # Policy heads
        self.kind = nn.Linear(width, 3, bias=True)
        self.actor = nn.Linear(width, SLOTS, bias=True)
        self.features = nn.Linear(width, SLOTS * SPATIAL_DIM, bias=True)
        self.mode = nn.Linear(SPATIAL_DIM, 7, bias=True)
        self.later = nn.Linear(SPATIAL_DIM, 2, bias=True)
        self.date = nn.Linear(SPATIAL_DIM, HORIZON, bias=True)
        self.target_query = nn.Linear(SPATIAL_DIM, SPATIAL_DIM, bias=False)
        self.spatial_decoder = SpatialPointerDecoder(width, SPATIAL_DIM)

        # Value & auxiliary score-margin heads
        self.val_fc1 = nn.Linear(width, 128, bias=True)
        self.val_out = nn.Linear(128, 1, bias=True)
        self.margin_out = nn.Linear(128, 1, bias=True)
        self.eval()

    def __call__(self, batch: dict) -> dict[str, mx.array]:
        ids, mask = batch["input_ids"], batch["attention_mask"]
        emb = self.base.get_input_embeddings(
            ids,
            batch["pixel_values"],
            mask=mask,
            image_grid_thw=batch["image_grid_thw"],
        )
        lm = self.base.language_model
        h_all = lm.model(
            ids,
            inputs_embeds=emb.inputs_embeds,
            mask=mask,
            position_ids=emb.position_ids,
        ).astype(mx.float32)

        # Final text+vision summary token
        h = h_all[:, -1, :]
        h = h * mx.rsqrt(mx.mean(h * h, axis=-1, keepdims=True) + 1e-6)

        # Extract the contiguous 2D visual token grid (12x12 = 144 tokens for 384x384)
        vis_start = int(batch["vis_start"])
        vis_h = int(batch["vis_h"])
        vis_w = int(batch["vis_w"])
        vis_tokens = h_all[:, vis_start : vis_start + vis_h * vis_w, :]
        vis_tokens = vis_tokens * mx.rsqrt(mx.mean(vis_tokens * vis_tokens, axis=-1, keepdims=True) + 1e-6)
        vis_grid = vis_tokens.reshape(1, vis_h, vis_w, -1)
        spatial_keys = self.spatial_decoder(vis_grid)  # [4096, 32]

        features = mx.tanh(self.features(h).reshape(SLOTS, SPATIAL_DIM))  # [SLOTS, 32]
        queries = self.target_query(features)  # [SLOTS, 32]
        target_logits = (queries @ spatial_keys.T) / math.sqrt(SPATIAL_DIM)  # [SLOTS, 4096]

        v_h = nn.silu(self.val_fc1(h))
        value = mx.tanh(self.val_out(v_h)).reshape(())
        aux_margin = self.margin_out(v_h).reshape(())

        return dict(
            kind=self.kind(h),
            actor=self.actor(h),
            mode=self.mode(features),
            target=target_logits,
            later=self.later(features),
            date=self.date(features),
            value=value,
            aux_margin=aux_margin,
        )


def load_v2(seed: int = 511, lora_layers: int = 4, lora_rank: int = 8):
    mx.random.seed(seed)
    backend = MLXVLMStaffBackend(resolve_source())
    model = ActorCriticV2(backend.model, lora_layers=lora_layers, lora_rank=lora_rank)
    mx.eval(model.parameters())
    counts: dict[str, int] = {}
    for k, a in tree_flatten(model.trainable_parameters()):
        if k.startswith("base.vision_tower.merger."):
            group = "projector"
        elif k.startswith("base.language_model.") and "lora_" in k:
            group = "lora"
        elif not k.startswith("base."):
            group = "heads"
        else:
            raise ValueError(k)
        counts[group] = counts.get(group, 0) + a.size
    assert set(counts) == {"projector", "lora", "heads"}
    return backend, model, counts


def inputs_v2(backend, obs: dict, terrain: np.ndarray, limit: int, board_mode: str = "intact", seed: int = 0) -> dict:
    img = draw_v2(obs, terrain, board_mode=board_mode, seed=seed)
    batch = prepare_inputs(
        backend.processor,
        images=[img],
        prompts=backend.format_prompt(RULES_V2, prompt_v2(obs, limit), 1),
        image_token_index=backend.model.config.image_token_index,
        return_tensors="mlx",
    )
    ids_np = np.asarray(batch["input_ids"][0])
    img_pos = np.flatnonzero(ids_np == int(backend.model.config.image_token_index))
    thw = np.asarray(batch["image_grid_thw"][0])
    merge = int(getattr(backend.model.config.vision_config, "spatial_merge_size", 2))
    vis_h = int(thw[1]) // merge
    vis_w = int(thw[2]) // merge
    if len(img_pos) != vis_h * vis_w or int(img_pos[-1] - img_pos[0] + 1) != len(img_pos):
        raise ValueError(f"Expected contiguous {vis_h}x{vis_w} visual tokens, got {len(img_pos)}")
    batch["vis_start"] = int(img_pos[0])
    batch["vis_h"] = vis_h
    batch["vis_w"] = vis_w
    return batch
