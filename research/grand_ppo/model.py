"""Spatial UNet/ResNet Actor-Critic with 64x64 pointer head and auxiliary outcome heads."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.independent.orders import MAX_CORPS
from .obs import GRID_SIZE, N_CELLS, N_GLOBAL_FEATURES, N_MODES, N_SPATIAL_CHANNELS


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.g1 = nn.GroupNorm(8, channels)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.g2 = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.g1(self.c1(x)))
        h = self.g2(self.c2(h))
        return F.silu(x + h)


class GrandSpatialActorCritic(nn.Module):
    """Downsample-upsample spatial policy & value network for 64x64 Clausewitz II.

    Produces:
      - actor_logits: [B, 1 + MAX_CORPS] (0 = STOP, 1..16 = corps slot)
      - mode_logits(actor_emb): [B, 7]
      - target_logits(actor_emb): [B, 4096] via 64x64 spatial dot-product pointer
      - value: [B] scalar terminal return estimate in [-1, 1]
      - aux_margin: [B] predicted normalized final score margin
      - aux_collapse: [B] logit for own army collapse
    """

    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.width = width
        # Fixed 2D coordinate channels appended to spatial input
        ys = torch.linspace(-1.0, 1.0, GRID_SIZE)
        xs = torch.linspace(-1.0, 1.0, GRID_SIZE)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coords", torch.stack([xx, yy], dim=0), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(N_SPATIAL_CHANNELS + 2, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.SiLU(),
        )
        self.enc64 = ResBlock(width)
        self.down32 = nn.Conv2d(width, width, 3, stride=2, padding=1, bias=False)
        self.enc32 = ResBlock(width)
        self.down16 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1, bias=False)
        self.enc16 = ResBlock(width * 2)
        self.down8 = nn.Conv2d(width * 2, width * 2, 3, stride=2, padding=1, bias=False)
        self.enc8 = ResBlock(width * 2)

        self.glob_mlp = nn.Sequential(
            nn.Linear(N_GLOBAL_FEATURES, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width * 2),
            nn.SiLU(),
        )
        # Upsample back to 64x64 with skip connections for crisp target pointer
        self.up16 = nn.Conv2d(width * 4, width * 2, 1)
        self.dec16 = ResBlock(width * 2)
        self.up32 = nn.Conv2d(width * 3, width, 1)
        self.dec32 = ResBlock(width)
        self.up64 = nn.Conv2d(width * 2, width, 1)
        self.dec64 = ResBlock(width)

        self.spatial_key = nn.Conv2d(width, width, 1)
        self.corps_embed = nn.Embedding(MAX_CORPS, width)

        ctx_dim = width * 4  # pooled 8x8 (2w) + glob (2w)
        self.stop_head = nn.Linear(ctx_dim, 1)
        self.corps_scorer = nn.Sequential(
            nn.Linear(ctx_dim + width * 2, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        self.actor_ctx = nn.Sequential(
            nn.Linear(ctx_dim + width * 2, width),
            nn.SiLU(),
        )
        self.mode_head = nn.Linear(width, N_MODES)
        self.target_query = nn.Linear(width, width)

        # Value & KataGo-style auxiliary outcome heads
        self.value_trunk = nn.Sequential(
            nn.Linear(ctx_dim, width * 2),
            nn.SiLU(),
        )
        self.value_head = nn.Linear(width * 2, 1)
        self.margin_head = nn.Linear(width * 2, 1)
        self.collapse_head = nn.Linear(width * 2, 1)

    def encode(self, spatial: torch.Tensor, glob: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = spatial.shape[0]
        coords = self.coords.unsqueeze(0).expand(B, -1, -1, -1)
        x = torch.cat([spatial, coords], dim=1)
        h64 = self.enc64(self.stem(x))
        h32 = self.enc32(self.down32(h64))
        h16 = self.enc16(self.down16(h32))
        h8 = self.enc8(self.down8(h16))

        g = self.glob_mlp(glob)
        pooled = h8.mean(dim=(-2, -1))
        ctx = torch.cat([pooled, g], dim=-1)  # [B, 4w]

        u16 = F.interpolate(h8, size=(16, 16), mode="bilinear", align_corners=False)
        d16 = self.dec16(self.up16(torch.cat([u16, h16], dim=1)))
        u32 = F.interpolate(d16, size=(32, 32), mode="bilinear", align_corners=False)
        d32 = self.dec32(self.up32(torch.cat([u32, h32], dim=1)))
        u64 = F.interpolate(d32, size=(64, 64), mode="bilinear", align_corners=False)
        d64 = self.dec64(self.up64(torch.cat([u64, h64], dim=1)))
        return ctx, d64

    def _gather_corps_feats(self, d64: torch.Tensor, corps_pos: torch.Tensor) -> torch.Tensor:
        """Gather spatial features at each corps lead hex: [B, MAX_CORPS, 2*width]."""
        B, W, H, Wd = d64.shape
        flat = d64.view(B, W, H * Wd)  # [B, width, 4096]
        idx = corps_pos.clamp(0, N_CELLS - 1).unsqueeze(1).expand(B, W, MAX_CORPS)
        pos_feat = torch.gather(flat, 2, idx).transpose(1, 2)  # [B, MAX_CORPS, width]
        slot_ids = torch.arange(MAX_CORPS, device=d64.device).unsqueeze(0).expand(B, -1)
        slot_feat = self.corps_embed(slot_ids)
        return torch.cat([pos_feat, slot_feat], dim=-1)  # [B, MAX_CORPS, 2*width]

    def forward_heads(
        self,
        spatial: torch.Tensor,
        glob: torch.Tensor,
        corps_pos: torch.Tensor,
        corps_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        ctx, d64 = self.encode(spatial, glob)
        c_feats = self._gather_corps_feats(d64, corps_pos)  # [B, MAX_CORPS, 2w]
        ctx_exp = ctx.unsqueeze(1).expand(-1, MAX_CORPS, -1)
        corps_logits = self.corps_scorer(torch.cat([ctx_exp, c_feats], dim=-1)).squeeze(-1)
        stop_logit = self.stop_head(ctx)
        actor_logits = torch.cat([stop_logit, corps_logits], dim=-1)
        actor_logits = actor_logits.masked_fill(~corps_mask, -1e9)

        v_feat = self.value_trunk(ctx)
        value = torch.tanh(self.value_head(v_feat).squeeze(-1))
        aux_margin = self.margin_head(v_feat).squeeze(-1)
        aux_collapse = self.collapse_head(v_feat).squeeze(-1)
        return dict(
            ctx=ctx,
            d64=d64,
            c_feats=c_feats,
            actor_logits=actor_logits,
            value=value,
            aux_margin=aux_margin,
            aux_collapse=aux_collapse,
        )

    def mode_and_target_logits(
        self,
        ctx: torch.Tensor,
        d64: torch.Tensor,
        c_feats: torch.Tensor,
        actor_choice: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Condition mode & 64x64 spatial target pointer on selected corps."""
        B = ctx.shape[0]
        slot = (actor_choice - 1).clamp(0, MAX_CORPS - 1)
        sel_feat = c_feats[torch.arange(B, device=ctx.device), slot]  # [B, 2w]
        act_h = self.actor_ctx(torch.cat([ctx, sel_feat], dim=-1))  # [B, w]
        mode_logits = self.mode_head(act_h)  # [B, 7]
        q = self.target_query(act_h)  # [B, w]
        keys = self.spatial_key(d64).view(B, self.width, N_CELLS)  # [B, w, 4096]
        target_logits = torch.bmm(q.unsqueeze(1), keys).squeeze(1) / math.sqrt(self.width)
        return mode_logits, target_logits
