"""Spatial Hex-CNN + Transformer Actor-Critic with FiLM Doctrine Conditioning and plasticity probes."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from clausewitz.doctrine import DOCTRINE_DIM
from clausewitz.game import N_ACTIONS
from clausewitz.hexgrid import COLS, N_HEX, ROWS
from clausewitz.obs import GLOBAL_DIM, OBS_CHANNELS


class _ResConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.relu(x + h)


class _TransformerLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_model * 2)
        self.ff2 = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        h2 = F.relu(self.ff1(self.norm2(x)))
        return x + self.ff2(h2)


class HexPolicyNet(nn.Module):
    """Spatial-Transformer Actor-Critic over the 12x12 hex board (144 spatial + 1 HOLD action).

    Supports:
    - Exact invalid-action logit masking before categorical sampling / log-prob computation.
    - Optional FiLM doctrine conditioning (`condition_on_doctrine=True`) for doctrine-aware CRL.
    - Built-in plasticity probes: Dormant Neuron Ratio (ReDo, Sokar et al. 2023) and
      effective feature rank (Kumar et al. 2021) on the shared trunk representation.
    """

    def __init__(
        self,
        d_model: int = 96,
        n_transformer_layers: int = 2,
        n_heads: int = 4,
        condition_on_doctrine: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.condition_on_doctrine = condition_on_doctrine

        # Local spatial feature extractor over 12x12 board
        self.stem = nn.Sequential(
            nn.Conv2d(OBS_CHANNELS, d_model, kernel_size=3, padding=1),
            nn.GroupNorm(8, d_model),
            nn.ReLU(),
        )
        self.res1 = _ResConvBlock(d_model)
        self.res2 = _ResConvBlock(d_model)

        # Learned 2D positional embeddings for the 144 hexes
        self.pos_embed = nn.Parameter(torch.randn(1, N_HEX, d_model) * 0.02)

        # Global telemetry + optional doctrine FiLM modulation
        self.global_proj = nn.Sequential(
            nn.Linear(GLOBAL_DIM, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        if condition_on_doctrine:
            self.doctrine_film = nn.Sequential(
                nn.Linear(DOCTRINE_DIM, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model * 2),
            )
            # Zero-init FiLM delta so conditioning starts cleanly near identity
            nn.init.zeros_(self.doctrine_film[-1].weight)
            nn.init.zeros_(self.doctrine_film[-1].bias)
        else:
            self.doctrine_film = None

        # Non-local self-attention over all 144 hexes (for artillery, drones, flanks, supply)
        self.blocks = nn.ModuleList(
            [_TransformerLayer(d_model=d_model, n_heads=n_heads) for _ in range(n_transformer_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Policy heads: per-hex pointer logits [B, 144] + global HOLD logit [B, 1]
        self.hex_policy_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.hold_policy_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
        )

        # Value head from pooled board + active-hex representation
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )
        nn.init.orthogonal_(self.hex_policy_head[-1].weight, gain=0.1)
        nn.init.zeros_(self.hex_policy_head[-1].bias)
        nn.init.orthogonal_(self.hold_policy_head[-1].weight, gain=0.1)
        nn.init.zeros_(self.hold_policy_head[-1].bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.value_head[-1].bias)

    def encode(
        self,
        grid: torch.Tensor,
        globals_vec: torch.Tensor,
        doctrine_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(hex_tokens [B, 144, D], pooled_repr [B, 2*D])``."""
        h = self.stem(grid)
        h = self.res1(h)
        h = self.res2(h)

        # [B, D, 12, 12] -> [B, 144, D]
        tokens = h.flatten(2).transpose(1, 2) + self.pos_embed
        g_emb = self.global_proj(globals_vec)
        tokens = tokens + g_emb.unsqueeze(1)

        if self.doctrine_film is not None and doctrine_vec is not None:
            gamma_beta = self.doctrine_film(doctrine_vec)
            gamma, beta = gamma_beta.chunk(2, dim=-1)
            tokens = tokens * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.final_norm(tokens)

        # Pool mean across board + active-unit token (channel 10 of grid is active one-hot)
        mean_pool = tokens.mean(dim=1)
        active_w = grid[:, 10].reshape(grid.size(0), N_HEX, 1)
        active_tok = (tokens * active_w).sum(dim=1)
        pooled = torch.cat([mean_pool, active_tok], dim=-1)
        return tokens, pooled

    def forward(
        self,
        grid: torch.Tensor,
        globals_vec: torch.Tensor,
        action_mask: torch.Tensor,
        doctrine_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(masked_logits [B, 145], value [B], pooled_repr [B, 2*D])``."""
        tokens, pooled = self.encode(grid, globals_vec, doctrine_vec)
        hex_logits = self.hex_policy_head(tokens).squeeze(-1)   # [B, 144]
        hold_logit = self.hold_policy_head(pooled)              # [B, 1]
        logits = torch.cat([hex_logits, hold_logit], dim=-1)    # [B, 145]
        masked_logits = logits.masked_fill(~action_mask, -1e4)
        value = self.value_head(pooled).squeeze(-1)
        return masked_logits, value, pooled

    @torch.no_grad()
    def act(
        self,
        grid: torch.Tensor,
        globals_vec: torch.Tensor,
        action_mask: torch.Tensor,
        doctrine_vec: torch.Tensor | None = None,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, _ = self.forward(grid, globals_vec, action_mask, doctrine_vec)
        dist = Categorical(logits=logits)
        if deterministic:
            action = logits.argmax(dim=-1)
        elif generator is not None:
            action = torch.multinomial(dist.probs.cpu(), num_samples=1, generator=generator).squeeze(-1).to(logits.device)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def evaluate_actions(
        self,
        grid: torch.Tensor,
        globals_vec: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        doctrine_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values, _ = self.forward(grid, globals_vec, action_mask, doctrine_vec)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), values, logits

    @torch.no_grad()
    def measure_plasticity(
        self,
        grid: torch.Tensor,
        globals_vec: torch.Tensor,
        doctrine_vec: torch.Tensor | None = None,
        dormant_tau: float = 0.025,
    ) -> dict[str, float]:
        """Measure Dormant Neuron Ratio (ReDo) and Representation Effective Rank (srank)."""
        activations: list[torch.Tensor] = []

        def _hook(_mod, _inp, out):
            # Track mean abs activation per hidden neuron across batch & spatial dims
            act = F.relu(out)
            reduce_dims = tuple(range(act.ndim - 1)) if act.ndim == 2 else (0, 2, 3) if act.ndim == 4 else (0, 1)
            activations.append(act.abs().mean(dim=reduce_dims).detach())

        handles = []
        for mod in (self.res1.conv1, self.res2.conv1, self.value_head[0]):
            handles.append(mod.register_forward_hook(_hook))
        for blk in self.blocks:
            handles.append(blk.ff1.register_forward_hook(_hook))

        try:
            _, pooled = self.encode(grid, globals_vec, doctrine_vec)
        finally:
            for h in handles:
                h.remove()

        # ReDo dormant ratio: fraction of neurons whose normalized score <= dormant_tau
        dormant_count = 0
        total_neurons = 0
        for a in activations:
            mean_layer = a.mean().clamp(min=1e-8)
            norm_scores = a / mean_layer
            dormant_count += int((norm_scores <= dormant_tau).sum().item())
            total_neurons += int(a.numel())
        dormant_ratio = dormant_count / max(total_neurons, 1)

        # Effective rank (exponential of singular-value entropy) on centered pooled representations
        centered = pooled.detach().cpu().float()
        centered = centered - centered.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(centered)
        p = s / s.sum().clamp(min=1e-8)
        p = p[p > 1e-8]
        eff_rank = float(math.exp(-(p * p.log()).sum().item())) if p.numel() > 0 else 0.0

        return {
            "dormant_neuron_ratio": round(dormant_ratio, 4),
            "effective_rank": round(eff_rank, 2),
        }
