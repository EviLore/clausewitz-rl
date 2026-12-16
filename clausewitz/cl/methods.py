"""Continual Reinforcement Learning mechanisms: EWC, Policy KL Anchoring, Replay, and CBP/S&P."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from clausewitz.rl.models import HexPolicyNet

CLMethodName = Literal[
    "naive_ppo",
    "replay_ppo",
    "ewc_kl_ppo",
    "cbp_ppo",
    "doctrine_conditioned_ppo",
    "champion_ppo",
]


@dataclass(frozen=True)
class CLMethodConfig:
    name: CLMethodName
    condition_on_doctrine: bool = False
    replay_prob: float = 0.0           # probability of sampling a prior theater episode during rollouts
    ewc_coef: float = 0.0              # diagonal Fisher quadratic weight penalty
    kl_anchor_coef: float = 0.0        # behavioral KL distillation against prior theater snapshot
    shrink_factor: float = 1.0         # < 1.0 applies Ash & Adams shrink-and-perturb between theaters
    perturb_scale: float = 0.0
    reset_dormant_every: int = 0       # periodic ReDo / CBP dormant neuron reset interval (updates)


CL_METHODS: dict[str, CLMethodConfig] = {
    "naive_ppo": CLMethodConfig(name="naive_ppo"),
    "replay_ppo": CLMethodConfig(name="replay_ppo", replay_prob=0.25),
    "ewc_kl_ppo": CLMethodConfig(name="ewc_kl_ppo", ewc_coef=40.0, kl_anchor_coef=0.15),
    "cbp_ppo": CLMethodConfig(
        name="cbp_ppo",
        replay_prob=0.15,
        shrink_factor=0.92,
        perturb_scale=0.05,
        reset_dormant_every=10,
    ),
    "doctrine_conditioned_ppo": CLMethodConfig(
        name="doctrine_conditioned_ppo",
        condition_on_doctrine=True,
        replay_prob=0.25,
        kl_anchor_coef=0.08,
    ),
    "champion_ppo": CLMethodConfig(
        name="champion_ppo",
        condition_on_doctrine=True,
        replay_prob=0.35,
        kl_anchor_coef=0.04,
        reset_dormant_every=20,
    ),
}


class EWCAnchor:
    """Online Elastic Weight Consolidation (Kirkpatrick et al. 2017 / Schwarz et al. 2018)."""

    def __init__(self, gamma: float = 0.9) -> None:
        self.gamma = gamma
        self.fisher: dict[str, torch.Tensor] = {}
        self.anchor_params: dict[str, torch.Tensor] = {}

    def consolidate(
        self,
        model: HexPolicyNet,
        grids: torch.Tensor,
        globals_vec: torch.Tensor,
        masks: torch.Tensor,
        doctrines: torch.Tensor,
        batch_size: int = 64,
    ) -> None:
        """Estimate diagonal empirical Fisher over recent policy rollouts and accumulate."""
        model.eval()
        new_fisher = {
            n: torch.zeros_like(p, device=p.device)
            for n, p in model.named_parameters()
            if p.requires_grad
        }
        n_samples = grids.size(0)
        n_batches = 0

        total_examples = 0
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            logits, _, _ = model(
                grids[start:end],
                globals_vec[start:end],
                masks[start:end],
                doctrines[start:end],
            )
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp().detach()
            sampled_actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
            selected_lps = log_probs.gather(1, sampled_actions.unsqueeze(-1)).squeeze(-1)
            # True diagonal Fisher: average squared PER-EXAMPLE gradients (so opposing sample gradients
            # cannot cancel and the Fisher estimate does not shrink as 1 / batch_size).
            for i in range(selected_lps.shape[0]):
                model.zero_grad(set_to_none=True)
                selected_lps[i].backward(retain_graph=(i + 1 < selected_lps.shape[0]))
                for n, p in model.named_parameters():
                    if p.requires_grad and p.grad is not None:
                        new_fisher[n] += p.grad.detach().pow(2)
                total_examples += 1

        model.zero_grad(set_to_none=True)
        for n in new_fisher:
            new_fisher[n] /= max(total_examples, 1)
            if n in self.fisher:
                self.fisher[n] = self.gamma * self.fisher[n] + new_fisher[n]
            else:
                self.fisher[n] = new_fisher[n]
        self.anchor_params = {
            n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad
        }

    def penalty(self, model: HexPolicyNet) -> torch.Tensor:
        if not self.fisher:
            return next(model.parameters()).new_zeros(())
        loss = next(model.parameters()).new_zeros(())
        for n, p in model.named_parameters():
            if n in self.fisher:
                loss = loss + (self.fisher[n] * (p - self.anchor_params[n]).pow(2)).sum()
        return 0.5 * loss


class PolicyKLAnchor:
    """Reservoir of prior-theater states + teacher logits for behavioral KL consolidation."""

    def __init__(self, max_per_theater: int = 512) -> None:
        self.max_per_theater = max_per_theater
        self.grids: list[torch.Tensor] = []
        self.globals_v: list[torch.Tensor] = []
        self.masks: list[torch.Tensor] = []
        self.doctrines: list[torch.Tensor] = []
        self.teacher_logits: list[torch.Tensor] = []
        self._cached_device: torch.device | None = None
        self._dev_grids: torch.Tensor | None = None
        self._dev_globals_v: torch.Tensor | None = None
        self._dev_masks: torch.Tensor | None = None
        self._dev_doctrines: torch.Tensor | None = None
        self._dev_t_probs: torch.Tensor | None = None
        self._dev_t_logp: torch.Tensor | None = None

    @torch.no_grad()
    def record_theater(
        self,
        model: HexPolicyNet,
        grids: torch.Tensor,
        globals_vec: torch.Tensor,
        masks: torch.Tensor,
        doctrines: torch.Tensor,
    ) -> None:
        model.eval()
        n = grids.size(0)
        take = min(n, self.max_per_theater)
        idx = torch.randperm(n, device=grids.device)[:take]
        g, gv, m, d = grids[idx], globals_vec[idx], masks[idx], doctrines[idx]
        logits, _, _ = model(g, gv, m, d)
        self.grids.append(g.cpu())
        self.globals_v.append(gv.cpu())
        self.masks.append(m.cpu())
        self.doctrines.append(d.cpu())
        self.teacher_logits.append(logits.cpu())
        self._cached_device = None

    def _ensure_device_cache(self, device: torch.device) -> None:
        if self._cached_device == device and self._dev_grids is not None:
            return
        self._dev_grids = torch.cat(self.grids, dim=0).to(device)
        self._dev_globals_v = torch.cat(self.globals_v, dim=0).to(device)
        self._dev_masks = torch.cat(self.masks, dim=0).to(device)
        self._dev_doctrines = torch.cat(self.doctrines, dim=0).to(device)
        t_logits = torch.cat(self.teacher_logits, dim=0).to(device)
        self._dev_t_probs = F.softmax(t_logits, dim=-1)
        self._dev_t_logp = F.log_softmax(t_logits, dim=-1)
        self._cached_device = device

    def kl_loss(self, model: HexPolicyNet, device: torch.device, batch_size: int = 64) -> torch.Tensor:
        if not self.grids:
            return next(model.parameters()).new_zeros(())
        self._ensure_device_cache(device)
        assert self._dev_grids is not None
        assert self._dev_globals_v is not None
        assert self._dev_masks is not None
        assert self._dev_doctrines is not None
        assert self._dev_t_probs is not None
        assert self._dev_t_logp is not None

        n = self._dev_grids.size(0)
        idx = torch.randint(0, n, (min(batch_size, n),), device=device)
        g = self._dev_grids[idx]
        gv = self._dev_globals_v[idx]
        m = self._dev_masks[idx]
        d = self._dev_doctrines[idx]
        t_probs = self._dev_t_probs[idx]
        t_logp = self._dev_t_logp[idx]

        cur_logits, _, _ = model(g, gv, m, d)
        c_logp = F.log_softmax(cur_logits, dim=-1)
        # KL(teacher || current) masked over legal actions
        kl = (t_probs * (t_logp - c_logp)).sum(dim=-1).mean()
        return kl


@torch.no_grad()
def apply_shrink_and_perturb(model: HexPolicyNet, shrink: float = 0.92, perturb: float = 0.05) -> None:
    """Ash & Adams (2020) Shrink-and-Perturb to restore neural plasticity across doctrine shifts."""
    if shrink >= 1.0 and perturb <= 0.0:
        return
    fresh = HexPolicyNet(
        d_model=model.d_model,
        n_transformer_layers=len(model.blocks),
        condition_on_doctrine=model.condition_on_doctrine,
    ).to(next(model.parameters()).device)
    for p, p_new in zip(model.parameters(), fresh.parameters()):
        p.mul_(shrink).add_(p_new, alpha=perturb)


@torch.no_grad()
def reset_dormant_ffn_neurons(
    model: HexPolicyNet,
    grids: torch.Tensor,
    globals_vec: torch.Tensor,
    doctrines: torch.Tensor,
    dormant_tau: float = 0.02,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    """ReDo / Continual Backprop selective reset of dormant hidden neurons in Transformer FFNs."""
    activations: list[torch.Tensor] = []
    handles = []
    for blk in model.blocks:
        def _mk_hook():
            def _hook(_mod, _inp, out):
                activations.append(F.relu(out).abs().mean(dim=(0, 1)).detach())
            return _hook
        handles.append(blk.ff1.register_forward_hook(_mk_hook()))

    try:
        model.encode(grids, globals_vec, doctrines)
    finally:
        for h in handles:
            h.remove()

    n_reset = 0
    for blk, act in zip(model.blocks, activations):
        mean_act = act.mean().clamp(min=1e-8)
        dormant = (act / mean_act) <= dormant_tau
        idx = torch.nonzero(dormant, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        # Advanced indexing returns a copy. Assign back into the parameter, and
        # clear only matching Adam moments so stale updates don't undo the reset.
        fresh = torch.empty_like(blk.ff1.weight[idx])
        nn.init.kaiming_uniform_(fresh, nonlinearity="relu")
        blk.ff1.weight[idx] = fresh
        reset = [(blk.ff1.weight, 0), (blk.ff2.weight, 1)]
        if blk.ff1.bias is not None:
            blk.ff1.bias[idx] = 0
            reset.append((blk.ff1.bias, 0))
        blk.ff2.weight[:, idx] = 0
        if optimizer is not None:
            for param, dim in reset:
                for value in optimizer.state.get(param, {}).values():
                    if torch.is_tensor(value) and value.shape == param.shape:
                        value.index_fill_(dim, idx, 0)
        n_reset += int(idx.numel())
    return n_reset
