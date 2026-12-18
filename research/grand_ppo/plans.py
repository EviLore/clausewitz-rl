"""Grand PPO v3. Shared public plan features and autoregressive order policy."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from research.independent.orders import MAX_CORPS, UNTARGETED

from .model import GrandSpatialActorCritic
from .obs import GRID_SIZE, N_CELLS, N_MODES

MAX_ORDERS = 4
DURATIONS = (1, 3, 5, 9)
ORDER_DIM = N_MODES + 3  # one-hot mode, target present, x, y
HISTORY_DIM = 2 * ORDER_DIM + 7
MAX_WAYPOINTS = 24


def _write_order(x, order, modes):
    if order is None:
        return
    x[modes.index(order["mode"])] = 1
    cell = order.get("target", -1)
    if cell >= 0:
        y, col = divmod(cell, GRID_SIZE)
        x[N_MODES:] = (1, col / (GRID_SIZE - 1), y / (GRID_SIZE - 1))


@dataclass
class PlanMemory:
    """One per seat per episode. Observe every live turn, including waits."""

    review_at: int = 1
    interrupts: int = 0
    previous_status: tuple | None = None
    previous_orders: dict = field(default_factory=dict)
    fatigue: dict = field(default_factory=dict)

    def observe(self, obs, enc):
        turn = obs["turn"]
        owners = tuple(g["owner"] for g in obs["goals"])
        statuses = tuple(
            a["status"] for a in obs["strategy"]["armies"] if a["side"] == obs["side"]
        )
        status = (owners, statuses, tuple(enc["corps"]))
        changed = self.previous_status is not None and status != self.previous_status
        self.previous_status = status
        if changed and turn < self.review_at:
            self.interrupts += 1
            self.review_at = turn

        units = {u["id"]: u for u in obs["units"]}
        history = np.zeros((MAX_CORPS, HISTORY_DIM), np.float32)
        for i in enc["corps"]:
            c = obs["corps"][i]
            order, pending = c["order"], c["pending"]
            signature = (order["mode"], order.get("target", -1))
            old, since = self.previous_orders.get(i, (None, turn))
            since = since if old == signature else turn
            self.previous_orders[i] = signature, since
            members = [units[j] for j in c["ids"] if j in units]
            n = len(members)
            fatigue = sum(u["fatigue"] for u in members) / (100 * n)
            x = history[i]
            _write_order(x[:ORDER_DIM], order, obs["modes"])
            _write_order(x[ORDER_DIM : 2 * ORDER_DIM], pending, obs["modes"])
            x[2 * ORDER_DIM :] = (
                min(turn - since, 20) / 20,
                min(max(pending["at"] - turn, 0), 9) / 9 if pending else 0,
                n / len(c["ids"]),
                fatigue,
                fatigue - self.fatigue.get(i, fatigue),
                sum(u["morale"] for u in members) / (100 * n),
                sum(u["supplied"] for u in members) / n,
            )
            self.fatigue[i] = fatigue
        return history


def destination_mask(obs, enc, waypoints):
    """Keep the same pointer head in both arms. Only restrict its legal support."""
    candidates = {g["i"] for g in obs["goals"]}
    candidates.add(obs["hq"][obs["side"]])
    candidates.update(c["pos"] for c in enc["corps"].values())
    for ct in sorted(obs["contacts"], key=lambda r: (-r["turn"], r["i"])):
        if len(candidates) >= MAX_WAYPOINTS:
            break
        candidates.add(ct["i"])
    mask = np.zeros((MAX_CORPS, N_CELLS), dtype=bool)
    for i, c in enc["corps"].items():
        mask[i, c["valid_cells"]] = True
    if waypoints:
        keep = np.zeros(N_CELLS, dtype=bool)
        keep[list(candidates)] = True
        # The acting corps' own lead hex is always in its connected component.
        mask &= keep
    return mask


def public_potential_v3(obs, enc) -> float:
    """Strictly public, bounded potential Phi(s) in [-0.65, 1.0] for policy-invariant PBRS.

    Combines public objective balance (0.65), mean friendly corps proximity to
    non-owned public objectives (0.20), and own army cohesion (0.15). Uses zero
    private opponent state; with terminal potential 0, undiscounted PBRS
    telescopes to -pbrs * Phi(s_0), a policy-independent constant.
    """
    side = int(obs["side"])
    own_val = opp_val = tot_val = 0.0
    unowned_coords: list[tuple[int, int]] = []
    w = int(obs["width"])
    for g in obs["goals"]:
        val = float(g.get("value", 1))
        tot_val += val
        owner = int(g.get("owner", -1))
        if owner == side:
            own_val += val
        else:
            if owner >= 0:
                opp_val += val
            unowned_coords.append(divmod(int(g["i"]), w))
    goal_bal = (own_val - opp_val) / max(tot_val, 1.0)

    armies = [a for a in obs["strategy"]["armies"] if int(a.get("side", side)) == side]
    cohesion = (
        float(np.mean([float(a.get("cohesion", 0.0)) for a in armies])) / 100.0
        if armies
        else 0.0
    )

    if unowned_coords and enc["corps"]:
        dists = []
        for info in enc["corps"].values():
            cy, cx = divmod(int(info["pos"]), w)
            dmin = min(abs(cy - gy) + abs(cx - gx) for gy, gx in unowned_coords)
            dists.append(max(0.0, 1.0 - dmin / 32.0))
        prox = float(np.mean(dists))
    else:
        prox = 1.0 if not unowned_coords else 0.0

    return float(0.65 * goal_bal + 0.15 * cohesion + 0.20 * prox)


def decision_state(obs, enc, history, waypoints):
    support = np.zeros(N_CELLS, np.float32)
    progress = obs["strategy"]["victory"]
    for j, goal in enumerate(obs["goals"]):
        support[goal["i"]] = (
            sum(t["supported"][j] for t in progress["observations"])
            / progress["window"]
        )
    return {
        "spatial": enc["spatial"],
        "glob": enc["glob"],
        "corps_pos": enc["corps_pos"],
        "corps_mask": enc["corps_mask"],
        "history": history,
        "support": support,
        "destinations": destination_mask(obs, enc, waypoints),
        "targeted": np.array([mode not in UNTARGETED for mode in obs["modes"]]),
    }


def batch_states(rows, device):
    return {
        k: torch.from_numpy(np.stack([row[k] for row in rows])).to(device)
        for k in rows[0]
    }


class GrandPlanPolicy(GrandSpatialActorCritic):
    """Condition later choices on the previously issued orders in this plan."""

    def __init__(self, width=32):
        super().__init__(width)
        self.history_embed = nn.Linear(HISTORY_DIM, 2 * width)
        self.support_embed = nn.Conv2d(1, width, 1, bias=False)
        self.summary = nn.Linear(2 * width, 4 * width)
        self.mode_embed = nn.Embedding(N_MODES, width)
        self.update_plan = nn.Sequential(nn.Linear(3 * width, 4 * width), nn.Tanh())
        self.duration_head = nn.Linear(4 * width, len(DURATIONS))

    def forward(self, state, persistent, *, sample=None, actions=None, return_dists=False):
        """Use exactly one decoder for collection and replay, including STOP masks.

        `sample(logits, order_index, factor_index)` draws one action per row.
        PPO replays the recorded vector [actor, mode, target] × 4 + duration.
        """
        if (sample is None) == (actions is None):
            raise ValueError("Pass either a sampler or recorded actions")
        ctx, grid = self.encode(state["spatial"], state["glob"])
        grid = grid + self.support_embed(
            state["support"].reshape(-1, 1, GRID_SIZE, GRID_SIZE)
        )
        feats = self._gather_corps_feats(grid, state["corps_pos"]) + self.history_embed(
            state["history"]
        )
        mask = state["corps_mask"]
        live = mask[:, 1:, None].float()
        ctx = ctx + self.summary((feats * live).sum(1) / live.sum(1).clamp_min(1))
        value_feats = self.value_trunk(ctx)
        keys = self.spatial_key(grid).flatten(2)
        b = torch.arange(len(ctx), device=ctx.device)
        ids = torch.arange(MAX_CORPS + 1, device=ctx.device)
        going = torch.ones_like(mask[:, 0])
        picks, logps, entropies, norm_ents, valids = [], [], [], [], []
        dists = [] if return_dists else None

        def draw(logits, valid, factor):
            index = len(picks)
            choice = sample(logits, index // 3, factor) if sample else actions[:, index]
            choice = torch.where(valid, choice, 0)
            picks.append(choice)
            lp = logits.log_softmax(-1)
            probs = lp.exp()
            raw_ent = -(probs * lp.clamp_min(-100.0)).sum(-1) * valid
            n_legal = (logits > -1e8).sum(-1).clamp_min(2).float()
            logps.append(lp[b, choice] * valid)
            entropies.append(raw_ent)
            norm_ents.append(raw_ent / torch.log(n_legal))
            valids.append(valid.float())
            if return_dists:
                dists.append(lp)
            return choice

        for _ in range(MAX_ORDERS):
            expanded = ctx[:, None].expand(-1, MAX_CORPS, -1)
            scores = self.corps_scorer(torch.cat([expanded, feats], -1)).squeeze(-1)
            actors = torch.cat([self.stop_head(ctx), scores], -1)
            actor = draw(actors.masked_fill(~mask, -1e9), going, 0)
            going = going & (actor != 0)
            mask = mask & ((ids == 0) | (ids != actor[:, None]))
            slot = (actor - 1).clamp_min(0)
            active = self.actor_ctx(torch.cat([ctx, feats[b, slot]], -1))
            mode = draw(self.mode_head(active), going, 1)
            mode_vec = self.mode_embed(mode)
            query = self.target_query(active + mode_vec)
            pointer = torch.bmm(query[:, None], keys).squeeze(1) / math.sqrt(self.width)
            targeted = going & state["targeted"][b, mode]
            legal = state["destinations"][b, slot]
            target = draw(pointer.masked_fill(~legal, -1e9), targeted, 2)
            point = keys.transpose(1, 2)[b, target] * targeted[:, None]
            ctx = (
                ctx
                + self.update_plan(torch.cat([active, mode_vec, point], -1))
                * going[:, None]
            )

        if persistent:
            draw(self.duration_head(ctx), torch.ones_like(going), 3)
        else:
            z = torch.zeros_like(b, dtype=torch.float32)
            picks.append(torch.zeros_like(b))
            logps.append(z)
            entropies.append(z)
            norm_ents.append(z)
            valids.append(z)
            if return_dists:
                dists.append(None)

        out = {
            "actions": torch.stack(picks, 1),
            "logp": torch.stack(logps, 1).sum(1),
            "entropy": torch.stack(entropies, 1).sum(1),
            "factor_logp": torch.stack(logps, 1),
            "factor_valid": torch.stack(valids, 1),
            "factor_norm_entropy": torch.stack(norm_ents, 1),
            "value": self.value_head(value_feats).squeeze(1),
            "margin": self.margin_head(value_feats).squeeze(1),
            "collapse": self.collapse_head(value_feats).squeeze(1),
        }
        if return_dists:
            out["dists"] = dists
        return out
