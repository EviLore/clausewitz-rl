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
BELIEF_DIM = 24
BELIEF_SEQ_LEN = 32
BELIEF_HISTORY_MODES = ("intact", "scrambled_past", "current_only")


def _write_order(x, order, modes):
    if order is None:
        return
    x[modes.index(order["mode"])] = 1
    cell = order.get("target", -1)
    if cell >= 0:
        y, col = divmod(cell, GRID_SIZE)
        x[N_MODES:] = (1, col / (GRID_SIZE - 1), y / (GRID_SIZE - 1))


def public_belief_report(obs: dict, enc: dict) -> np.ndarray:
    """Strictly public 24-dim per-turn field report for recurrent temporal belief inference.

    Captures only public clock, own army cohesion/readiness/fatigue/morale/supply,
    public objective ownership shares, and public enemy-contact / friendly-unit quadrant
    counts. Zero private enemy state, seeds, or hand-picked map-specific rules.
    """
    rep = np.zeros(BELIEF_DIM, dtype=np.float32)
    side = int(obs["side"])
    w = int(obs["width"])
    h = int(obs["height"])
    half_x, half_y = w * 0.5, h * 0.5
    turn = int(obs["turn"])
    rep[0] = min(turn / 120.0, 1.5)

    own_armies = [a for a in obs["strategy"]["armies"] if int(a.get("side", side)) == side]
    if own_armies:
        rep[1] = float(np.mean([float(a.get("cohesion", 0.0)) for a in own_armies])) / 100.0
        rep[2] = float(
            np.mean(
                [
                    float(a.get("ready", 0.0)) / max(float(a.get("committed", 1.0)), 1.0)
                    for a in own_armies
                ]
            )
        )
    own_v = opp_v = neu_v = tot_v = 0.0
    for g in obs["goals"]:
        val = float(g.get("value", 1))
        tot_v += val
        owner = int(g.get("owner", -1))
        if owner == side:
            own_v += val
        elif owner >= 0:
            opp_v += val
        else:
            neu_v += val
    denom_v = max(tot_v, 1.0)
    rep[3] = (own_v - opp_v) / denom_v
    rep[10] = own_v / denom_v
    rep[11] = opp_v / denom_v
    rep[12] = neu_v / denom_v

    rep[4] = len(enc["corps"]) / float(MAX_CORPS)
    units = obs["units"]
    if units:
        fats = [float(u.get("fatigue", 0.0)) / 100.0 for u in units]
        rep[5] = float(np.mean(fats))
        rep[6] = float(np.max(fats))
        rep[7] = float(np.mean([float(u.get("morale", 0.0)) / 100.0 for u in units]))
        rep[8] = float(np.mean([1.0 if u.get("supplied") else 0.0 for u in units]))
        rep[9] = float(np.mean([1.0 if u.get("connected") else 0.0 for u in units]))
        for u in units:
            uy, ux = divmod(int(u["i"]), w)
            q = (0 if uy < half_y else 2) + (0 if ux < half_x else 1)
            rep[20 + q] += 1.0 / 15.0

    fresh_n = stale_n = 0
    fresh_hp = 0.0
    for ct in obs["contacts"]:
        age = turn - int(ct["turn"])
        if age <= 0:
            fresh_n += 1
            fresh_hp += float(ct.get("hp", 50.0)) / 100.0
            cy, cx = divmod(int(ct["i"]), w)
            q = (0 if cy < half_y else 2) + (0 if cx < half_x else 1)
            rep[16 + q] += 1.0 / 15.0
        else:
            stale_n += 1
    rep[13] = min(fresh_n / 30.0, 2.0)
    rep[14] = min(stale_n / 30.0, 2.0)
    rep[15] = (fresh_hp / fresh_n) if fresh_n > 0 else 0.0
    rep[16:] = np.clip(rep[16:], 0.0, 2.0)
    return rep


@dataclass
class PlanMemory:
    """One per seat per episode. Observe every live turn, including waits."""

    review_at: int = 1
    interrupts: int = 0
    previous_status: tuple | None = None
    previous_orders: dict = field(default_factory=dict)
    fatigue: dict = field(default_factory=dict)
    reports: list[np.ndarray] = field(default_factory=list)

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
        self.reports.append(public_belief_report(obs, enc))
        return history

    def belief_window(
        self,
        *,
        mode: str = "intact",
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.int64]:
        """Pack public turn reports into fixed [BELIEF_SEQ_LEN, BELIEF_DIM] sequence + valid length.

        For histories longer than BELIEF_SEQ_LEN (32), keeps 16 uniformly sampled macro frames
        covering the campaign from Turn 1 plus the exact last 16 consecutive turns.
        Supports causal memory ablations:
          - 'intact': true chronological order
          - 'scrambled_past': randomly permutes past frames [0..-2] while preserving current frame [-1]
          - 'current_only': repeats current frame [-1] across all valid positions (zero past info)
        """
        if mode not in BELIEF_HISTORY_MODES:
            raise ValueError(f"Unknown belief history mode {mode!r}")
        seq = np.zeros((BELIEF_SEQ_LEN, BELIEF_DIM), dtype=np.float32)
        n = len(self.reports)
        if n == 0:
            return seq, np.int64(1)
        if n <= BELIEF_SEQ_LEN:
            frames = [self.reports[i] for i in range(n)]
        else:
            tail = BELIEF_SEQ_LEN // 2
            head = BELIEF_SEQ_LEN - tail
            early_idxs = np.linspace(0, n - tail - 1, head, dtype=int)
            frames = [self.reports[int(i)] for i in early_idxs] + self.reports[n - tail :]
        L = len(frames)
        if mode == "current_only" and L > 1:
            cur = frames[-1]
            frames = [cur] * L
        elif mode == "scrambled_past" and L > 2:
            past = list(frames[:-1])
            perm = (rng if rng is not None else np.random.default_rng(0)).permutation(len(past))
            frames = [past[int(p)] for p in perm] + [frames[-1]]
        seq[:L] = np.stack(frames, axis=0)
        return seq, np.int64(L)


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


def decision_state(obs, enc, history, waypoints, *, belief_seq=None, belief_len=None):
    support = np.zeros(N_CELLS, np.float32)
    progress = obs["strategy"]["victory"]
    for j, goal in enumerate(obs["goals"]):
        support[goal["i"]] = (
            sum(t["supported"][j] for t in progress["observations"])
            / progress["window"]
        )
    st = {
        "spatial": enc["spatial"],
        "glob": enc["glob"],
        "corps_pos": enc["corps_pos"],
        "corps_mask": enc["corps_mask"],
        "history": history,
        "support": support,
        "destinations": destination_mask(obs, enc, waypoints),
        "targeted": np.array([mode not in UNTARGETED for mode in obs["modes"]]),
    }
    if belief_seq is not None:
        st["belief_seq"] = belief_seq
        st["belief_len"] = np.int64(1 if belief_len is None else belief_len)
    return st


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
        ctx, feats = self._fuse_belief(ctx, feats, state)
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

    def _fuse_belief(self, ctx, feats, state):
        return ctx, feats


class GrandRecurrentPlanPolicy(GrandPlanPolicy):
    """GrandPlanPolicy augmented with a learned GRU belief encoder over public turn reports.

    Runs exact causal BPTT over state['belief_seq'] ([B, BELIEF_SEQ_LEN, BELIEF_DIM]) using
    MPS-native unidirectional GRU indexing at (belief_len - 1), which is mathematically
    identical to pack_padded_sequence while remaining 100% compatible with shuffled minibatches
    and fast ExIt/PPO training.
    """

    def __init__(self, width: int = 32, belief_hidden: int = 64):
        super().__init__(width)
        self.belief_hidden = int(belief_hidden)
        self.belief_in = nn.Sequential(
            nn.Linear(BELIEF_DIM, belief_hidden),
            nn.LayerNorm(belief_hidden),
            nn.ReLU(),
        )
        self.belief_gru = nn.GRU(belief_hidden, belief_hidden, num_layers=1, batch_first=True)
        self.belief_to_ctx = nn.Linear(belief_hidden, 4 * width)
        self.belief_to_corps = nn.Linear(belief_hidden, 2 * width)

    def _fuse_belief(self, ctx, feats, state):
        if "belief_seq" not in state:
            raise KeyError("GrandRecurrentPlanPolicy requires 'belief_seq' and 'belief_len' in state")
        seq = state["belief_seq"].float()
        lengths = state["belief_len"].long().clamp(1, seq.shape[1]) - 1
        emb = self.belief_in(seq)
        h_all, _ = self.belief_gru(emb)
        b = torch.arange(len(ctx), device=ctx.device)
        h_last = h_all[b, lengths]
        ctx = ctx + self.belief_to_ctx(h_last)
        feats = feats + self.belief_to_corps(h_last)[:, None, :]
        return ctx, feats

    def load_markov_weights(self, state_dict: dict, *, zero_init_belief: bool = True) -> None:
        """Warm-start all shared spatial/plan weights from a Markov GrandPlanPolicy checkpoint."""
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys loading Markov weights: {unexpected}")
        non_belief_missing = [k for k in missing if not k.startswith("belief_")]
        if non_belief_missing:
            raise ValueError(f"Missing non-belief keys loading Markov weights: {non_belief_missing}")
        if zero_init_belief:
            nn.init.zeros_(self.belief_to_ctx.weight)
            nn.init.zeros_(self.belief_to_ctx.bias)
            nn.init.zeros_(self.belief_to_corps.weight)
            nn.init.zeros_(self.belief_to_corps.bias)
