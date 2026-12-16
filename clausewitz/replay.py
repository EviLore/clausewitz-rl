"""Export turn-by-turn Clausewitzian Kriegsspiel replays across all 4 operational campaigns.

Supports heuristic TacticalBot vs. TacticalBot matches as well as trained ``HexPolicyNet``
checkpoints (e.g. ``python -m clausewitz.replay --checkpoint results/checkpoints/doctrine_conditioned_ppo_seed42.pt``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from clausewitz.doctrine import THEATER_ORDER, UNIT_CODES
from clausewitz.game import WargameEnv
from clausewitz.obs import CanonicalObs, encode_observation, from_canonical_action
from clausewitz.opponents import TacticalBot
from clausewitz.rl.models import HexPolicyNet

_ORIG_CAT_SAMPLE = torch.distributions.Categorical.sample


class PolicyAgent:
    """Thin wrapper that lets a trained ``HexPolicyNet`` checkpoint play inside ``record_match``."""

    def __init__(
        self,
        checkpoint_path: Path,
        device: torch.device | None = None,
        deterministic: bool = False,
        seed: int | None = None,
    ) -> None:
        self.device = device or torch.device("cpu")
        self.deterministic = deterministic
        self.generator: torch.Generator | None = None
        if seed is not None:
            self.generator = torch.Generator()
            self.generator.manual_seed(int(seed))
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.method = str(ckpt.get("method", checkpoint_path.stem))
        self.strict_fog = ckpt.get("obs_version") == "v2_strict_fog"
        self.model = HexPolicyNet(
            d_model=int(ckpt.get("d_model", 96)),
            n_transformer_layers=int(ckpt.get("n_transformer_layers", 2)),
            n_heads=int(ckpt.get("n_heads", 4)),
            condition_on_doctrine=bool(ckpt.get("condition_on_doctrine", False)),
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.last_telemetry: dict | None = None

    @torch.no_grad()
    def evaluate(self, obs: CanonicalObs) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate a frozen observation without sampling or changing match telemetry."""
        logits, value, _ = self.model.forward(
            torch.from_numpy(obs.grid).unsqueeze(0).to(self.device),
            torch.from_numpy(obs.globals).unsqueeze(0).to(self.device),
            torch.from_numpy(obs.action_mask).unsqueeze(0).to(self.device),
            torch.from_numpy(obs.doctrine).unsqueeze(0).to(self.device),
        )
        return logits, value

    @torch.no_grad()
    def act(self, env: WargameEnv) -> int:
        side = env.current_player
        obs = encode_observation(env, player=side, strict_fog=self.strict_fog)
        logits, value = self.evaluate(obs)
        dist = torch.distributions.Categorical(logits=logits)
        if self.deterministic:
            act_c = logits.argmax(dim=-1)
        elif self.generator is not None and torch.distributions.Categorical.sample is _ORIG_CAT_SAMPLE:
            act_c = torch.multinomial(dist.probs.cpu(), 1, generator=self.generator)
        else:
            act_c = dist.sample()
        act_world = from_canonical_action(int(act_c.item()), side)

        probs = dist.probs.squeeze(0)
        k = min(3, int(obs.action_mask.sum()))
        top_p, top_i = torch.topk(probs, k=max(1, k))
        top_actions = []
        for p_val, idx_c in zip(top_p.tolist(), top_i.tolist()):
            if p_val < 0.005:
                continue
            w_act = from_canonical_action(int(idx_c), side)
            if w_act == 144:
                kind = "hold"
                r, c = -1, -1
            else:
                occ = env.unit_at(w_act)
                kind = "attack" if (occ is not None and occ.owner != side) else "move"
                r, c = divmod(w_act, 12)
            top_actions.append({"action": w_act, "kind": kind, "r": r, "c": c, "prob": round(float(p_val), 3)})

        active = env.active_unit()
        self.last_telemetry = {
            "method": self.method,
            "player": int(side),
            "turn": int(env.turn),
            "decision": int(env.n_decisions) + 1,
            "origin": int(active.pos) if active is not None else None,
            "unit": f"{UNIT_CODES[active.utype]}#{active.uid}" if active is not None else None,
            "value": round(float(value.item()), 3),
            "entropy": round(float(dist.entropy().item()), 3),
            "chosen": act_world,
            # A sampled order can fall outside the three displayed actions.
            "chosen_prob": round(float(probs[act_c.item()]), 6),
            "top_actions": top_actions,
        }
        return act_world


def record_match(
    theater: str,
    seed: int = 42,
    max_steps: int = 1200,
    agent0: object | None = None,
    agent1: object | None = None,
    p0_label: str = "TacticalBot",
    p1_label: str = "TacticalBot",
) -> dict:
    """Play a full campaign between ``agent0`` and ``agent1`` and export frame-by-frame telemetry."""
    env = WargameEnv(doctrine=theater, seed=seed, record_history=True)
    bot0 = agent0 if agent0 is not None else TacticalBot(aggression=1.05, noise=0.14, seed=seed + 1)
    bot1 = agent1 if agent1 is not None else TacticalBot(aggression=1.0, noise=0.14, seed=seed + 2)

    def _snapshot(event: dict | None = None) -> dict:
        return {
            "turn": env.turn,
            "player": env.current_player,
            "event": event,
            "depot_owner": env.depot_owner.tolist(),
            "vis0": env.visibility_map(0).astype(int).tolist(),
            "vis1": env.visibility_map(1).astype(int).tolist(),
            "sup0": (env.supply_dist[0] >= 0).astype(int).tolist(),
            "sup1": (env.supply_dist[1] >= 0).astype(int).tolist(),
            "hp0": round(env.hp_fraction(0), 4),
            "hp1": round(env.hp_fraction(1), 4),
            "morale0": round(env.mean_morale(0), 4),
            "morale1": round(env.mean_morale(1), 4),
            "nodes0": round(env.node_share(0), 4),
            "nodes1": round(env.node_share(1), 4),
            "units": [
                {
                    "uid": u.uid,
                    "owner": u.owner,
                    "type": UNIT_CODES[u.utype],
                    "hp": round(u.hp, 2),
                    "max_hp": u.max_hp,
                    "morale": round(u.morale, 2),
                    "shaken": bool(u.is_shaken),
                    "square": bool(u.in_square),
                    "entrenched": bool(u.entrenched),
                    "pos": int(u.pos),
                    "alive": bool(u.alive),
                    "in_supply": bool(u.in_supply),
                }
                for u in env.units
            ],
        }

    frames = [_snapshot(None)]
    steps = 0
    while not env.done and steps < max_steps:
        act = bot0.act(env) if env.current_player == 0 else bot1.act(env)
        env.step(act)
        ev = env.history[-1] if env.history else None
        if ev and (ev.get("type") != "hold" or ev.get("square") or ev.get("rallied", 0) > 0.05):
            frames.append(_snapshot(ev))
        steps += 1

    if not frames or frames[-1]["turn"] != env.turn or env.done:
        frames.append(_snapshot(env.history[-1] if env.history else None))

    return {
        "theater": env.doctrine.key,
        "name": env.doctrine.name,
        "description": env.doctrine.description,
        "p0_label": p0_label,
        "p1_label": p1_label,
        "friction_prob": env.doctrine.friction_prob,
        "culmination_dist": env.doctrine.culmination_dist,
        "max_turns": env.doctrine.max_turns,
        "terrain": env.terrain.tolist(),
        "hq": list(env.layout.hq),
        "supply_nodes": list(env.layout.supply_nodes),
        "winner": env.winner,
        "end_reason": env.end_reason,
        "total_turns": env.turn,
        "frames": frames,
    }


def export_all_replays(
    out_path: Path,
    seed: int = 42,
    checkpoint_p0: Path | None = None,
    checkpoint_p1: Path | None = None,
    deterministic: bool = False,
) -> None:
    agent0 = PolicyAgent(checkpoint_p0, deterministic=deterministic) if checkpoint_p0 else None
    agent1 = PolicyAgent(checkpoint_p1, deterministic=deterministic) if checkpoint_p1 else None
    p0_label = agent0.method if agent0 else "TacticalBot"
    p1_label = agent1.method if agent1 else "TacticalBot"

    replays = []
    for i, th in enumerate(THEATER_ORDER):
        match = record_match(
            th,
            seed=seed + i * 7,
            agent0=agent0,
            agent1=agent1,
            p0_label=p0_label,
            p1_label=p1_label,
        )
        replays.append(match)
        print(
            f"Recorded {th:<20} | {p0_label} vs {p1_label} | turns={match['total_turns']:2d} | "
            f"frames={len(match['frames']):3d} | winner=P{match['winner']} ({match['end_reason']})"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"replays": replays}, separators=(",", ":")))
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Clausewitzian Kriegsspiel replays.")
    parser.add_argument("--out", type=Path, default=Path("docs/data/replays.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Trained checkpoint for Player 0 (Blue)")
    parser.add_argument("--checkpoint-p1", type=Path, default=None, help="Optional trained checkpoint for Player 1 (Red)")
    parser.add_argument("--deterministic", action="store_true", help="Use greedy argmax actions for checkpoints")
    args = parser.parse_args()

    export_all_replays(
        out_path=args.out,
        seed=args.seed,
        checkpoint_p0=args.checkpoint,
        checkpoint_p1=args.checkpoint_p1,
        deterministic=args.deterministic,
    )


if __name__ == "__main__":
    main()
