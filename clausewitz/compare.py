"""Record paired greedy rollouts and counterfactuals on each pre-decision position."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from clausewitz.doctrine import UNIT_CODES
from clausewitz.game import WargameEnv
from clausewitz.maps import BOARD_SHAPES
from clausewitz.obs import encode_observation, from_canonical_action
from clausewitz.opponents import TacticalBot
from clausewitz.replay import PolicyAgent


def position(env: WargameEnv, agents: tuple[PolicyAgent, PolicyAgent]) -> dict:
    """Neither policy sees the other policy's action or advances the simulation."""
    side = env.current_player
    active = None if env.done else env.active_unit()
    units = [u for u in env.units if u.alive]
    blue = [u for u in units if u.owner == 0]
    frame = {
        "turn": env.turn,
        "side": int(side),
        "origin": int(active.pos) if active else None,
        "unit": f"{UNIT_CODES[active.utype]}#{active.uid}" if active else None,
        "units": [
            {"uid": u.uid, "owner": u.owner, "type": UNIT_CODES[u.utype], "pos": int(u.pos),
             "hp": round(u.hp, 2), "max_hp": u.max_hp, "morale": round(u.morale, 3),
             "square": bool(u.in_square), "shaken": bool(u.is_shaken), "in_supply": bool(u.in_supply)}
            for u in units
        ],
        "depots": {int(h): int(env.depot_owner[h]) for h in np.flatnonzero(env.terrain == 3)},
        "score": round(float(env.score(0)), 4),
        "morale": round(float(env.mean_morale(0)), 4),
        "supply": round(sum(bool(u.in_supply) for u in blue) / max(1, len(blue)), 4),
        "policies": [],
    }
    if env.done:
        frame.update(winner=env.winner, reason=env.end_reason)
        return frame

    obs = encode_observation(env, player=side)
    legal = np.flatnonzero(obs.action_mask)
    frame["actions"] = [from_canonical_action(int(i), side) for i in legal]
    for agent in agents:
        logits, value = agent.evaluate(obs)
        dist = torch.distributions.Categorical(logits=logits)
        frame["policies"].append({
            "chosen": from_canonical_action(int(logits.argmax().item()), side),
            "prob": [round(p, 7) for p in dist.probs[0, legal].tolist()],
            "entropy": round(dist.entropy().item(), 4),
            "value": round(value.item(), 4),
        })
    return frame


def scenario(env: WargameEnv) -> dict:
    shape = BOARD_SHAPES[env.layout.board_shape]
    return {"site": shape.name, "obstacle_kind": shape.obstacle_kind, "theater": env.doctrine.name,
            "terrain": env.terrain.tolist(), "hq": list(env.layout.hq)}


def paired_runs(agents: tuple[PolicyAgent, PolicyAgent], theater: str, site: str, seed: int) -> dict:
    """Reset opponent and environment RNGs for each run. Align on Blue decision number."""
    runs = []
    for actor in range(2):
        env = WargameEnv(doctrine=theater, board_shape=site, seed=seed)
        opponent = TacticalBot(aggression=1.0, noise=0.10, seed=seed + 202)
        frames = []
        while not env.done:
            if env.current_player == 0:
                frame = position(env, agents)
                frames.append(frame)
                env.step(frame["policies"][actor]["chosen"])
            else:
                env.step(opponent.act(env))
        frames.append(position(env, agents))
        runs.append(frames)

    # Up to the first different order the two states are identical by construction.
    split = next((i for i, frame in enumerate(runs[0][:-1])
                  if frame["policies"][0]["chosen"] != frame["policies"][1]["chosen"]), None)
    return {**scenario(env), "seed": seed, "runs": runs, "split": split}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs=2, type=Path)
    parser.add_argument("--labels", nargs=2)
    parser.add_argument("--site", default="aspern_essling", choices=BOARD_SHAPES)
    parser.add_argument("--theater", default="schwerpunkt")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    a, b = [PolicyAgent(path, deterministic=True) for path in args.checkpoints]
    data = paired_runs((a, b), args.theater, args.site, args.seed)
    data["labels"] = args.labels or [path.stem for path in args.checkpoints]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(args.out, [len(r) - 1 for r in data["runs"]], "Blue decisions, split index", data["split"])


if __name__ == "__main__":
    main()
