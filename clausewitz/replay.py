"""Export turn-by-turn Clausewitzian Kriegsspiel replays across all 4 operational campaigns."""

from __future__ import annotations

import json
from pathlib import Path

from clausewitz.doctrine import THEATER_ORDER, UNIT_CODES
from clausewitz.game import WargameEnv
from clausewitz.opponents import TacticalBot


def record_match(theater: str, seed: int = 42, max_steps: int = 1200) -> dict:
    """Play a full TacticalBot vs TacticalBot campaign and export frame-by-frame telemetry."""
    env = WargameEnv(doctrine=theater, seed=seed, record_history=True)
    bot0 = TacticalBot(aggression=1.05, noise=0.14, seed=seed + 1)
    bot1 = TacticalBot(aggression=1.0, noise=0.14, seed=seed + 2)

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


def export_all_replays(out_path: Path, seed: int = 42) -> None:
    replays = []
    for i, th in enumerate(THEATER_ORDER):
        match = record_match(th, seed=seed + i * 7)
        replays.append(match)
        print(
            f"Recorded {th:<20} | turns={match['total_turns']:2d} | "
            f"frames={len(match['frames']):3d} | winner=P{match['winner']} ({match['end_reason']})"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"replays": replays}, separators=(",", ":")))
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    export_all_replays(Path("docs/data/replays.json"))
