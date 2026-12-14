"""Reconstruct sampled actions, including Stop, from the same legal masks."""
import argparse
import json
from pathlib import Path

import numpy as np

from clausewitz.grand import GrandEnv
from .orders import components, decode, roster
from .rollout import DEFAULT


def trace_for(obs, routes, limit, orders):
    actors = roster(obs)
    choices = []
    for order in orders:
        who = order["c"], order.get("unit")
        slot = next((k for k, v in actors.items() if v[:2] == who), None)
        if slot is None:
            raise ValueError("Unavailable actor")
        choices.extend([2 if who[1] is not None else 1, slot, obs["modes"].index(order["mode"])])
        if "target" in order:
            choices.append(order["target"])
        if obs["turn"] < limit:
            choices.append(int("at" in order))
            if "at" in order:
                choices.append(order["at"] - 1)
    if len(orders) < obs["capacity"]:
        choices.append(0)

    def replay(head, actor, valid):
        if not choices:
            raise ValueError("Missing choice")
        index = np.flatnonzero(valid == choices.pop(0))
        if len(index) != 1:
            raise ValueError(f"Invalid {head} for actor {actor}")
        return index[0]

    rebuilt, trace = decode(obs, routes, limit, replay)
    if choices or rebuilt != orders:
        raise ValueError("Noncanonical or overwritten order")
    return trace


def verify(doc, keep=()):
    """No model or private simulator state required. Keep selected pre-action observations."""
    config = doc["config"]
    selected = []
    with GrandEnv() as env:
        a = env.reset(site=config["site"], seed=config["game_seed"])
        limit = env.terrain["limit"]
        routes = components(env.terrain["tiles"], a["width"])
        if not doc["turns"]:
            raise ValueError("Empty episode")
        for t, pair in enumerate(doc["turns"]):
            if a["done"] or len(pair) != 2:
                raise ValueError("Malformed episode")
            for side, obs in enumerate((a, env.view(1))):
                step = pair[side]
                if not isinstance(step["orders"], list):
                    raise ValueError("Only explicit orders are permitted")
                trace = trace_for(obs, routes, limit, step["orders"])
                if len(trace) != step["factors"] or not np.isfinite(step["logp"]):
                    raise ValueError("Invalid likelihood record")
                if t in keep:
                    selected.append((obs, trace, step["logp"]))
            a, reward, done = env.step(pair[0]["orders"], opponent=pair[1]["orders"])
            if not done and reward:
                raise ValueError("Unexpected intermediate reward")
        if not done or doc.get("returns") != [reward, -reward]:
            raise ValueError("Missing or incorrect terminal reward")
        if doc["score"] != [s["score"] for s in a["strategy"]["result"]["sides"]]:
            raise ValueError("Score mismatch")
        return env.terrain, selected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    episode = json.loads((p.parse_args().root/"episode.json").read_text())
    verify(episode)
    print("Verified", len(episode["turns"]), "turns", episode["returns"])
