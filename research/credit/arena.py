"""Locked autonomous games on two transfer layouts crossed with four campaigns, both seats."""

import argparse
from pathlib import Path
from time import monotonic

from clausewitz.llm.route_report import read
from research.credit.panel import ARMS, DEPTHS, OUT, PLAYERS, SIZES, task
from research.direct.arena import file
from research.direct.games import (
    CHAMPION,
    actors,
    champion,
    initialize,
    result,
    seed,
    world,
)
from research.direct.play import activate, save_or_check
from research.value.policy import PARENT, model, query, validate


def identity(root, player):
    if player == "champion":
        return CHAMPION
    if player == "guided":
        return PARENT
    return read(root / player / "lock.json")["stages"][-1]["hash"]


def match(policy, player, k, sha, saved=None):
    t, side = task("arena", k), k % 2
    env = world(t)
    if saved is None:
        agents = actors(champion(), seed(t, side, 0), "defer")
    moves, choices = [], []
    while not env.done:
        if player != "champion" and env.current_player == side:
            row = query(policy, env) if saved is None else saved["choices"][len(choices)]
            validate(env, row)
            if any(v != 0.5 for v in row["values"]):
                raise ValueError("Value row active")
            choices.append(row)
            move = row["pick"]
        elif saved is not None:
            move = saved["moves"][len(moves)]
        else:
            move = int(agents[int(env.current_player != side)].act(env))
        moves.append(move)
        env.step(move)
    return dict(task=t, side=side, weights=sha, moves=moves, choices=choices, **result(env, side))


def run(root, players, recompute):
    clock = monotonic()
    policy = None
    for name in PLAYERS:
        if name not in players:
            continue
        if name != "champion" and policy is None:
            policy, _ = model()
        sha = identity(root, name)
        if name in ARMS and activate(policy, root, name, len(DEPTHS) - 1) != sha:
            raise ValueError("Checkpoint mismatch")
        for k in range(SIZES["arena"]):
            dest = file(root / "matches", name, k)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if recompute and not dest.exists():
                raise FileNotFoundError(dest)
            if recompute or not dest.exists():
                save_or_check(dest, match(policy, name, k, sha))
            print(name, k + 1, round(monotonic() - clock), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--players", nargs="+", choices=PLAYERS, default=list(PLAYERS))
    cli.add_argument("--recompute", action="store_true")
    args = cli.parse_args()
    initialize()
    run(args.root, args.players, args.recompute)
