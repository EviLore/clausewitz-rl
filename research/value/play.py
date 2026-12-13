"""Score every checkpoint on fixed probes and deploy two locked players in full games."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from clausewitz.battlefields import BATTLES
from clausewitz.llm.route_learning import restore
from clausewitz.llm.route_report import read
from research.direct.arena import file
from research.direct.games import (
    THEATER_ORDER,
    actors,
    champion,
    initialize,
    result,
    seed,
    world,
)
from research.direct.play import activate, save_or_check
from research.value.games import ARMS, OUT, STAGES, N, start, task
from research.value.policy import PARENT, model, query, validate

# Use previously documented motifs in four different symmetric footprints.
# Register only for construction within this standalone research process.
VARIANTS = {
    "talavera": (
        "############",
        "##..........",
        "#..........#",
        "...........#",
        "..^^.......#",
        "..^......###",
    ),
    "busaco": (
        "###.....####",
        "##.......###",
        "#.........##",
        "#.^^.......#",
        "....^^......",
        "......^^....",
    ),
    "badajoz": (
        "#..........#",
        "............",
        ".#...++...#.",
        ".##..++..##.",
        "...#.==.#...",
        "...#....#...",
    ),
    "quatre_bras": (
        "###......###",
        "##........##",
        "##...==...##",
        "#....==....#",
        ".....==.....",
        "##========##",
    ),
}
PLAYERS = ("champion", "guided", "combined")


def cases():
    return [
        dict(split="arena", campaign=c, site=s, seed=270000000 + 4 * i + j)
        for i, c in enumerate(THEATER_ORDER)
        for j, s in enumerate(VARIANTS)
    ]


def arena(t):
    key = t["site"]
    with patch.dict(BATTLES, {key: replace(BATTLES[key], rows=VARIANTS[key])}):
        return world(t)


def match(policy, player, k, sha, saved=None):
    t, side = cases()[k // 2], k % 2
    env = arena(t)
    if saved is None:
        agents = actors(champion(), seed(t, side, 0), "defer")
    moves, choices = [], []
    while not env.done:
        if player != "champion" and env.current_player == side:
            row = query(policy, env) if saved is None else saved["choices"][len(choices)]
            validate(env, row)
            choices.append(row)
            move = row["pick"]
        elif saved is not None:
            move = saved["moves"][len(moves)]
        else:
            move = int(agents[int(env.current_player != side)].act(env))
        moves.append(move)
        env.step(move)
    return dict(task=t, side=side, weights=sha, moves=moves, choices=choices, **result(env, side))


def probe(root, policy, arm, st, sha):
    rows = []
    for k in range(N * len(STAGES)):
        data = read(file(root, "probe", k))
        _, env = start(task("probe", k), k % 2, data["start"])
        rows.append(None if env.done else query(policy, env))
    return dict(arm=arm, stage=st, weights=sha, rows=rows)


def execute(root, mode):
    from research.direct.games import CHAMPION

    t = monotonic()
    if mode != "controls":
        policy, initial = model()
    if mode in ("probes", "verify", "all"):
        for arm in ("guided", *ARMS):
            for st in [-1] if arm == "guided" else range(len(STAGES)):
                out = file(root / "predictions", arm, st + 1)
                out.parent.mkdir(exist_ok=True, parents=True)
                if mode != "verify" and out.exists():
                    continue
                if mode == "verify" and not out.exists():
                    raise FileNotFoundError(out)
                sha = PARENT if st == -1 else activate(policy, root, arm, st)
                save_or_check(out, probe(root, policy, arm, st, sha))
                print("probe", arm, st, round(monotonic() - t), flush=True)
    if mode == "probes":
        return
    for name in ["champion"] if mode == "controls" else ["combined", "guided"]:
        if name == "champion":
            policy, sha = None, CHAMPION
        elif name == "guided":
            restore(policy.model, initial)
            sha = PARENT
        else:
            sha = activate(policy, root, name, len(STAGES) - 1)
        for k in range(len(cases()) * 2):
            out = file(root / "matches", name, k)
            out.parent.mkdir(exist_ok=True, parents=True)
            if mode == "verify" and not out.exists():
                raise FileNotFoundError(out)
            if not out.exists() or mode == "verify":
                save_or_check(out, match(policy, name, k, sha))
            print("match", name, k + 1, round(monotonic() - t), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("controls", "all", "probes", "arena", "verify"))
    cli.add_argument("--root", type=Path, default=OUT)
    args = cli.parse_args()
    initialize()
    execute(args.root, args.mode)
