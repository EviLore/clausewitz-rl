"""Recompute direct Qwen choices and play full matches from the opening."""

import argparse
import time
import numpy as np
from pathlib import Path


from clausewitz.llm.route_learning import restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.direct.arena import check_choice, file, infer, keys, query
from research.direct.games import (
    OUT,
    SITES,
    THEATER_ORDER,
    actors,
    champion,
    initialize,
    result,
    seed,
    world,
)
from research.direct.learn import ARMS, SIZE, check, checkpoint
from research.direct.policy import create
from research.intervention.skills import digest


def activate(policy, root, arm, st):
    import mlx.core as mx

    path = checkpoint(root, arm, st)
    sha = read(root / arm / "lock.json")["stages"][st]["hash"]
    if digest(path) != sha:
        raise ValueError("Checkpoint changed")
    restore(policy.model, mx.load(str(path)))
    policy.model.eval()
    return sha


def exhibition(i):
    return dict(split="exhibition", campaign=THEATER_ORDER[i], site=SITES[3 * i], seed=180000000 + i)


def match(policy, sha, task, side, record=None):
    env = world(task)
    rival = actors(champion(), seed(task, side, 0), "defer")[1] if record is None else None
    moves, choices = [], []
    while not env.done:
        if env.current_player == side:
            if record is None:
                row = query(policy, env)
            else:
                row = record["choices"][len(choices)]
                check_choice(env, row)
            choices.append(row)
            action = row["pick"]
        else:
            action = int(rival.act(env)) if record is None else record["moves"][len(moves)]
        moves.append(action)
        env.step(action)
    return dict(task=task, side=side, weights=sha, moves=moves, choices=choices, **result(env, side))


def save_or_check(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Uncached predictions changed for {path}")
    else:
        write(path, data)


def score(root, verify=False):
    policy, _ = create()
    t = time.monotonic()
    for player in (*ARMS, "mask"):
        arm = "replay" if player == "mask" else player
        check(root, arm, weights=True)
        for st in [3] if player in ("readout", "mask") else [3, 0, 1, 2]:
            name = player if st == 3 else arm + "_early"
            sha = activate(policy, root, arm, st)
            for k in keys(name):
                if st != 3 and k // SIZE != st:
                    continue
                path = file(root / "answers", name, k)
                path.parent.mkdir(exist_ok=True, parents=True)
                if verify and not path.exists():
                    raise FileNotFoundError(path)
                if verify or not path.exists():
                    save_or_check(path, infer(root, k, policy, sha, player == "mask"))
                if k % 10 == 9:
                    print(name, k + 1, round(time.monotonic() - t, 1), flush=True)
    sha = activate(policy, root, "replay", 3)
    for k in range(8):
        path = file(root, "exhibition", k)
        path.parent.mkdir(parents=True, exist_ok=True)
        if verify and not path.exists():
            raise FileNotFoundError(path)
        if verify or not path.exists():
            save_or_check(path, match(policy, sha, exhibition(k // 2), k % 2))
        data = read(path)
        print("full", k, len(data["choices"]), data["score"], round(time.monotonic() - t, 1), flush=True)


def pixel_test(policy, env):
    """Verify processor packing by changing just one cell in a copy of the board."""
    from unittest.mock import patch
    from research.direct.policy import image, prepare

    im = image(env)
    before = prepare(policy, env)[0]["pixel_values"]
    for h in (0, 6, 63, 143):
        new = im.copy()
        x, y = 32 * (h % 12), 32 * (h // 12)
        new.paste((253, 9, 240), (x, y, x + 32, y + 32))
        with patch("research.direct.policy.image", return_value=new):
            after = prepare(policy, env)[0]["pixel_values"]
        changed = np.any(np.asarray(before) != np.asarray(after), axis=1)
        if np.flatnonzero(changed).tolist() != list(range(4 * h, 4 * h + 4)):
            raise ValueError("Image patches do not correspond to action cells")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("score", "verify", "play", "probe"))
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--campaign", choices=THEATER_ORDER, default=THEATER_ORDER[0])
    cli.add_argument("--site", choices=SITES, default=SITES[0])
    cli.add_argument("--seed", type=int, default=190000000)
    cli.add_argument("--side", type=int, choices=(0, 1), default=0)
    cli.add_argument("--arm", choices=ARMS, default="replay")
    args = cli.parse_args()
    initialize()
    if args.mode in ("score", "verify"):
        score(args.root, args.mode == "verify")
    else:
        policy, _ = create()
        sha = activate(policy, args.root, args.arm, 3)
        task = dict(split="live", campaign=args.campaign, site=args.site, seed=args.seed)
        if args.mode == "probe":
            from research.direct.arena import start

            for k in (0, 1):
                env = start(args.root, k)
                pixel_test(policy, env)
                print("pixel test passed", k)
            for arm in ARMS:
                sha = activate(policy, args.root, arm, 3)
                for k in (0, 1, 20, 21, 40, 41, 60, 61):
                    if read(file(args.root / "answers", arm, k)) != infer(args.root, k, policy, sha):
                        raise ValueError("Uncached decisions changed")
                print("verified", arm)
        else:
            game = match(policy, sha, task, args.side)
            print(
                dict(
                    score=game["score"],
                    reason=game["reason"],
                    decisions=len(game["choices"]),
                    moves=game["moves"],
                )
            )
