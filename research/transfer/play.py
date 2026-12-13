"""Score legal moves with the final frozen checkpoints and play complete games."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.maps import TRANSFER_SITES
from research.direct.arena import advance, file
from research.direct.games import (
    THEATER_ORDER,
    WINDOW,
    active,
    actors,
    champion,
    initialize,
    legal,
    result,
    seed,
    world,
)
from research.direct.play import activate, save_or_check
from research.direct.policy import create, features, prepare_image
from research.transfer.games import PANELS, choice, opening, source, tasks
from research.transfer.learn import OUT, PREVIOUS, signature, view


def query(policy, env, arm, swap=False):
    board = view(env, arm, swap)
    inputs = prepare_image(policy, env, board)
    logits = policy.model.move_head(features(policy.model, inputs))[:, 0].tolist()
    actions = legal(env)
    row = dict(
        inputs=signature(env, board),
        actions=actions,
        logits=logits,
        pick=actions[int(np.argmax(logits))],
    )
    choice(env, row, arm, swap)
    return row


def infer(policy, folder, task, k, arm, sha):
    side = k % 2
    env = opening(folder, k, task, side, read(file(folder, "starts", k)))
    rows = []
    swapped = None
    for i in range(WINDOW):
        if not active(env, side):
            break
        advance(env, task, side, i)
        rows.append(query(policy, env, arm))
        if task["split"] == "new" and i == 0:
            swapped = query(policy, env, arm, True)
        env.step(rows[-1]["pick"])
    return dict(weights=sha, rows=rows, swapped=swapped)


def match(policy, sha, k, record=None):
    i, side = divmod(k, 2)
    task = dict(
        split="exhibition", campaign=THEATER_ORDER[i], site=TRANSFER_SITES[i], seed=220000000 + i
    )
    env = world(task)
    rival = actors(champion(), seed(task, side, 0), "defer")[1] if record is None else None
    moves, choices = [], []
    while not env.done:
        if env.current_player == side:
            row = query(policy, env, "guided") if record is None else record["choices"][len(choices)]
            choice(env, row, "guided")
            choices.append(row)
            action = row["pick"]
        else:
            action = int(rival.act(env)) if record is None else record["moves"][len(moves)]
        moves.append(action)
        env.step(action)
    return dict(task=task, side=side, weights=sha, moves=moves, choices=choices, **result(env, side))


def score(root, previous, mode):
    t = monotonic()
    policy, _ = create()
    for split, (_, _, _, arms) in PANELS.items():
        folder = root / split
        panel = tasks(split)
        for arm in arms:
            sha = activate(policy, *source(root, previous, arm), 3)
            for k in range(len(panel) * 2):
                path = file(folder / "answers", arm, k)
                path.parent.mkdir(exist_ok=True, parents=True)
                if mode == "verify" and not path.exists():
                    raise FileNotFoundError(path)
                if mode == "verify" or not path.exists():
                    save_or_check(path, infer(policy, folder, panel[k // 2], k, arm, sha))
                if k % 10 == 9 or k == 0:
                    print(split, arm, k + 1, round(monotonic() - t, 1), flush=True)
    sha = activate(policy, root, "guided", 3)
    for k in range(8):
        path = file(root, "exhibition", k)
        path.parent.mkdir(exist_ok=True, parents=True)
        if mode == "verify" and not path.exists():
            raise FileNotFoundError(path)
        if mode == "verify" or not path.exists():
            save_or_check(path, match(policy, sha, k))
        print("full", k, round(monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("score", "verify"))
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PREVIOUS)
    args = cli.parse_args()
    initialize()
    score(args.root, args.previous, args.mode)
