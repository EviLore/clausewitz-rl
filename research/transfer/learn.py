"""Reuse the direct pilot schedule and rewards with matched visual interventions."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from PIL import ImageDraw

from clausewitz.llm.policy_gradient import snapshot
from clausewitz.llm.route_learning import restore, save
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.obs import encode_observation, to_canonical_action, to_canonical_hex
from research.direct.games import OUT as PREVIOUS
from research.direct.games import champion, initialize, legal, path, position, rewards
from research.direct.learn import check, checkpoint
from research.direct.policy import (
    GREEN,
    SEED,
    Adam,
    create,
    image,
    objective,
    prepare_image,
    prompt,
    swap_colors,
)
from research.intervention.skills import digest

OUT = Path("results/transfer25")
ARMS = ("original", "goals", "pattern", "guided")
COEF = 0.15


def view(env, arm, swap=False):
    if arm not in ARMS:
        raise ValueError(arm)
    board = image(env)
    if arm != "original":
        draw = ImageDraw.Draw(board)
        if arm in ("pattern", "guided"):
            # Only use cover already visible to this player. The frame and piece stay intact.
            for h in range(144):
                x, y = 32 * (h % 12), 32 * (h // 12)
                if board.getpixel((x + 4, y + 4)) == GREEN:
                    for j in range(5, 29, 6):
                        draw.rectangle((x + j, y + 4, x + j + 2, y + 6), fill="#14372e")
                        draw.rectangle((x + j, y + 25, x + j + 2, y + 27), fill="#14372e")
        for owner, h in enumerate(env.layout.hq):
            loc = to_canonical_hex(h, env.current_player)
            x, y = 32 * (loc % 12), 32 * (loc // 12)
            color = "#0039aa" if owner == env.current_player else "#b5002f"
            for dx, dy in ((4, 4), (27, 4), (27, 27), (4, 27)):
                a = 1 if dx == 4 else -1
                b = 1 if dy == 4 else -1
                pts = [(x + dx + a * 7, y + dy), (x + dx, y + dy), (x + dx, y + dy + b * 7)]
                draw.line(pts, fill="white", width=4)
                draw.line(pts, fill=color, width=2)
    return swap_colors(board) if swap else board


def signature(env, board):
    return hashlib.sha256(prompt(env).encode() + board.tobytes()).hexdigest()


@torch.no_grad()
def teacher(env):
    obs = encode_observation(env)
    logits, _, _ = champion().model(
        *(
            torch.from_numpy(a).unsqueeze(0)
            for a in (obs.grid, obs.globals, obs.action_mask, obs.doctrine)
        )
    )
    indices = [to_canonical_action(h, env.current_player) for h in legal(env)]
    return torch.softmax(logits[0, indices], dim=0).tolist()


def guided(scores, target):
    import mlx.core as mx
    import mlx.nn as nn

    q, p = target
    loss, stats = objective(scores, q)
    return loss - COEF * mx.sum(mx.array(p) * nn.log_softmax(scores)), stats


def schedule(previous):
    rng = np.random.default_rng(SEED + 1)
    rows = read(previous / "replay" / "steps.json")
    if [row["stage"] for row in rows] != [0] * 11 + [1] * 12 + [2] * 9 + [3] * 10:
        raise ValueError("Expected the direct replay schedule across all four campaigns")
    return [(row["stage"], row["pair"], rng.integers(0, 2, 2).tolist()) for row in rows]


def train(root, previous):
    import mlx.core as mx

    from research.direct.policy import update

    check(previous, "replay", weights=True)
    start = time.monotonic()
    policy, initial = create()
    net = policy.model
    plan = schedule(previous)
    for arm in ARMS[1:]:
        folder = root / arm
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "lock.json").exists():
            raise FileExistsError(folder)
        restore(net, initial)
        opt = Adam(initial, False)
        steps, stages = [], []
        for st in range(4):
            for stage, pair, flips in plan:
                if stage != st:
                    continue
                batch, meta = [], []
                for k, flip in zip(pair, flips, strict=True):
                    record = read(path(previous, k))
                    env = position(record)
                    flip = bool(flip) and arm != "goals"
                    board = view(env, arm, flip)
                    q = rewards(record).tolist()
                    info = dict(k=k, swap=flip, inputs=signature(env, board))
                    if arm == "guided":
                        info["teacher"] = teacher(env)
                        q = (q, info["teacher"])
                    meta.append(info)
                    batch.append((prepare_image(policy, env, board), q))
                stats = update(net, opt, batch, loss_fn=guided if arm == "guided" else objective)
                steps.append(dict(stage=st, examples=meta, **stats))
                write(folder / "steps.json", steps)
                print(arm, st + 1, len(steps), round(time.monotonic() - start, 1), flush=True)
            dest = checkpoint(root, arm, st)
            save(net, dest)
            current = snapshot(net)
            changed = {
                g: int(
                    sum(
                        mx.sum(v != initial[k]) for k, v in current.items() if k.startswith(g + ".")
                    ).item()
                )
                for g in opt.groups
            }
            if min(changed.values()) <= 0:
                raise ValueError(changed)
            stages.append(dict(hash=digest(dest), changed=changed))
        write(
            folder / "lock.json",
            dict(
                arm=arm,
                stages=stages,
                coef=COEF if arm == "guided" else 0.0,
                source=digest(previous / "replay" / "steps.json"),
                steps=digest(folder / "steps.json"),
            ),
        )
        del opt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PREVIOUS)
    args = cli.parse_args()
    initialize()
    train(args.root, args.previous)
