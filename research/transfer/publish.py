"""Export compact, lossless course examples and a deterministic CPU replay archive."""

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image

from clausewitz.battlefields import BATTLES
from clausewitz.llm.route_report import read
from research.direct.arena import file
from research.direct.games import initialize, world
from research.direct.policy import cells
from research.transfer.games import cases, choice, opening
from research.transfer.learn import ARMS, OUT, view
from research.transfer.salamanca import K
from research.transfer.salamanca import summary as salamanca


def png(board):
    indexed = board.convert("P", palette=Image.Palette.ADAPTIVE, colors=32)
    if indexed.convert("RGB").tobytes() != board.tobytes():
        raise ValueError("Lossy palette")
    buffer = BytesIO()
    indexed.save(buffer, "PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode()


def probability(row):
    x = np.array(row["logits"])
    w = np.exp(x - x.max())
    return (w / w.sum()).round(9).tolist()


def replay_win(root):
    """Display the first autonomous win in panel order, from the player's viewpoint."""
    saved = read(file(root, "exhibition", 1))
    env = world(saved["task"])
    frames = []
    for action in saved["moves"]:
        if env.current_player == saved["side"]:
            row = saved["choices"][len(frames)]
            choice(env, row, "guided")
            if action != row["pick"]:
                raise ValueError("Wrong exhibition move")
            frames.append(
                dict(
                    turn=env.turn,
                    cells=cells(env),
                    image=png(view(env, "guided")),
                    probs=probability(row),
                    index=row["actions"].index(action),
                )
            )
        env.step(action)
    if not env.done or env.winner != saved["side"] or len(frames) != len(saved["choices"]):
        raise ValueError("Incomplete replay")
    return frames


def lesson(root):
    data = dict(
        summary=read(root / "summary.json"),
        records=[],
        win=replay_win(root),
        history={k: [b.description, b.source] for k, b in BATTLES.items()},
    )
    alternatives = read(root / "alternatives" / "summary.json")
    for split, k, task, side, arms in cases():
        folder = root / split
        saved = read(file(folder, "starts", k))
        env = opening(folder, k, task, side, saved)
        rec = dict(**task, side=side, outcomes={}, teacher=saved["teacher"])
        data["records"].append(rec)
        for a in ("champion", *arms):
            rec["outcomes"][a] = [g["score"] for g in read(file(folder, a, k))["games"]]
        if env.done:
            continue
        rec["cells"] = cells(env)
        if split == "new" and k == K:
            rec["rollouts"] = salamanca(root)["means"]
        if split == "new" and k in alternatives["keys"]:
            pair = read(file(root, "alternatives", k))
            rec["pair"] = [
                sum(g["score"] for g in pair[name + "_games"]) for name in ("teacher", "guided")
            ]
        rec["images"] = {}
        rec["players"] = {}
        for arm in arms:
            key = "pattern" if arm == "guided" else arm
            if key not in rec["images"]:
                rec["images"][key] = png(view(env, arm))
            answers = read(file(folder / "answers", arm, k))
            rows = [answers["rows"][0]]
            if split == "new":
                rows.append(answers["swapped"])
            rec["players"][arm] = [
                dict(probs=probability(r), index=r["actions"].index(r["pick"])) for r in rows
            ]
    return "const transfer = " + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n"


def files(root):
    yield root / "summary.json"
    for arm in ARMS[1:]:
        for name in ("steps.json", "lock.json"):
            yield root / arm / name
    for split, k, _, _, arms in cases():
        folder = root / split
        for name in ("starts", "champion", *arms):
            yield file(folder, name, k)
        for arm in arms:
            yield file(folder / "answers", arm, k)
    for k in range(54):
        yield file(root, "salamanca", k)
    yield root / "alternatives" / "summary.json"
    for k in read(root / "alternatives" / "summary.json")["keys"]:
        yield file(root, "alternatives", k)
    for k in range(8):
        yield file(root, "exhibition", k)


def publish(root, dest):
    js = dest / "docs/data/transfer.js"
    js.parent.mkdir(exist_ok=True, parents=True)
    js.write_text(lesson(root))
    path = dest / "research/data/transfer.zip"
    path.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(path, "w") as z:
        for f in files(root):
            z.writestr(
                ZipInfo("transfer25/" + str(f.relative_to(root))),
                f.read_bytes(),
                compress_type=ZIP_DEFLATED,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--dest", type=Path, default=Path("."))
    args = cli.parse_args()
    initialize()
    publish(args.root, args.dest)
