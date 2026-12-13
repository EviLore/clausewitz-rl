"""Embed measured choices in the offline course and package only reproducible records."""

import argparse
import base64
import io
import json
import re
import zipfile
from pathlib import Path

from PIL import Image

from clausewitz.llm.route_report import read
from research.direct.arena import PLAYERS, advance, case, check_choice, file, keys, start
from research.direct.diagnose import MODELS
from research.direct.games import OUT, path, position, rewards, world
from research.direct.learn import ARMS
from research.direct.policy import cells, image


def sources(root):
    yield root / "summary.json"
    yield root / "diagnostic" / "swap.json"
    for name in MODELS:
        yield root / "diagnostic" / f"{name}.json"
    for arm in ARMS:
        yield root / arm / "steps.json"
        yield root / arm / "lock.json"
    for k in range(80):
        yield path(root, k)
        yield file(root, "starts", k)
    for name in PLAYERS:
        for k in keys(name):
            yield file(root, name, k)
            if name not in ("champion", "greedy", "one"):
                yield file(root / "answers", name, k)
    for k in range(8):
        yield file(root, "exhibition", k)


def encode(env, masked=False):
    buf = io.BytesIO()
    rgb = image(env, masked)
    palette = rgb.convert("P", palette=Image.Palette.ADAPTIVE, colors=32)
    if palette.convert("RGB").tobytes() != rgb.tobytes():
        raise ValueError("Image changed while packing")
    palette.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def frame(env, row, masked=False):
    check_choice(env, row, masked)
    return dict(turn=env.turn, cells=cells(env), logits=row["logits"], image=encode(env, masked))


def series(root, name, k):
    task, side = case(k)
    env = start(root, k)
    frames = []
    for i, row in enumerate(read(file(root / "answers", name, k))["rows"]):
        advance(env, task, side, i)
        frames.append(frame(env, row, name == "mask"))
        env.step(row["pick"])
    return frames


def full(root, k):
    record = read(file(root, "exhibition", k))
    env = world(record["task"])
    frames = []
    for a in record["moves"]:
        if env.current_player == record["side"]:
            row = record["choices"][len(frames)]
            if row["pick"] != a:
                raise ValueError("Unexpected exhibition move")
            frames.append(frame(env, row))
        env.step(a)
    return dict(task=record["task"], side=record["side"], score=record["score"], reason=record["reason"], frames=frames)


def payload(root):
    fit = read(path(root, 0))
    env = position(fit)
    example = {n: series(root, n, 0) for n in ("replay", "mask", "sequential", "readout")}
    swap = read(root / "diagnostic" / "swap.json")["rows"]["0"]
    example["swap"] = [frame(start(root, 0), swap, "swap")]
    return dict(
        training=dict(
            image=encode(env),
            cells=cells(env),
            returns=rewards(fit).tolist(),
            logits={
                name: read(root / "diagnostic" / f"{name}.json")["rows"]["0"]["logits"]
                for name in MODELS
            },
            fresh=rewards(fit, True).tolist(),
        ),
        example=example,
        results=read(root / "summary.json"),
        matches=[full(root, k) for k in range(8)],
    )


def publish(root, page, output, archive):
    data = json.dumps(payload(root), separators=(",", ":"), allow_nan=False)
    html, n = re.subn(
        r"^const direct=.*?;$", lambda _: "const direct=" + data + ";", page.read_text(), flags=re.M
    )
    if n != 1:
        raise ValueError("Missing lesson data placeholder")
    output.write_text(html)
    if archive:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for src in sources(root):
                z.write(src, Path("direct") / src.relative_to(root))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--page", type=Path, default=Path("docs/learn.html"))
    cli.add_argument("--output", type=Path, default=Path("docs/learn.html"))
    cli.add_argument("--archive", type=Path)
    args = cli.parse_args()
    publish(args.root, args.page, args.output, args.archive)
