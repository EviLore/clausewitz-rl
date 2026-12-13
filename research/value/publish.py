"""Export the course data and all CPU-verifiable research records."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from clausewitz.llm.route_report import read
from clausewitz.maps import BOARD_SHAPES
from research.direct.arena import file
from research.direct.games import initialize
from research.direct.policy import cells
from research.transfer.learn import view
from research.transfer.publish import png, probability
from research.value.analysis import probes
from research.value.chart import chart
from research.value.games import ARMS, OUT, STAGES, N, task
from research.value.play import PLAYERS, arena, cases
from research.value.policy import validate
from research.value.sample import position, priority


def describe(env, row):
    return dict(
        cells=cells(env),
        image=png(view(env, "guided")),
        pick=row["actions"].index(row["pick"]),
        probs=probability(row),
        values=row["values"],
    )


def example(root, arm, k):
    rec = read(file(root / arm, "examples", k))
    if rec["label"] is None:
        return None
    data = rec["label"]
    t = task("train", k)
    env = position(root, k, rec["rows"])
    return dict(
        k=k,
        seed=t["seed"],
        site=BOARD_SHAPES[t["site"]].name,
        rollin=len(rec["rows"]),
        priority=priority(rec),
        teacher=data["teacher"],
        ids=data["ids"],
        outcomes=[[g["score"] for g in r] for r in data["games"]],
        **describe(env, rec["decision"]),
    )


def first_difference(root, k):
    """Both models and their rivals have made the same moves up to this observation."""
    a, b = [read(file(root / "matches", name, k)) for name in ("guided", "combined")]
    env = arena(cases()[k // 2])
    n = 0
    for left, right in zip(a["moves"], b["moves"]):
        if left != right:
            if env.current_player != k % 2:
                raise ValueError("Opponent diverged before Qwen")
            old, new = a["choices"][n], b["choices"][n]
            validate(env, old)
            validate(env, new)
            if old["pick"] != left or new["pick"] != right:
                raise ValueError("Mismatched decisions")
            return dict(
                turn=env.turn,
                n=n + 1,
                prior=old["actions"].index(left),
                original=probability(old),
                **describe(env, new),
            )
        if env.current_player == k % 2:
            n += 1
        env.step(left)
    if not env.done or a["moves"] != b["moves"]:
        raise ValueError("Unmatched prefix")
    return None


def lesson(root):
    summary = read(root / "summary.json")
    examples = {a: [e for k in range(N * len(STAGES)) if (e := example(root, a, k))] for a in ARMS}
    panel = probes(root)
    snapshots = {}
    for name in ("guided", *ARMS):
        snapshots[name] = []
        for st in [0] if name == "guided" else range(1, len(STAGES) + 1):
            rows = read(file(root / "predictions", name, st))["rows"]
            snapshots[name].append([None if r is None else r["actions"].index(r["pick"]) for r in rows])
    final = read(file(root / "predictions", "combined", len(STAGES)))["rows"]
    boards = []
    for k, (env, record) in enumerate(panel):
        if env.done:
            boards.append(None)
            continue
        boards.append(
            dict(
                seed=task("probe", k)["seed"],
                cells=cells(env),
                logits=final[k]["logits"],
                values=final[k]["values"],
                image=png(view(env, "guided")),
                results=[[g["score"] for g in r] for r in record["trials"]],
            )
        )
    return dict(
        summary=summary,
        differences=[first_difference(root, k) for k in range(2 * len(cases()))],
        arms=ARMS,
        stages=STAGES,
        examples=examples,
        boards=boards,
        snapshots=snapshots,
        maps=[BOARD_SHAPES[t["site"]].name.split(" (")[0] for t in cases()[:4]],
    )


def files(root):
    yield root / "summary.json"
    for k in range(N * len(STAGES)):
        yield file(root, "train", k)
        yield file(root, "probe", k)
        for arm in ARMS:
            yield file(root / arm, "examples", k)
    for arm in ARMS:
        yield root / arm / "lock.json"
        yield root / arm / "steps.json"
        for st in range(1, len(STAGES) + 1):
            yield file(root / "predictions", arm, st)
    yield file(root / "predictions", "guided", 0)
    for name in PLAYERS:
        for k in range(2 * len(cases())):
            yield file(root / "matches", name, k)
            yield file(root / "handoff", name, k)


def export(root, dest):
    content = lesson(root)
    js = dest / "docs/data/value.js"
    js.parent.mkdir(parents=True, exist_ok=True)
    chart(content["summary"], js.with_suffix(".png"))
    js.write_text("const study = " + json.dumps(content, allow_nan=False, separators=(",", ":")) + ";\n")
    path = dest / "research/data/value.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        for f in files(root):
            archive.writestr(
                ZipInfo("value/" + str(f.relative_to(root))), f.read_bytes(), compress_type=ZIP_DEFLATED
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--dest", type=Path, default=Path("."))
    args = cli.parse_args()
    initialize()
    export(args.root, args.dest)
