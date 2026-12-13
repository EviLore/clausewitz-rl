"""Fresh within-world prompt contrasts, fixed after the first sequential error audit."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.choice_probe import ChoiceModel
from clausewitz.llm.route_learning import restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import route_image, route_prompt
from research.intervention.analysis import check
from research.intervention.games import OUT
from research.intervention.retention import validate
from research.intervention.skills import (
    ARMS, PROJECTOR, VLM, WEIGHTS, attach_merger, boards, digest, evaluate, ring_pair, ring_prompt,
)
from research.roadmap.analysis import ci
from research.roadmap.panel import Rivers

GROUPS = ("bottom_west", "bottom_east", "top_west", "top_east")
CONDITIONS = ("initial", *ARMS)


def trial(i, side, flank):
    return Rivers(THEATER_ORDER[i // 4], side, "river", flank, 131000 + i, i % 4 >= 2)


def routes():
    """Within each world and start side, the two flank prompts share their exact inputs except text."""
    data = {}
    for i in range(16):
        seed = 131000 + i
        for side in (0, 1):
            for flank in (0, 1):
                case = trial(i, side, flank)
                key = seed * 4 + side * 2 + flank
                data[key] = [(route_image(env, side, "marked"),
                              [route_prompt(case, rev, "marked", m) for rev in (False, True)])
                             for m, env in enumerate(case.worlds())]
                if flank:
                    for (a, p), (b, q) in zip(data[key-1], data[key], strict=True):
                        if a.tobytes() != b.tobytes() or p == q:
                            raise ValueError("Failed to control observation within side")
    return data


def markers(root):
    used = set(read(root / "skills/config.json")["keys"]["ring"])
    groups = {name: [] for name in THEATER_ORDER}
    for t, env, _ in boards(root, "test"):
        pair = ring_pair(env)
        if t.seed not in used and pair:
            groups[t.campaign].append((t.seed, pair))
    result = {}
    for group in groups.values():
        if len(group) < 6:
            raise ValueError("Not enough unused ring boards")
        for key, pair in group[:6]:
            result[key] = [(im, [ring_prompt(rev) for rev in (False, True)]) for im in pair]
    return result


def inference(root, tasks):
    import mlx.core as mx

    folder = root / "confirm"
    folder.mkdir(exist_ok=True)
    policy = ChoiceModel(str(VLM))
    attach_merger(policy.model)
    for condition in CONDITIONS:
        source = root / "skills" / condition
        weights, sha = ((WEIGHTS, PROJECTOR) if condition == "initial" else
                        (source / "stage4.safetensors", read(source / "done.json")["checkpoint"]))
        if digest(weights) != sha:
            raise ValueError("Unexpected checkpoint")
        restore(policy.model, mx.load(str(weights)))
        for task, data in tasks.items():
            path = folder / f"{condition}_{task}.json"
            if not path.exists():
                rows = evaluate(policy, list(data), data)
                write(path, dict(checkpoint=sha, rows=rows))
            print(condition, task, flush=True)


def summarize(root, tasks):
    results, scores = {}, {}
    for condition in CONDITIONS:
        sha = (PROJECTOR if condition == "initial" else
               read(root / "skills" / condition / "done.json")["checkpoint"])
        scores[condition] = {}
        for task, data in tasks.items():
            record = read(root / "confirm" / f"{condition}_{task}.json")
            if record["checkpoint"] != sha:
                raise ValueError("Wrong test model")
            measured = validate(record["rows"], list(data), data)
            scores[condition][task] = measured[:, 0]
        x = scores[condition]["route"].reshape(16, 4)
        results[condition] = dict(route=ci(x.mean(axis=1).reshape(4, 4)),
                                  ring=ci(scores[condition]["ring"].reshape(4, 6)),
                                  groups={k: ci(x[:, j].reshape(4, 4)) for j, k in enumerate(GROUPS)})
    loss = (scores["initial"]["route"] - scores["sequential"]["route"]).reshape(16, 4)
    other = loss[:, [0, 2, 3]].mean(axis=1)
    results["loss_contrast"] = ci((loss[:, 1] - other).reshape(4, 4))
    results["other_loss"] = ci(other.reshape(4, 4))
    for name in ("sequential", "exposure"):
        diff = (scores["replay"]["route"] - scores[name]["route"]).reshape(16, 4)
        results[f"replay_vs_{name}"] = dict(
            bottom_east=ci(diff[:, 1].reshape(4, 4)), route=ci(diff.mean(axis=1).reshape(4, 4)),
            ring=ci((scores["replay"]["ring"] - scores[name]["ring"]).reshape(4, 6)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tasks = dict(route=routes(), ring=markers(args.root))
    if not args.verify:
        inference(args.root, tasks)
    result = summarize(args.root, tasks)
    output = args.root / "confirm/summary.json"
    if args.verify:
        check(result, read(output))
    else:
        write(output, result)
    print("Held-out concentration of loss", result["loss_contrast"])
