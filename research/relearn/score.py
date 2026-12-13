"""Score real turn-four images and an independent test of the original crossing task."""

import argparse
from pathlib import Path

from clausewitz.llm.choice_probe import decision
from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.route_learning import restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.alignment.probe import item, run_case
from research.intervention.skills import PROJECTOR, VLM, digest, evaluate, signature
from research.intervention.vision import render
from research.relearn.blend import select
from research.relearn.games import OUT, restore as restore_game
from research.relearn.learn import ARMS, development, lock, routes
from research.selective.learn import model

FITTED = (*ARMS, "blend")
METHODS = ("start", "gap", *FITTED)


def selections(root, train, dev, plan):
    chosen = lock(root, train, dev, plan)
    blend = select(root, dev)
    if chosen != read(root / "lock.json") or blend != read(root / "blend/lock.json"):
        raise ValueError("Checkpoint selection changed")
    chosen["models"]["blend"] = blend
    return chosen


def panel(root, excluded, replica=False):
    if replica:
        previous = read(root / "test/start.json")["rows"]
        excluded = excluded + [r["inputs"] for r in previous]
        root = root / "replica"
    games = [restore_game(root, i, replica) for i in range(128)]
    images = [render(env) for env, _ in games]
    crossing = {} if replica else routes(True)
    hashes = [signature(item(im, "plain")) for im in images]
    hashes += [signature(sample) for pair in crossing.values() for sample in pair]
    ids = [tuple(pair) for pair in excluded + hashes]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate training, validation or test observation")
    return images, crossing, [runs for _, runs in games]


def reload_model(policy, root, name, chosen):
    import mlx.core as mx

    spec = chosen["models"][name]
    file = root / name / f"{spec['step']}.safetensors"
    if digest(file) != spec["hash"]:
        raise ValueError("Wrong selected weights")
    restore(policy.model, mx.load(str(file)))
    policy.model.eval()


def score(root, replica=False):
    chosen = selections(root, *development())
    images, crossing, _ = panel(root, read(root / "config.json")["ids"], replica)
    folder = (root / "replica" if replica else root) / "test"
    folder.mkdir(exist_ok=True)
    policy, initial = model("projector")
    if replica:
        from research.relearn.readout import score_images
        policy.model.eval()
        score_images(policy, root, images, replica=True)
    methods = ("start", "ce") if replica else METHODS
    for name in methods:
        sha = PROJECTOR
        if name in FITTED:
            reload_model(policy, root, name, chosen)
            sha = chosen["models"][name]["hash"]
        else:
            restore(policy.model, initial)
        policy.model.eval()
        cfg = dict(arm=name, model=VLM.name, hash=sha, versions=runtime_versions())
        path = folder / f"{name}.json"
        data = read(path) if path.exists() else dict(config=cfg, rows=[])
        rows = data["rows"]
        if data["config"] != cfg or len(rows) > len(images):
            raise ValueError("Changed inference settings")
        for i, im in enumerate(images):
            sample = item(im, "gap64" if name == "gap" else "plain")
            if i < len(rows):
                r = rows[i]
                if (r["index"] != i or signature(sample) != r["inputs"]
                        or decision(r["margins"]) != r["choice"]):
                    raise ValueError("Invalid partial result")
                continue
            rows.append(dict(index=i, **run_case(policy, sample)))
            if len(rows) % 16 == 0:
                write(path, data)
                print(name, len(rows), flush=True)
        if crossing and name != "gap" and "crossings" not in data:
            data["crossings"] = evaluate(policy, list(crossing), crossing)
            write(path, data)
        print(name, "done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--replica", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replica)
