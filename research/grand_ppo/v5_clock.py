"""Distill public teacher orders into a clock-only policy and two matched controls."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
)

from .v5_joint import confirm
from .v5_joint_grid import ARCHIVE as GRID
from .v5_joint_grid import (
    OPPONENTS,
    PLANNING,
    PLANS,
    TRANSFER,
    load,
    packed,
    run_jobs,
    write_new,
)

ADAPTER = Path(__file__).with_name("v5_clock_game.cjs")
ARCHIVE = Path(__file__).with_name("results_v5_clock.json.gz")
PANEL = tuple(range(114921, 114953))
INPUTS = ("onehot", "scalar", "constant")
FITS = (42, 137, 271)
LIMIT = 108
TERMINAL = ("turns", "winner", "standing", "oppStanding", "own", "opp")


def teacher_plan(source):
    digest = confirm(source["data"], source["choices"])
    if digest != source["choices_sha256"]:
        raise ValueError("Invalid grid selection")
    return list(PLANS[source["choices"]["fixed"]["exhaustive"]])


def check_demos(source, teacher, demos):
    expected = [g for g in source["data"]["planning"] if [g["farm"], g["defense"]] == teacher]
    for game, ref in zip(demos, expected, strict=True):
        if (
            any(game[k] != ref[k] for k in ("seed", "opponent", *TERMINAL))
            or game["issued"] != ref["openingOrders"] + ref["laterOrders"]
            or game["skipped"] != 0
            or len(game["actions"]) != ref["turns"]
            or sum(map(len, game["actions"])) != game["issued"]
            or any(len(bundle) > 4 for bundle in game["actions"])
        ):
            raise ValueError("Teacher does not replay planning game")


def features(kind):
    if kind == "onehot":
        return torch.eye(LIMIT)
    x = torch.zeros((LIMIT, LIMIT))
    if kind == "scalar":
        x[:, 0] = torch.linspace(-1, 1, LIMIT)
    elif kind != "constant":
        raise ValueError("Unknown clock input")
    return x


def examples(demos):
    vocab = {}
    turns, labels = [], []
    for game in demos:
        for t, bundle in enumerate(game["actions"]):
            turns.append(t)
            labels.append(vocab.setdefault(packed(bundle), len(vocab)))
    return [json.loads(b) for b in vocab], torch.tensor(turns), torch.tensor(labels)


def fit(demos):
    vocab, turns, labels = examples(demos)
    nonempty = labels != vocab.index([])
    fits = {}
    with torch.random.fork_rng(devices=[]):
        for sd in FITS:
            for kind in INPUTS:
                torch.manual_seed(sd)
                x = features(kind)
                net = nn.Sequential(nn.Linear(LIMIT, 32), nn.Tanh(), nn.Linear(32, len(vocab)))
                optimizer = torch.optim.Adam(net.parameters(), lr=0.02)
                for _ in range(300):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(logits[turns], labels)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                with torch.no_grad():
                    prediction = net(x).argmax(-1)
                    correct = prediction[turns] == labels
                fits[f"{kind}_{sd}"] = {
                    "correct": int(correct.sum()),
                    "active_correct": int(correct[nonempty].sum()),
                    "choices": prediction.tolist(),
                }
    return {"vocab": vocab, "fits": fits, "labels": len(labels), "active_labels": int(nonempty.sum())}


def schedules(model):
    return {k: [model["vocab"][idx] for idx in row["choices"]] for k, row in model["fits"].items()}


def policies(teacher, model):
    unique = {"teacher": {"teacher": teacher}}
    aliases = {}
    for k, seq in schedules(model).items():
        identity = hashlib.sha256(packed(seq)).hexdigest()
        unique[identity] = {"schedule": seq}
        aliases[k] = identity
    return unique, aliases


def run(folder, archive, workers):
    torch.set_num_threads(1)
    assert_disjoint_panels(
        train=PLANNING, transfer=TRANSFER, clock=PANEL, dev=DEV_EVAL_SEEDS, locked=LOCKED_TEST_SEEDS
    )
    if archive.exists():
        raise FileExistsError(archive)
    source = load(GRID)
    teacher = teacher_plan(source)
    demos = run_jobs([(sd, "staff", {"teacher": teacher}) for sd in PLANNING], workers, ADAPTER)
    check_demos(source, teacher, demos)
    print("Teacher replay verified", len(demos), flush=True)
    training = {
        "teacher": teacher,
        "demos": demos,
        "model": fit(demos),
        "grid": source["choices_sha256"],
        "torch_version": str(torch.__version__),
        "adapter": hashlib.sha256(ADAPTER.read_bytes()).hexdigest(),
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "predictions.gz"
    write_new(path, training)
    frozen = hashlib.sha256(packed(training)).hexdigest()
    cases, aliases = policies(teacher, training["model"])
    print("Frozen", frozen, "distinct schedules", len(cases) - 1, flush=True)
    games = {}
    for name, policy in cases.items():
        rows = run_jobs([(s, o, policy) for o in OPPONENTS for s in PANEL], workers, ADAPTER)
        for g in rows:
            g.pop("actions", None)
        games[name] = rows
    if training != load(path) or hashlib.sha256(ADAPTER.read_bytes()).hexdigest() != training["adapter"]:
        raise ValueError("Policy changed during evaluation")
    write_new(
        archive, {"training": training, "training_sha256": frozen, "games": games, "aliases": aliases}
    )
    print("Complete", sum(map(len, games.values())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.folder, args.archive, args.workers)
