"""Evaluate both updated components and reset each one on the training positions."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_learning import restore as restore_weights
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.midgame.games import OPTIONS, cases, file, restore
from research.priority.games import AUDIT, OUT as AUDIT_ROOT, audit_path
from research.qwenrl.board import OUT, PREVIOUS, rewards
from research.qwenrl.learn import verify
from research.qwenrl.score import infer
from research.selective.learn import model

MODES = ("projector", "lora", "joint")


def assemble(initial, trained, mode):
    if (mode not in MODES or initial.keys() != trained.keys()
            or any(not k.startswith(("vision_tower.", "language_model.")) for k in initial)):
        raise ValueError("Bad component configuration")
    if mode == "joint":
        return dict(trained)
    part = "vision_tower." if mode == "projector" else "language_model."
    return {k: trained[k] if k.startswith(part) else v for k,v in initial.items()}


def run(root, previous):
    import mlx.core as mx

    verify(root, previous)
    policy, initial = model("joint")
    trained = mx.load(str(root / "stage4.safetensors"))
    panel = cases("train")
    refs = read(root / "reference.json")
    for mode in MODES:
        restore_weights(policy.model, assemble(initial, trained, mode))
        policy.model.eval()
        path = root / f"reset-{mode}.json"
        records = read(path) if path.exists() else {}
        for label, ref in refs.items():
            if label in records:
                continue
            idx = int(label)
            t = panel[idx//2]
            row = read(file(previous, t))["rows"][idx%2]
            info = infer(policy, restore(t, row))
            if info["inputs"] != ref["inputs"]:
                raise ValueError("New training image")
            records[label] = info
            if len(records)%16 == 0:
                write(path, records)
                print(mode, len(records), flush=True)
        write(path, records)


def audit(root, previous_audit):
    refs = read(root / "reference.json")
    panel = cases("train")
    fresh = []
    for label in refs:
        idx = int(label)
        t = panel[idx//2]
        row = read(audit_path(previous_audit, t))
        if row["draws"] != list(AUDIT) or row["case"] != t or row["options"] != list(OPTIONS):
            raise ValueError("Different audit")
        fresh.append(rewards(dict(pairs=row["rows"][idx%2])))
    q = np.asarray([v["returns"] for v in refs.values()])
    metrics = {}
    base = None
    for mode in ("start", *MODES):
        records = refs if mode == "start" else read(root / f"reset-{mode}.json")
        if records.keys() != refs.keys():
            raise ValueError("Inconsistent training panel")
        delta = []
        for label, ref in refs.items():
            rec = records[label]
            a,b = rec["margins"]
            if (rec["inputs"] != ref["inputs"] or not np.isfinite([a,b]).all()
                    or ("choice" in rec and rec["choice"] != int(a < b))):
                raise ValueError("Invalid training-board decision")
            delta.append((a-b)/2)
        gap = np.array(delta)
        if base is None:
            base = gap
        pick = (gap < 0).astype(int)
        idx = np.arange(len(gap))
        metrics[mode] = dict(switches=int(pick.sum()), flips=int((pick != (base < 0)).sum()),
                             logit_change=float(np.abs(gap-base).mean()),
                             train=float(q[idx, pick].mean()),
                             fresh=float(np.asarray(fresh)[idx, pick].mean()))
    return metrics


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PREVIOUS)
    cli.add_argument("--audit", type=Path, default=AUDIT_ROOT)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify:
        run(args.root, args.previous)
    print(audit(args.root, args.audit))
