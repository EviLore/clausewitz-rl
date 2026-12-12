"""Lock the development winner, reload it and score the two held-out banks."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from clausewitz.llm.choice_probe import MODEL, ChoiceModel
from clausewitz.llm.grounding import ROOT, trials
from clausewitz.llm.route_games import novel_trials
from clausewitz.llm.route_learning import attach, restore
from clausewitz.llm.route_report import development, read, route_summary, select
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import assess


def game_controls(root):
    scores = [read(root/"games"/f"{t.seed}.json")["scores"] for t in novel_trials()]
    q = np.mean(scores, axis=-1)
    return dict(unguided=float(q[:,:,2].mean()), fixed_first=float(q[:,:,0].mean()),
                fixed_second=float(q[:,:,1].mean()),
                open_sector=float((q[:,0,0].mean()+q[:,1,1].mean())/2))


def main():
    import mlx.core as mx
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    root = args.root
    study = root/"study"
    summary = development(study, root)
    selected = select(summary)
    adapter = study/selected/"stage4.safetensors"
    lock = dict(selected=selected, adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
                model=Path(args.model).name, dev=summary)
    out = root/"confirmation"
    out.mkdir(exist_ok=True)
    destination = out/"selection.json"
    if destination.exists() and lock != read(destination):
        raise ValueError("Development selection changed")
    write(destination, lock)
    print("Selection locked", selected, flush=True)
    policy = ChoiceModel(args.model)
    results = {"controls": game_controls(root)}
    for name in ("frozen", selected):
        cfg = read(study/name/"config.json")
        if cfg["model"] != lock["model"]:
            raise ValueError("Wrong model snapshot")
        if name != "frozen":
            attach(policy.model, cfg["placement"], cfg["seed"])
            restore(policy.model, mx.load(str(adapter)))
            policy.model.eval()
        check = assess(policy, "dev", ["marked", "gray"], trials("dev")[:1])
        original = [r for r in read(study/name/"dev.json")
                    if r["seed"] == 81000 and r["style"] in ("marked", "gray")]
        if check != original:
            raise ValueError("Fresh model scores differ from saved scores")
        results[name] = {}
        for bank, cases in (("test", trials("test")), ("novel", novel_trials())):
            path = out/f"{name}_{bank}.json"
            styles = ["marked", "gray", "tint"]
            if path.exists():
                rows = read(path)
            else:
                rows = assess(policy, bank, styles, cases)
                write(path, rows)
            metrics = {s: route_summary(rows, cases, s, bank, root) for s in styles}
            results[name][bank] = metrics
            print(name, bank, metrics["marked"], flush=True)
    write(out/"summary.json", results)


if __name__ == "__main__":
    main()
