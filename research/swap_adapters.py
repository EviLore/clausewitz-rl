"""Cross early and late components of the jointly trained model on development data."""

import argparse
from pathlib import Path

import mlx.core as mx

from clausewitz.llm.choice_probe import MODEL, ChoiceModel
from clausewitz.llm.grounding import ROOT, trials
from clausewitz.llm.route_learning import attach, restore
from clausewitz.llm.route_report import read, route_summary
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import assess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    source = args.root/"study"/"both"
    config = read(source/"config.json")
    if config["model"] != Path(args.model).name:
        raise ValueError("Wrong model revision")
    policy = ChoiceModel(args.model)
    attach(policy.model, "both", config["seed"])
    policy.model.eval()
    stages = {i: mx.load(str(source/f"stage{i}.safetensors")) for i in (1,4)}
    out = args.root/"swaps"
    out.mkdir(exist_ok=False)
    summary = {}
    for language, merger in ((4,4), (1,1), (4,1), (1,4)):
        merged = {k: stages[language if k.startswith("language_model.") else merger][k]
                  for k in stages[1]}
        restore(policy.model, merged)
        rows = assess(policy, "dev", ["marked"])
        if language == merger:
            subset = [r for r in rows if (r["seed"]-81000)%8 in (0,6)]
            if subset != read(source/f"stage{language}.json"):
                raise ValueError("Fresh reload differs from stage check")
        key = f"language{language}_merger{merger}"
        write(out/f"{key}.json",rows)
        summary[key] = route_summary(rows, trials("dev"), "marked", "dev", args.root)
        print(key,summary[key]["correct"],summary[key]["mean_p_correct"],flush=True)
    write(out/"summary.json", summary)


if __name__ == "__main__":
    main()
