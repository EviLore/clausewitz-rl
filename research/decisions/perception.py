"""Collect decisions on the same prompt and pixel inputs before and after projector training."""

import argparse
from pathlib import Path

from clausewitz.llm.choice_probe import ChoiceModel
from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.route_learning import restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import assess
from research.decisions.games import OUT, SPLITS, cases
from research.roadmap.learn import attach_merger
from research.roadmap.matches import VLM, digest

WEIGHTS = Path("results/roadmap/arms/merger/stage4.safetensors")
PROJECTOR = "e0c4f9e137a4c59cb3aaa95f6dbbe36e692f864b783652ba9ce5bc16b501deb5"


def main():
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    args = parser.parse_args()
    if digest(WEIGHTS) != PROJECTOR:
        raise ValueError("Expected the original seed-42 projector")
    folder = args.root / "perception"
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(model=VLM.name, projector=PROJECTOR, versions=runtime_versions())
    meta = folder / "config.json"
    if meta.exists() and read(meta) != config:
        raise ValueError("Changed inference configuration")
    write(meta, config)
    policy = ChoiceModel(str(VLM))
    for model in ("base", "projector"):
        if model == "projector":
            attach_merger(policy.model)
            restore(policy.model, mx.load(str(WEIGHTS)))
        policy.model.eval()
        for split in SPLITS:
            path = folder / f"{model}_{split}.json"
            if not path.exists():
                rows = assess(policy, "dev", ["marked"], cases(split))
                write(path, rows)
            print(model, split, flush=True)


if __name__ == "__main__":
    main()
