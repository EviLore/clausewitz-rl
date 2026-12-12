"""A fixed-budget local experiment with balanced sibling data, replay and merger LoRA."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from clausewitz.llm.choice_probe import MODEL, ChoiceModel
from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.grounding import ROOT, trials
from clausewitz.llm.grounding_metrics import load_values
from clausewitz.llm.policy_gradient import snapshot
from clausewitz.llm.route_learning import attach, make_batch, restore, save, update
from clausewitz.llm.routes import assess, example


@dataclass(frozen=True)
class Arm:
    placement: str = "language"
    schedule: str = "sequential"
    style: str = "marked"
    reward: str = "route"
    beta: float = 0.05


ARMS = {
    "frozen": Arm(placement="none"),
    "sequential": Arm(),
    "gray": Arm(style="gray"),
    "unpaired": Arm(schedule="unpaired"),
    "joint_data": Arm(schedule="mixed"),
    "fresh": Arm(schedule="fresh"),
    "replay": Arm(schedule="replay"),
    "strong_kl": Arm(beta=0.5),
    "merger": Arm(placement="merger"),
    "both": Arm(placement="both"),
    "terminal": Arm(reward="terminal"),
}


def schedule(arm, seed=42):
    """32 steps. The same prompts and order are used across single-factor comparisons."""
    rng = np.random.default_rng(seed)
    train, fresh = trials("train"), trials("fresh")
    indices = np.concatenate([rng.permutation(8) + i * 8 for i in range(4)])
    if arm.schedule == "mixed":
        rng.shuffle(indices)
    used = set()

    def flip(index):
        return bool((index // 2 + index // 4 + index % 2) % 2)

    for step, idx in enumerate(indices):
        stage, local = divmod(step, 8)
        bank = "train"
        if arm.schedule in ("replay", "fresh") and stage and local in (2, 6):
            # Pick two original training items from earlier stages. Positions 2 and 6
            # are never replay targets, so the exact examples were already observed.
            earlier = max(0, stage - (1 if local == 2 else 2)) * 8
            candidates = [indices[earlier+j] for j in (0,1,3,4,5,7)
                          if indices[earlier+j] not in used]
            idx = min(candidates, key=lambda k: (flip(k) != flip(idx),
                      train[k].family != train[idx].family, train[k].side != train[idx].side))
            used.add(idx)
            if arm.schedule == "fresh":
                bank = "fresh"
        trial = (train if bank == "train" else fresh)[idx]
        reverse = flip(idx)
        yield stage, bank, trial, [0, 1], reverse


def step_groups(plans, unpaired):
    """Permute sibling 1 within campaign, holding all examples and budgets fixed."""
    for i, current in enumerate(plans):
        if not unpaired:
            yield [current]
            continue
        stage, bank, trial, _, reverse = current
        _, _, other, _, other_reverse = plans[8 * stage + (i+1) % 8]
        yield [(stage, bank, trial, [0], reverse), (stage, bank, other, [1], other_reverse)]


def write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(args):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    arm = ARMS[args.arm]
    folder = args.output / args.arm
    folder.mkdir(exist_ok=False, parents=True)
    t0 = time.monotonic()
    policy = ChoiceModel(args.model)
    model = policy.model
    config = dict(model=Path(args.model).name, arm=args.arm, **asdict(arm), versions=runtime_versions(),
                  seed=args.seed, lr=args.lr, options=policy.options.tolist(),
                  training_policy="mean_signed_margin_v2")
    write(folder/"config.json", config)
    if args.arm == "frozen":
        results = []
        for t in trials("dev"):
            rows = assess(policy, "dev", ["marked", "plain", "gray", "positive", "tint"], [t])
            results.extend(rows)
            write(folder/"dev.json", results)
            print("frozen", t.seed, [r["choice"] for r in rows], flush=True)
        write(folder/"done.json", dict(seconds=time.monotonic()-t0, peak=mx.get_peak_memory()))
        return
    params = attach(model, arm.placement, args.seed)
    frozen = {k: v for k,v in tree_flatten(model.parameters()) if k not in params}
    optimizer = optim.Adam(learning_rate=args.lr)
    plans = list(schedule(arm, args.seed))
    reference = {}
    model.train()
    for _, bank, trial, members, reverse in plans:
        worlds = trial.worlds()
        for member in members:
            for flip in (reverse, not reverse):
                inputs, key = example(policy, trial, worlds[member], member, arm.style, flip)
                if key not in reference:
                    margin = policy.margin(model, inputs)
                    reference[key] = float(margin.item())
    model.eval()
    write(folder/"reference.json", reference)
    history = []
    for step, group in enumerate(step_groups(plans, arm.schedule == "unpaired")):
        batch, records = [], []
        for stage, bank, trial, members, reverse in group:
            q = load_values(trial, bank)[0] if arm.reward == "terminal" else np.eye(2)
            cases, log = make_batch(policy, trial, members, arm.style, reverse, q, reference)
            batch.extend(cases)
            records.extend(log)
        if step == 0 or arm.style == "gray":
            # Gray pairs give exactly zero gradient throughout the run.
            batch = [(inputs, None, rewards) for inputs, _, rewards in batch]
        if arm.style == "gray":
            if records[0]["key"] != records[1]["key"] or records[0]["swapped"] != records[1]["swapped"]:
                raise ValueError("Gray siblings must be identical")
            # Average opposite rewards on exactly identical observations analytically.
            # Tiny cancellation errors can be amplified by Adam near a zero gradient.
            batch = [(inputs, ref, [0.5,0.5]) for inputs, ref, _ in batch]
        stats = update(policy, optimizer, batch, arm.beta)
        history.append(dict(step=step, stage=stage, records=records, **stats))
        write(folder/"history.json", history)
        if step >= 7 and arm.style != "gray" and all(
                x["norm"] < 1e-5 and x["kl"] > 0.5 for x in history[-4:]):
            raise FloatingPointError("Collapsed two-action distribution")
        print(args.arm, step, round(stats["expected"], 3), round(stats["norm"], 3), flush=True)
        if (step + 1) % 8 == 0:
            save(model, folder / f"stage{stage+1}.safetensors")
            subset = [t for i,t in enumerate(trials("dev")) if i % 8 in (0, 6)]
            write(folder / f"stage{stage+1}.json", assess(policy, "dev", ["marked"], subset))
    last = snapshot(model)
    deltas = {k: float(mx.linalg.norm(v-params[k]).item()) for k,v in last.items()}
    if arm.style == "gray" and any(deltas.values()):
        raise ValueError("Gray control drifted despite identical inputs")
    if not any(deltas.values()) and arm.style != "gray":
        raise ValueError("No trainable parameter changed")
    for k,v in tree_flatten(model.parameters()):
        if k not in params and v is not frozen[k]:
            raise ValueError(f"Unexpected update to {k}")
    results = assess(policy, "dev", ["marked", "gray"])
    write(folder/"dev.json", results)
    restore(model, params)
    restore(model, mx.load(str(folder/"stage4.safetensors")))
    check = assess(policy, "dev", ["marked", "gray"], trials("dev")[:1])
    if check != results[:len(check)]:
        raise ValueError("Reloaded scores diverged")
    write(folder/"done.json", dict(seconds=time.monotonic()-t0, peak=mx.get_peak_memory(),
                                    deltas=deltas, frozen=len(frozen), reload=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.000004)
    parser.add_argument("--output", type=Path, default=ROOT / "study")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
