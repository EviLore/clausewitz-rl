"""Continual exact policy gradients through Qwen's projector and language adapters."""

import argparse
import time
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.policy_gradient import snapshot
from clausewitz.llm.route_learning import objective, restore, save, update
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import PROJECTOR, VLM, digest, inputs, signature
from research.midgame.games import cases
from research.priority.learn import Admission
from research.qwenrl.board import OUT, PREVIOUS, margins, opening, training
from research.selective.learn import LORA_SEED, model

SEED = 20261213
STEPS = 16
TEMP = 3.
LR = 3e-6
BETA = .08


def curriculum(q, samples, seed=SEED):
    """Only trained positions can be rehearsed. Pick whole maps using prior draws."""
    chooser = Admission("agreement")
    memory = np.empty(0, dtype=int)
    seen = set()
    plan = []
    for stage, campaign in enumerate(THEATER_ORDER):
        rng = np.random.default_rng([seed, stage])
        pool = [i for i in sorted(q) if i//200 == stage and q[i][0] != q[i][1]]
        replay = [i for i in sorted(seen) if i//2 in memory]
        n_old = STEPS//2 if stage else 0
        current = rng.choice(pool, 2*STEPS-n_old, replace=False).tolist()
        past = rng.choice(replay, n_old, replace=False).tolist() if stage else []
        pairs = []
        for j in range(STEPS):
            other = past.pop() if stage and j%2 else current.pop()
            pairs.append([current.pop(), other])
        fresh = {i for p in pairs for i in p if i//200 == stage}
        maps = np.array(sorted({i//2 for i in fresh}))
        draws = np.array([samples[i] if i in fresh else np.zeros((4, 2))
                          for k in maps for i in (2*k, 2*k+1)])
        memory = chooser.update(memory, maps, rng.random(len(maps)), draws)
        seen.update(fresh)
        plan.append(dict(campaign=campaign, pairs=pairs, memory=memory.tolist()))
    return plan


def schedule(previous):
    q = training(previous)
    samples = {}
    for i, t in enumerate(cases("train")):
        for side, row in enumerate(read(previous / "train" / f"{t['seed']}.json")["rows"]):
            if "pairs" in row:
                samples[2*i+side] = [[r["score"] for r in pair] for pair in row["pairs"]]
    return curriculum(q, samples)


def tempered(margin, ref, rewards, beta):
    return objective(margin/TEMP, ref/TEMP, rewards, beta)


def distance(initial, current):
    import mlx.core as mx

    result = {}
    for part in ("vision_tower", "language_model"):
        squares = [mx.sum((v.astype(mx.float32)-initial[k].astype(mx.float32))**2)
                   for k, v in current.items() if k.startswith(part)]
        result[part] = float(mx.sqrt(sum(squares)).item())
        if not 0 < result[part] < np.inf:
            raise ValueError("Expected both groups to change")
    return result


def metadata(previous):
    return dict(plan=schedule(previous), model=VLM.name, projector=PROJECTOR, seed=SEED,
                lora_seed=LORA_SEED, rate=LR, temperature=TEMP, beta=BETA,
                versions=runtime_versions())


def train(root, previous):
    import mlx.core as mx
    import mlx.optimizers as optim

    root.mkdir(exist_ok=True, parents=True)
    config = metadata(previous)
    config_file = root / "config.json"
    policy, initial = model("joint")
    net = policy.model
    groups = {g: sum(v.size for k,v in initial.items() if k.startswith(g))
              for g in ("vision_tower", "language_model")}
    config["parameters"] = groups
    print("parameters", groups, flush=True)
    if config_file.exists() and config != read(config_file):
        raise ValueError("Run configuration changed")
    write(config_file, config)
    if (root / "lock.json").exists():
        verify(root, previous)
        return
    batches = {}
    refs = {}
    start = time.monotonic()
    items = cases("train")
    for stage in config["plan"]:
        for pair in stage["pairs"]:
            for i in pair:
                if i in refs:
                    continue
                board, returns = opening(previous, items[i//2], i%2)
                b = inputs(policy, board)
                a, z = margins(policy, b)
                refs[i] = dict(margins=[a,z], inputs=signature(board), returns=returns)
                batches[i] = (b, (a-z)/2, returns)
                if len(refs)%8 == 0:
                    print("reference", len(refs), flush=True)
    write(root / "reference.json", {str(k):v for k,v in refs.items()})
    print("references in", time.monotonic()-start, flush=True)
    optimizer = optim.Adam(learning_rate=LR)
    history, stages = [], []
    for n, stage in enumerate(config["plan"], 1):
        for pair in stage["pairs"]:
            stats = update(policy, optimizer, [batches[k] for k in pair], BETA, loss_fn=tempered)
            history.append(dict(stage=n, pair=pair, **stats))
            write(root / "steps.json", history)
            print("update", len(history), n, pair, "return", round(stats["expected"], 4),
                  "KL", round(stats["kl"], 4), "gradients", round(stats["vision_tower"], 4),
                  round(stats["language_model"], 4), flush=True)
        path = root / f"stage{n}.safetensors"
        delta = distance(initial, snapshot(net))
        save(net, path)
        stages.append(dict(hash=digest(path), delta=delta))
        print(n, delta, "seconds", time.monotonic()-start, flush=True)
    write(root / "lock.json", dict(stages=stages, elapsed=time.monotonic()-start,
                                  peak_bytes=mx.get_peak_memory(), config=digest(config_file),
                                  reference=digest(root / "reference.json"),
                                  steps=digest(root / "steps.json")))
    verify(root, previous)


def verify(root, previous, weights=True):
    lock = read(root / "lock.json")
    config = read(root / "config.json")
    settings = dict(plan=schedule(previous), model=VLM.name, projector=PROJECTOR, seed=SEED,
                    lora_seed=LORA_SEED, rate=LR, temperature=TEMP, beta=BETA,
                    parameters=dict(vision_tower=27271680, language_model=497920))
    if {k:v for k,v in config.items() if k != "versions"} != settings:
        raise ValueError("Unexpected curriculum or starting model")
    for k in ("config", "reference", "steps"):
        if lock[k] != digest(root / f"{k}.json"):
            raise ValueError("Training inputs or steps changed")
    refs = read(root / "reference.json")
    steps = read(root / "steps.json")
    plan = [(n,p) for n,c in enumerate(config["plan"],1) for p in c["pairs"]]
    if ([(r["stage"], r["pair"]) for r in steps] != plan or len(lock["stages"]) != 4
            or set(refs) != {str(i) for _,pair in plan for i in pair}):
        raise ValueError("Incomplete training")
    for r in steps:
        if not all(np.isfinite(r[k]) for k in ("expected","kl","norm","loss","vision_tower","language_model")):
            raise ValueError("Nonfinite training measurement")
        np.testing.assert_allclose(r["loss"], BETA*r["kl"]-r["expected"], atol=1e-6)
        norm = np.hypot(r["vision_tower"], r["language_model"])
        np.testing.assert_allclose(r["norm"], norm, rtol=.02, atol=1e-6)
    items = cases("train")
    for i in {j for _,pair in plan for j in pair}:
        board, returns = opening(previous, items[i//2], i%2)
        r = refs[str(i)]
        if (r["inputs"] != signature(board) or r["returns"] != returns
                or len(r["margins"]) != 2 or not np.isfinite(r["margins"]).all()):
            raise ValueError("Training example changed")
    for j, entry in enumerate(lock["stages"], 1):
        if weights and entry["hash"] != digest(root / f"stage{j}.safetensors"):
            raise ValueError("Stage changed")
        if not all(0 < entry["delta"][k] < np.inf for k in ("vision_tower","language_model")):
            raise ValueError("Both parameter groups must learn")
    return lock


def load_stage(policy, root, stage):
    import mlx.core as mx

    path = root / f"stage{stage}.safetensors"
    if read(root / "lock.json")["stages"][stage-1]["hash"] != digest(path):
        raise ValueError("Wrong joint checkpoint")
    restore(policy.model, mx.load(str(path)))
    policy.model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    args = parser.parse_args()
    train(args.root, args.previous)
