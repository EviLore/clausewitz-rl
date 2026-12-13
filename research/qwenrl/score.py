"""Run Qwen from pixels, sharing only the paired prompts' identical vision embedding."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from clausewitz.llm.choice_probe import decision
from clausewitz.llm.route_learning import restore as restore_weights
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import digest, inputs, signature
from research.midgame.games import file, restore, validate
from research.midgame.learn import THRESHOLD, context, key, predict, visual
from research.priority.games import OUT as SMALL
from research.priority.learn import checkpoint
from research.qwenrl.board import OUT, PREVIOUS, item, margins, rewards
from research.qwenrl.games import PER, panel
from research.qwenrl.learn import load_stage, verify
from research.relearn.readout import normalize_tokens
from research.selective.learn import model
from research.selector.features import HEAD, PREVIOUS as DETECTOR, compress


def control(small):
    path = checkpoint(small, 0)
    sha = digest(path)
    if sha != read(small / "lock.json")["checkpoints"][0]:
        raise ValueError("Unknown frozen-feature policy")
    detector = DETECTOR / "readout.npz"
    if digest(detector) != HEAD:
        raise ValueError("Detector changed")
    with np.load(detector, allow_pickle=False) as src:
        head = (src["coef"], src["intercept"])
    name = key("run", "agreement", 41, 3)
    with np.load(path, allow_pickle=False) as src:
        weights = {k: src[k] for k in src if k.startswith(name+"/")}

    def score(env, tokens):
        vec = compress(normalize_tokens(tokens), head)
        x = np.r_[context(env.doctrine.key, env.current_player), visual(vec.astype(float))]
        val = predict(weights, name, x.astype(np.float32))
        return float(val)

    return score, sha


def infer(policy, env, small=None, check=False):
    import mlx.core as mx

    board = item(env)
    pair = inputs(policy, board)
    first, second = pair
    for k in ("pixel_values", "image_grid_thw"):
        if not mx.array_equal(first[k], second[k]).item():
            raise ValueError("Different images in counterbalanced pair")
    net = policy.model
    tower = net.vision_tower
    pixels = first["pixel_values"].astype(tower.patch_embed.proj.weight.dtype)
    tokens, _ = tower(pixels, first["image_grid_thw"])
    values = [float(policy.margin(net, batch, image_features=tokens).item()) for batch in pair]
    if not np.isfinite(values).all():
        raise FloatingPointError(values)
    if check:
        np.testing.assert_array_equal(values, margins(policy, pair))
    record = dict(inputs=signature(board), margins=values, choice=decision(values))
    if small is not None:
        record["head"] = small(env, tokens)
        record["head_choice"] = int(record["head"] > THRESHOLD)
    return record


def required(stage, campaign, row):
    if "early" in row:
        return False
    if stage == 4:
        return True
    a, b = rewards(row)
    return (stage == 0 or stage == campaign+1) and a != b


def filename(root, stage, index):
    return root / "predictions" / f"stage{stage}-{index:02d}.json"


def expected(lock, stage, i):
    return dict(stage=stage, cell=i, weights=lock["stages"][stage-1]["hash"] if stage else "initial",
                training=lock["config"])


def score(root, previous, small):
    lock = verify(root, previous)
    folder = root / "predictions"
    folder.mkdir(exist_ok=True)
    policy, initial = model("joint")
    policy.model.eval()
    head, sha = control(small)
    tasks = panel()
    start = monotonic()
    for stage in (4, 0, 1, 2, 3):
        if stage:
            load_stage(policy, root, stage)
        else:
            restore_weights(policy.model, initial)
        n = 0
        for idx in range(len(tasks)//PER):
            if stage not in (0, 4, idx//10+1):
                continue
            path = filename(root, stage, idx)
            cfg = expected(lock, stage, idx)
            if not stage:
                cfg.update(head=sha, detector=HEAD)
            if path.exists():
                old = read(path)
                if old["config"] != cfg:
                    raise ValueError("Stale inference cache")
                n += len(old["records"])
                continue
            rows = []
            for i in range(idx*PER, (idx+1)*PER):
                t = tasks[i]
                data = read(file(root, t))
                validate(t, data)
                for s, row in enumerate(data["rows"]):
                    if not required(stage, idx//10, row):
                        continue
                    env = restore(t, row)
                    result = infer(policy, env, head if stage == 0 else None, check=n == 0)
                    rows.append(dict(index=2*i+s, **result))
                    n += 1
            write(path, dict(config=cfg, records=rows))
            print("stage", stage, "cell", idx, "boards", n,
                  "elapsed", round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PREVIOUS)
    cli.add_argument("--small", type=Path, default=SMALL)
    args = cli.parse_args()
    score(args.root, args.previous, args.small)
