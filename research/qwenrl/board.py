"""Qwen sees the public image, campaign, seat and two counterbalanced options."""

from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from research.intervention.skills import inputs, signature
from research.intervention.vision import render
from research.midgame.games import OUT as PREVIOUS
from research.midgame.games import cases, file, restore, validate

OUT = Path("results/qwenrl")
LABELS = ("keep sampling with center guidance", "switch to greedy play without guidance")


def question(campaign, side, reverse):
    a, b = LABELS[::-1] if reverse else LABELS
    return (f"Campaign {campaign}. Turn 3. You are blue, playing {('first', 'second')[side]}. "
            "Red pieces are visible rivals. Yellow marks the active piece. "
            "Which policy for the rest of the game maximizes the chance of winning?\n"
            f"A. {a}\nB. {b}\nReply A or B.")


def item(env):
    return render(env), [question(env.doctrine.key, env.current_player, rev) for rev in (False, True)]


def rewards(row):
    return np.array([[trial["score"] for trial in pair] for pair in row["pairs"]]).mean(axis=0)


def opening(root, t, side):
    record = read(file(root, t))
    validate(t, record)
    row = record["rows"][side]
    env = restore(t, row)
    if env.done:
        return None, [row["early"]["score"]]*2
    return item(env), rewards(row).tolist()


def training(previous=PREVIOUS):
    data = {}
    for i, t in enumerate(cases("train")):
        record = read(file(previous, t))
        validate(t, record)
        for s, row in enumerate(record["rows"]):
            if "early" not in row:
                data[2*i+s] = rewards(row).tolist()
    return data


def margins(policy, pair):
    return [float(policy.margin(policy.model, b).item()) for b in pair]


def smoke():
    import time
    import mlx.core as mx
    import mlx.optimizers as optim
    from clausewitz.llm.policy_gradient import snapshot
    from clausewitz.llm.route_learning import update
    from research.selective.learn import model

    policy, initial = model("joint")
    for group in ("vision_tower", "language_model"):
        ps = [v for k, v in initial.items() if k.startswith(group)]
        print(group, len(ps), sum(v.size for v in ps), set(str(v.dtype) for v in ps))
    print(list(initial)[:12])
    i = next(i for i, (a,b) in training().items() if a != b)
    image, q = opening(PREVIOUS, cases("train")[i//2], i%2)
    batch = inputs(policy, image)
    print(i, q, batch[0]["input_ids"].shape, signature(image))
    for _ in range(3):
        t = time.perf_counter()
        a, b = margins(policy, batch)
        print("forward", a, b, time.perf_counter()-t)
    opt = optim.Adam(learning_rate=1e-5)
    t = time.perf_counter()
    stats = update(policy, opt, [(batch, (a-b)/2, q)], .10)
    print("update", stats, time.perf_counter()-t)
    final = snapshot(policy.model)
    for group in ("vision_tower", "language_model"):
        delta = sum(mx.sum((v.astype(mx.float32)-initial[k].astype(mx.float32))**2)
                    for k,v in final.items() if k.startswith(group))
        print(group, "L2 change", mx.sqrt(delta).item())
        assert delta.item() > 0 and stats[group] > 0
    print("post", margins(policy, batch), mx.get_peak_memory())


if __name__ == "__main__":
    smoke()
