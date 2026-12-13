"""MLX adapters and exact two-action policy gradient for the route-choice experiment."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from clausewitz.llm.policy_gradient import snapshot
from clausewitz.llm.routes import example


def attach(model, placement, seed):
    """Train only rank-4 adapters. Merger-only never enters language layer selection."""
    import mlx.core as mx
    from mlx_vlm.trainer.peft.adapter_utils import linear_to_lora_layers
    from mlx_vlm.trainer.peft.lora_layers import LoRALinear

    model.freeze()
    if placement in ("language", "both"):
        mx.random.seed(seed)
        linear_to_lora_layers(model.language_model, 2, {"rank": 4, "scale": 8., "dropout": 0.})
    if placement in ("merger", "both"):
        mx.random.seed(seed + 1)
        merger = model.vision_tower.merger
        for key in ("linear_fc1", "linear_fc2"):
            setattr(merger, key, LoRALinear.from_base(getattr(merger, key), r=4, scale=8.))
    params = snapshot(model)
    if not params or any("lora_" not in name for name in params):
        raise ValueError(f"Unexpected trainable parameters {list(params)}")
    components = {k.split(".")[0] for k in params}
    expected = {"language": {"language_model"}, "merger": {"vision_tower"},
                "both": {"language_model", "vision_tower"}}
    if components != expected[placement]:
        raise ValueError(f"Unexpected adapter locations {components}")
    mx.eval(params)
    return params


def restore(model, weights):
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    params = snapshot(model)
    if params.keys() != weights.keys() or any(params[k].shape != w.shape for k, w in weights.items()):
        raise ValueError("Adapter names or shapes differ")
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.trainable_parameters())


def save(model, path: Path):
    import mlx.core as mx
    params = snapshot(model)
    mx.save_safetensors(str(path), params)
    values = mx.load(str(path))
    if values.keys() != params.keys() or not all(mx.array_equal(v, params[k]).item() for k, v in values.items()):
        raise ValueError("Saved adapter did not round-trip")


def objective(margin, base_margin, rewards, beta):
    """Expected score and exact KL over the two allowed actions in prompt order."""
    import mlx.core as mx
    import mlx.nn as nn

    def log_probs(d):
        return nn.log_softmax(mx.stack([d, mx.zeros_like(d)]))

    if base_margin is None and rewards[0] == rewards[1]:
        score = 0. * margin + rewards[0]
        return -score, (score, mx.array(0.))
    logp = log_probs(margin)
    probs = mx.exp(logp)
    kl = (mx.array(0.0) if base_margin is None else
          mx.sum(probs * (logp - log_probs(mx.array(base_margin, dtype=mx.float32)))))
    score = mx.sum(probs * mx.array(rewards, dtype=mx.float32))
    return beta * kl - score, (score, kl)


def update(policy, optimizer, batch, beta, *, loss_fn=objective):
    """One step on a pair, scoring each query separately to bound peak activation memory."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map

    def loss(model, i):
        inputs, reference, rewards = batch[i]
        primary, swapped = inputs
        margin = (policy.margin(model, primary) - policy.margin(model, swapped)) * 0.5
        return loss_fn(margin, reference, rewards, beta)

    student = policy.model
    student.train()
    try:
        grad_fn = nn.value_and_grad(student, loss)
        acc = None
        metrics = []
        for i in range(len(batch)):
            (value, (score, kl)), grad = grad_fn(student, i)
            mx.eval(value, score, kl, grad)
            metrics.append([float(x.item()) for x in (value, score, kl)])
            if acc is None:
                acc = tree_map(lambda g: g / len(batch), grad)
            else:
                acc = tree_map(lambda s, g: s + g / len(batch), acc, grad)
            mx.eval(acc)
        stats = dict(zip(("loss", "expected", "kl"), np.mean(metrics, axis=0).tolist()))
        for name in ("vision_tower", "language_model"):
            leaves = [v for k, v in tree_flatten(acc) if k.startswith(name)]
            if leaves:
                stats[name] = float(mx.sqrt(sum(mx.sum(v.astype(mx.float32)**2) for v in leaves)).item())
        clipped, norm = optim.clip_grad_norm(acc, max_norm=1.)
        stats["norm"] = float(norm.item())
        if not all(math.isfinite(x) for x in stats.values()):
            raise FloatingPointError(stats)
        optimizer.update(student, clipped)
        mx.eval(student.trainable_parameters(), optimizer.state)
        return stats
    finally:
        student.eval()


def make_batch(policy, trial, members, style, reverse, values, reference):
    worlds = trial.worlds()
    records, batch = [], []
    for member in members:
        inputs, key = example(policy, trial, worlds[member], member, style, reverse)
        swapped, other = example(policy, trial, worlds[member], member, style, not reverse)
        rewards = list(map(float, values[member]))
        if reverse:
            rewards.reverse()
        ref = 0.5 * (reference[key] - reference[other])
        batch.append(((inputs, swapped), ref, rewards))
        records.append(dict(key=key, swapped=other, seed=trial.seed, member=member, reverse=reverse,
                            rewards=rewards, tokens=inputs["input_ids"].shape[-1] +
                            swapped["input_ids"].shape[-1]))
    return batch, records
