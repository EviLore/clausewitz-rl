"""Shared on-policy token sampling and one-step MLX group updates."""

from __future__ import annotations

import math

import numpy as np


def validate_training(temperature, group_size, eval_games, layers, max_tokens, rollouts):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Training requires a positive finite sampling temperature")
    if group_size < 2 or min(layers, max_tokens, rollouts) < 1:
        raise ValueError("Require at least two candidates and positive layers, token and rollout budgets")
    if eval_games < 0 or eval_games % 2:
        raise ValueError("eval_games must be zero or a positive even count")


def sample_reply(tokenizer, stream, temperature):
    """Keep sampled tokens including EOS, plus the behavior log probability of each."""
    import mlx.core as mx

    stops = getattr(tokenizer, "eos_token_ids", None) or tokenizer.eos_token_id
    stops = {stops} if isinstance(stops, int) else set(stops or ())
    tokens, logps = [], []
    try:
        for token, lp in stream:
            tokens.append(int(token))
            # Both MLX generators yield normalized log probabilities before temperature.
            scaled = lp.reshape(-1).astype(mx.float32) / temperature
            logps.append(float((scaled[token] - mx.logsumexp(scaled)).item()))
            if token in stops:
                break
    finally:
        stream.close()
    if not tokens:
        raise ValueError("Sampler produced no tokens")
    eos = tokens[-1] in stops
    return tokenizer.decode(tokens[:-1] if eos else tokens), {
        "token_ids": tokens, "logps": logps, "stop": "eos" if eos else "length",
    }


def snapshot(model):
    from mlx.utils import tree_flatten

    # MLX optimizer updates replace arrays. Keep the old immutable leaves, not the module.
    return dict(tree_flatten(model.trainable_parameters()))


def reference_logps(model, weights, score, size):
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    saved = snapshot(model)
    try:
        model.update(tree_unflatten(list(weights.items())))
        values = [mx.stop_gradient(score(model, i)) for i in range(size)]
        mx.eval(*values)
        return values
    finally:
        model.update(tree_unflatten(list(saved.items())))


def update_group(model, optimizer, score, samples, cfg, base, prior, max_tokens,
                 min_span=0.0, min_reward=-math.inf):
    """Dr. GRPO normalization, one optimizer step and bounded per-reply gradient memory."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    rewards = np.array([s["reward"] for s in samples], dtype=np.float32)
    if not np.isfinite(rewards).all():
        raise ValueError("Non-finite reward")
    if np.ptp(rewards) <= 1e-6 or np.ptp(rewards) < min_span:
        return {"skip": "no_reward_contrast", "grad_norm": 0.0}
    if rewards.max() < min_reward:
        return {"skip": "reward_gate", "grad_norm": 0.0}

    size = len(samples)
    advantages = rewards - rewards.mean()
    refs = {}
    current = snapshot(model)
    for name, coef, weights in (("base", cfg.base_kl_coef, base), ("prior", cfg.kl_anchor_coef, prior)):
        if coef and weights is not None:
            if weights.keys() != current.keys():
                raise ValueError("Reference and student parameter sets differ")
            # At a stage boundary these are literally the same immutable arrays.
            # An extra low-precision forward can introduce a spurious nonzero KL.
            unchanged = all(weights[k] is v for k, v in current.items())
            refs[name] = (coef, None if unchanged else reference_logps(model, weights, score, size))

    def loss_fn(m, i):
        cur = score(m, i)
        old = mx.array(samples[i]["logps"], dtype=mx.float32)
        if cur.shape != old.shape:
            raise ValueError(f"Token alignment error: scored {cur.shape}, sampled {old.shape}")
        delta = cur - old
        ratio = mx.exp(mx.clip(delta, -20, 20))
        advantage = float(advantages[i])
        token_loss = -mx.minimum(ratio * advantage, mx.clip(ratio, 0.8, 1.2) * advantage)
        stats = {"clip_fraction": mx.mean(mx.abs(ratio - 1) > 0.2),
                 "mean_abs_logp_delta": mx.mean(mx.abs(delta))}
        for name, (coef, values) in refs.items():
            if values is None:
                stats[name + "_kl"] = mx.array(0.0)
                continue
            diff = values[i] - cur
            kl = mx.exp(diff) - diff - 1
            stats[name + "_kl"] = mx.mean(kl)
            token_loss = token_loss + coef * kl
        loss = mx.sum(token_loss) / max_tokens
        if prior is not None and cfg.lora_anchor_l2:
            terms = [mx.mean((v - prior[k]) ** 2) for k, v in snapshot(m).items()]
            loss = loss + cfg.lora_anchor_l2 * mx.mean(mx.stack(terms))
        return loss, stats

    # Dropout remains disabled so the scoring model matches the sampling model.
    value_grad = nn.value_and_grad(model, loss_fn)
    acc = None
    metrics = {}
    for i in range(size):
        (loss, stats), grad = value_grad(model, i)
        mx.eval(loss, stats, grad)
        for name, val in {"loss": loss, **stats}.items():
            metrics[name] = metrics.get(name, 0.0) + float(val.item()) / size
        if acc is None:
            acc = tree_map(lambda x: x / size, grad)
        else:
            acc = tree_map(lambda a, b: a + b / size, acc, grad)
        mx.eval(acc)
    grads, norm = optim.clip_grad_norm(acc, max_norm=1.0)
    metrics["grad_norm"] = float(norm.item())
    if not all(math.isfinite(x) for x in metrics.values()):
        raise FloatingPointError("Non-finite group statistics, aborted before applying gradients")
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)
    return {"skip": None, **metrics}
