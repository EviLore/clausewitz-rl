"""Learn the payoff of reversing a frozen binary decision from recent report changes."""

import numpy as np
import torch
from torch import nn

from . import v5_adapt_fit as base
from .v5_adapt import digest

ARMS = ("ordinary", "enriched")


def changes(x):
    x = base._reports(x)
    return np.column_stack((x[:, -1] - x[:, -2], x[:, -1] - x[:, -3]))


@torch.no_grad()
def choices(policy, x):
    with base._cpu():
        values = base._predict_net("history", policy, base._reports(x))
    if not np.isfinite(values).all():
        raise ValueError("Invalid base prediction")
    return values > 0


def pair_pools(features, action, gap):
    """Only training sees paired outcomes. Index triples as sustained, 54, 55."""
    held = np.repeat(np.arange(0, len(gap), 3), 2)
    other = held + np.tile([1, 2], len(gap) // 3)
    pairs = np.column_stack((held, other))
    product = gap[held] * gap[other]
    visible = np.any(features[held] != features[other], axis=1)
    distinct = visible | (action[held] != action[other])
    return {
        "all": pairs,
        "reversal": pairs[(product < 0) & distinct],
        "hard": pairs[(product > 0) & visible],
    }


def batches(pools, seed, updates):
    rng = np.random.default_rng(seed)

    def draw(key, count):
        pairs = pools[key]
        if len(pairs) == 0:
            raise ValueError(f"Empty {key} pool")
        return pairs[rng.integers(len(pairs), size=(updates, count))]

    ordinary = draw("all", 32)
    enriched = np.concatenate(
        (ordinary[:, :16], draw("reversal", 8), draw("hard", 8)), axis=1
    )
    return {
        k: b.reshape(updates, 64)
        for k, b in zip(ARMS, (ordinary, enriched), strict=True)
    }


def _net():
    return nn.Sequential(
        nn.Linear(20, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 2)
    ).float()


def _value(net, features, action):
    return net(features).gather(1, action.long()[:, None]).squeeze(1)


def _fit(features, action, target, indices, seed):
    torch.random.default_generator.manual_seed(seed)
    net = _net()
    opt = torch.optim.Adam(net.parameters(), lr=0.003, weight_decay=0.0001)
    for idx in indices:
        prediction = _value(net, features[idx], action[idx])
        loss = nn.functional.mse_loss(prediction, target[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1, error_if_nonfinite=True)
        opt.step()
    return {
        "batches_sha256": digest(indices.tolist()),
        "weights": {k: v.tolist() for k, v in net.state_dict().items()},
    }


def fit(policy, x, gap, seed, *, updates=240):
    delta = changes(x)
    gap = np.asarray(gap, dtype=np.float32)
    if len(delta) % 3 or gap.shape != (len(delta),) or not np.isfinite(gap).all():
        raise ValueError("Expected ordered triples with one finite gap per game")
    if type(updates) is not int or updates < 1:
        raise ValueError("Expected positive update count")
    action = choices(policy, x)
    stats = base._normalizer(delta)
    features = base._input(delta, stats)
    pools = pair_pools(features.numpy(), action, gap)
    targets = torch.from_numpy(np.where(action, -gap, gap))
    models = {
        "metadata": {
            "seed": seed,
            "updates": updates,
            "pool_sizes": {k: len(v) for k, v in pools.items()},
            "base_sha256": digest(policy),
        },
        "stats": stats,
    }
    with base._cpu():
        for arm, idx in batches(pools, seed, updates).items():
            models[arm] = _fit(features, torch.from_numpy(action), targets, idx, seed)
    return models


@torch.no_grad()
def predict(policy, models, x):
    """Every game is evaluated independently, without pair membership or outcomes."""
    if models["metadata"]["base_sha256"] != digest(policy):
        raise ValueError("Wrong base for this correction")
    action = choices(policy, x)
    features = base._input(changes(x), models["stats"])
    result = {"base": action}
    with base._cpu():
        for arm in ARMS:
            net = _net().eval()
            net.load_state_dict(
                {
                    k: torch.tensor(v, dtype=torch.float32)
                    for k, v in models[arm]["weights"].items()
                }
            )
            gain = _value(net, features, torch.from_numpy(action)).numpy()
            if not np.isfinite(gain).all():
                raise ValueError("Invalid switch prediction")
            result[arm] = action ^ (gain > 0)
    return result
