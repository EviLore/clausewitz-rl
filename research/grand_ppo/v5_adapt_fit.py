"""Fit matched estimators of the turn-56 payoff difference from public reports."""

from contextlib import contextmanager
from numbers import Integral

import numpy as np
import torch
from torch import nn

NETS = ("history", "current", "two", "repeat")
PENALTIES = (10.0, 1.0, 0.1, 0.01, 0.001, 0.0001)
FOLDS = 5
REPORT_SHAPE = (56, 10)
BATCH_SIZE = 64
SCHEMA = "v5_adapt_fit_v1"


def _reports(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != REPORT_SHAPE or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty batch of 56 finite ten-field reports")
    return x


def _normalizer(x):
    flat = x.reshape(-1, x.shape[-1])
    std = flat.std(axis=0)
    # Suppress near-constant training columns even if they vary in the test panel.
    tolerance = 1e-12 * np.maximum(1, np.abs(flat).max(axis=0))
    return {"center": flat.mean(axis=0).tolist(), "scale": np.where(std > tolerance, std, 0).tolist()}


def _normalize(x, stats):
    scale = np.asarray(stats["scale"])
    return np.divide(x - stats["center"], scale, out=np.zeros_like(x), where=scale > 0)


def _quadratic(x):
    current = x[:, -1]
    i, j = np.triu_indices(current.shape[1])
    return np.column_stack((current, current[:, i] * current[:, j]))


def _ridge(x, y, penalties):
    stats = _normalizer(x)
    z = _normalize(x, stats)
    center = float(y.mean())
    gram = z.T @ z / len(y)
    rhs = z.T @ (y - center) / len(y)
    eye = np.eye(z.shape[1])
    slopes = np.stack([np.linalg.solve(gram + p * eye, rhs) for p in penalties])
    return stats, center, slopes


def _folds(groups, rng):
    ids = np.unique(groups)
    if len(ids) < FOLDS:
        raise ValueError("Need at least five distinct openings for grouped validation")
    return np.array_split(rng.permutation(ids), FOLDS)


def _fit_quadratic(x, y, groups, rng):
    terms = _quadratic(x)
    folds = _folds(groups, rng)
    errors = np.zeros(len(PENALTIES))
    for ids in folds:
        test = np.isin(groups, ids)
        stats, center, slopes = _ridge(terms[~test], y[~test], PENALTIES)
        estimates = _normalize(terms[test], stats) @ slopes.T + center
        errors += np.square(estimates - y[test, None]).sum(axis=0)
    # First minimum wins in descending penalty order. Each held-out example counts once.
    best = PENALTIES[int(errors.argmin())]
    stats, center, slopes = _ridge(terms, y, [best])
    return {
        **stats,
        "intercept": center,
        "weights": slopes[0].tolist(),
        "penalty": best,
        "penalties": list(PENALTIES),
        "cv_mse": (errors / len(y)).tolist(),
        "validation_groups": [ids.tolist() for ids in folds],
    }


def _accessible(x, kind):
    if kind == "history":
        return x
    if kind == "two":
        return x[:, [46, 55]]
    return x[:, -1:]


class _Net(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "current":
            self.mlp = nn.Sequential(
                nn.Linear(10, 60), nn.Tanh(), nn.Linear(60, 58), nn.Tanh(), nn.Linear(58, 1)
            )
        else:
            self.gru = nn.GRU(10, 32, batch_first=True)
            self.head = nn.Linear(32, 1)

    def forward(self, x):
        if self.kind == "current":
            return self.mlp(x[:, -1]).squeeze(-1)
        if self.kind == "repeat":
            x = x.expand(-1, REPORT_SHAPE[0], -1)
        _, state = self.gru(x)
        return self.head(state[0]).squeeze(-1)


@contextmanager
def _cpu():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            yield
    finally:
        torch.set_num_threads(threads)


def _input(x, stats):
    return torch.from_numpy(_normalize(x, stats).astype(np.float32))


def _fit_net(x, targets, kind, seed, batches):
    accessible = _accessible(x, kind)
    stats = _normalizer(accessible)
    features = _input(accessible, stats)
    torch.random.default_generator.manual_seed(seed)
    net = _Net(kind).float()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003, weight_decay=0.0001)
    for idx in batches:
        loss = nn.functional.mse_loss(net(features[idx]), targets[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
    return {
        **stats,
        "parameters": sum(p.numel() for p in net.parameters()),
        "weights": {k: v.tolist() for k, v in net.state_dict().items()},
    }


def _batches(draws, count, updates):
    return np.random.default_rng(draws).integers(count, size=(updates, BATCH_SIZE), dtype=np.int64)


def fit_cutoff(x, y, seed):
    """Refit the same recurrent estimator with only the first 47 frames visible."""
    early = _reports(x)[:, :47]
    labels = np.asarray(y, dtype=np.float32)
    if labels.shape != (len(early),) or not np.isfinite(labels).all():
        raise ValueError("Expected one finite payoff difference per example")
    _, draws = np.random.SeedSequence(seed).spawn(2)
    with _cpu():
        return _fit_net(
            early, torch.from_numpy(labels), "history", seed, _batches(draws, len(early), 240)
        )


def fit_models(x, y, groups, seed, *, updates=240):
    """Train all estimators on the same examples with shared neural minibatches."""
    x = _reports(x)
    y = np.asarray(y, dtype=np.float64)
    groups = np.asarray(groups)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Expected one finite payoff difference per example")
    if groups.shape != y.shape or not np.issubdtype(groups.dtype, np.integer):
        raise ValueError("Expected one integer opening group per example")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or not 0 <= seed < 2**63:
        raise ValueError("Expected a nonnegative integer seed below 2**63")
    if not isinstance(updates, Integral) or isinstance(updates, bool) or updates < 1:
        raise ValueError("Expected a positive update count")
    seed, updates = int(seed), int(updates)
    folds, draws = np.random.SeedSequence(seed).spawn(2)
    models = {
        "metadata": {
            "schema": SCHEMA,
            "seed": seed,
            "examples": len(y),
            "updates": updates,
            "batch_size": BATCH_SIZE,
            "optimizer": "Adam",
            "lr": 0.003,
            "weight_decay": 0.0001,
            "clip_norm": 1.0,
        },
        "quadratic": _fit_quadratic(x, y, groups, np.random.default_rng(folds)),
    }
    batches = _batches(draws, len(y), updates)
    with _cpu():
        targets = torch.from_numpy(y.astype(np.float32))
        indices = torch.from_numpy(batches)
        for kind in NETS:
            models[kind] = _fit_net(x, targets, kind, seed, indices)
    return models


def _predict_net(kind, data, x):
    net = _Net(kind).float().eval()
    net.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in data["weights"].items()})
    return net(_input(_accessible(x, kind), data)).numpy().astype(np.float64)


@torch.no_grad()
def predict_cutoff(model, x):
    with _cpu():
        result = _predict_net("history", model, _reports(x)[:, :47])
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite cutoff prediction")
    return result


@torch.no_grad()
def predict(models, x):
    """Estimate farm minus ridge points using only the stored training normalizers."""
    x = _reports(x)
    if models["metadata"]["schema"] != SCHEMA:
        raise ValueError("Unexpected adaptive model format")
    result = {}
    with _cpu():
        for kind in NETS:
            result[kind] = _predict_net(kind, models[kind], x)
    q = models["quadratic"]
    result["quadratic"] = _normalize(_quadratic(x), q) @ q["weights"] + q["intercept"]
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite adaptive prediction")
    return result
