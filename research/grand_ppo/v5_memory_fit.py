"""Select a recent report window on training openings and fit a Deep Sets control."""

import numpy as np
import torch
from torch import nn

from . import v5_adapt_fit as base

LENGTHS = (4, 8, 16)
FOLDS = 3


def _fit_window(x, y, groups, seed, updates, batches, split, fold_draws):
    folds = np.array_split(np.random.default_rng(split).permutation(np.unique(groups)), FOLDS)
    gains = np.zeros((FOLDS, len(LENGTHS)))
    for i, ids in enumerate(folds):
        valid = np.isin(groups, ids)
        targets = torch.tensor(y[~valid], dtype=torch.float32)
        indices = torch.from_numpy(base._batches(fold_draws[i], len(targets), updates))
        for j, length in enumerate(LENGTHS):
            recent = x[:, -length:]
            model = base._fit_net(recent[~valid], targets, "history", seed, indices)
            with torch.no_grad():
                pred = base._predict_net("history", model, recent[valid])
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite window validation prediction")
            # Each farm choice adds that game's farm-minus-ridge score to always-ridge.
            gains[i, j] = y[valid][pred > 0].sum()

    total = gains.sum(axis=0)
    length = LENGTHS[total.argmax()]  # First maximum selects the shortest tied window.
    net = base._fit_net(x[:, -length:], torch.tensor(y, dtype=torch.float32), "history", seed, batches)
    return {
        **net,
        "length": length,
        "lengths": list(LENGTHS),
        "validation_groups": [ids.tolist() for ids in folds],
        "fold_gain": gains.tolist(),
        "cv_gain": total.tolist(),
    }


class _DeepSets(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(10, 44), nn.Tanh(), nn.Linear(44, 44), nn.Tanh())
        self.head = nn.Sequential(nn.Linear(54, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, past, current):
        pooled = self.encoder(past).mean(dim=1)
        return self.head(torch.cat((pooled, current), dim=1)).squeeze(-1)


def _past(x):
    # Canonical order also makes floating-point normalization and pooling invariant.
    past = x[:, :-1]
    order = np.lexsort(np.moveaxis(past, 2, 0), axis=1)
    return np.take_along_axis(past, order[:, :, None], axis=1)


def _fit_set(x, targets, metadata, batches):
    past, current = _past(x), x[:, -1]
    stats = {"past": base._normalizer(past), "current": base._normalizer(current)}
    a = base._input(past, stats["past"])
    b = base._input(current, stats["current"])
    torch.random.default_generator.manual_seed(metadata["seed"])
    net = _DeepSets().float()
    optimizer = torch.optim.Adam(
        net.parameters(), lr=metadata["lr"], weight_decay=metadata["weight_decay"]
    )
    for idx in batches:
        loss = nn.functional.mse_loss(net(a[idx], b[idx]), targets[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), metadata["clip_norm"], error_if_nonfinite=True)
        optimizer.step()
    return {
        **stats,
        "parameters": sum(p.numel() for p in net.parameters()),
        "weights": {k: v.tolist() for k, v in net.state_dict().items()},
    }


def fit_models(x, y, groups, seed, *, updates=240):
    """Use the original estimators, training labels, initialization seed and final minibatches."""
    x = base._reports(x)
    y, groups = np.asarray(y, dtype=np.float64), np.asarray(groups)
    models = base.fit_models(x, y, groups, seed, updates=updates)
    seed, updates = int(seed), int(updates)
    # Child 1 reproduces the original final fits. Additional streams are for CV alone.
    _, draws, split, *fold_draws = np.random.SeedSequence(seed).spawn(3 + FOLDS)
    with base._cpu():
        batches = torch.from_numpy(base._batches(draws, len(y), updates))
        models["window"] = _fit_window(x, y, groups, seed, updates, batches, split, fold_draws)
        models["set"] = _fit_set(x, torch.tensor(y, dtype=torch.float32), models["metadata"], batches)
    return models


@torch.no_grad()
def predict(models, x):
    """Return farm-minus-ridge estimates using the stored training normalizers."""
    x = base._reports(x)
    window, bag = models["window"], models["set"]
    length = window["length"]
    if type(length) is not int or length not in LENGTHS:
        raise ValueError("Invalid stored window length")
    result = base.predict(models, x)
    with base._cpu():
        result["window"] = base._predict_net("history", window, x[:, -length:])
        net = _DeepSets().float().eval()
        net.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in bag["weights"].items()})
        values = net(base._input(_past(x), bag["past"]), base._input(x[:, -1], bag["current"]))
        result["set"] = values.numpy().astype(np.float64)
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite memory prediction")
    return result
