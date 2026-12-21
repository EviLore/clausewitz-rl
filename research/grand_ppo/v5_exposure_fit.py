"""Estimate farm-minus-ridge payoffs with matched opening batches and paired errors."""

from numbers import Integral

import numpy as np
import torch
from torch import nn

from . import v5_adapt_fit as base
from .v5_adapt_grid import NAMES

SCHEMA = "v5_exposure_fit_v1"
ARCHES = ("current", "window", "history")
LOSSES = ("standard", "contrast")
BATCH_OPENINGS = 9
WINDOW = 4
CONTRAST_WEIGHT = 0.5


def _batches(openings, seed, updates):
    draws = np.random.default_rng(seed).integers(openings, size=(updates, BATCH_OPENINGS))
    rows = draws[:, :, None] * len(NAMES) + np.arange(len(NAMES))
    return torch.from_numpy(rows.reshape(updates, -1))


def _frames(x, arch):
    if arch == "window":
        return "history", x[:, -WINDOW:]
    return arch, base._accessible(x, arch)


def _loss(pred, targets, objective):
    mse = nn.functional.mse_loss(pred, targets)
    if objective == "standard":
        return mse
    # Each opening is quiet, s0, t0, s1, t1, s2, t2. Quiet enters only the MSE.
    errors = (pred - targets).reshape(-1, len(NAMES))
    return mse + CONTRAST_WEIGHT * (errors[:, 1::2] - errors[:, 2::2]).square().mean()


def _fit(kind, features, targets, objective, batches, metadata):
    torch.random.default_generator.manual_seed(metadata["seed"])
    net = base._Net(kind).float()
    optimizer = torch.optim.Adam(
        net.parameters(), lr=metadata["lr"], weight_decay=metadata["weight_decay"]
    )
    for idx in batches:
        loss = _loss(net(features[idx]), targets[idx], objective)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), metadata["clip_norm"], error_if_nonfinite=True)
        optimizer.step()
    return {
        "parameters": sum(p.numel() for p in net.parameters()),
        "weights": {k: v.tolist() for k, v in net.state_dict().items()},
    }


def fit_models(x, y, seed, *, updates=240):
    """Train all six estimators on the same draws of complete, contiguous openings."""
    x = base._reports(x)
    y = np.asarray(y, dtype=np.float32)
    if len(x) % len(NAMES):
        raise ValueError("Expected seven ordered conditions per training opening")
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Expected one finite payoff difference per condition")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or not 0 <= seed < 2**63:
        raise ValueError("Expected a nonnegative integer seed below 2**63")
    if not isinstance(updates, Integral) or isinstance(updates, bool) or updates < 1:
        raise ValueError("Expected a positive update count")
    metadata = {
        "schema": SCHEMA,
        "seed": int(seed),
        "updates": int(updates),
        "openings": len(x) // len(NAMES),
        "examples": len(x),
        "batch_openings": BATCH_OPENINGS,
        "batch_size": BATCH_OPENINGS * len(NAMES),
        "window": WINDOW,
        "contrast_weight": CONTRAST_WEIGHT,
        "optimizer": "Adam",
        "lr": 0.003,
        "weight_decay": 0.0001,
        "clip_norm": 1.0,
    }
    models = {"metadata": metadata, **{key: {} for key in LOSSES}}
    with base._cpu():
        batches = _batches(metadata["openings"], metadata["seed"], metadata["updates"])
        targets = torch.tensor(y)
        for arch in ARCHES:
            kind, frames = _frames(x, arch)
            stats = base._normalizer(frames)
            features = base._input(frames, stats)
            for objective in LOSSES:
                model = _fit(kind, features, targets, objective, batches, metadata)
                models[objective][arch] = {**stats, **model}
    return models


@torch.no_grad()
def predict(models, x):
    """Score each public history independently using the stored training normalizers."""
    x = base._reports(x)
    if models["metadata"]["schema"] != SCHEMA or models["metadata"]["window"] != WINDOW:
        raise ValueError("Unexpected exposure model format")
    result = {key: {} for key in LOSSES}
    with base._cpu():
        for arch in ARCHES:
            kind, frames = _frames(x, arch)
            for objective in LOSSES:
                values = base._predict_net(kind, models[objective][arch], frames)
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite exposure prediction")
                result[objective][arch] = values
    return result
