"""Fit a row-wise detector to Qwen visual embeddings with no language updates."""

import argparse
import hashlib
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.alignment.probe import item
from research.alignment.worlds import natural
from research.intervention.skills import PROJECTOR, VLM, digest, inputs
from research.intervention.vision import render
from research.relearn.games import OUT, restore as restore_game
from research.relearn.learn import BANK
from research.selective.learn import model

PENALTIES = (.001, .01, .1, 1.)


@lru_cache(maxsize=1)
def observations():
    parts = []
    with zipfile.ZipFile(BANK) as bank, tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for j, (folder, first) in enumerate((("", 220000), ("order/", 260000))):
            (root / "worlds.json").write_bytes(bank.read(f"alignment/{folder}worlds.json"))
            cases = natural(root, first)
            samples = []
            for c in range(4):
                for site in range(2 if j else 4):
                    i = 4*(8*c + 2*site + (c+site+j)%2)
                    samples.extend(cases[i:i+4])
            parts.append(samples)
    return parts


def targets(samples):
    """Training-only row labels derived from the original rendered marker."""
    y = np.zeros((len(samples), 9, 2))
    for i, ((_, col), image) in enumerate(samples):
        rows, cols = np.where((np.asarray(image) == [255, 219, 0]).all(axis=-1))
        if not len(rows) or int(cols.mean()//24)+1 != col:
            raise ValueError("Bad marker label")
        y[i, int(rows.mean()//32), int(col >= 7)] = 1
    return y


def encode(policy, image):
    import mlx.core as mx

    batch = inputs(policy, (image, item(image, "plain")[1][:1]))[0]
    tower = policy.model.vision_tower
    pixels = batch["pixel_values"].astype(tower.patch_embed.proj.weight.dtype)
    tokens, _ = tower(pixels, batch["image_grid_thw"])
    return normalize_tokens(tokens)


def normalize_tokens(tokens):
    import mlx.core as mx

    x = np.asarray(tokens.astype(mx.float32))
    if x.ndim != 2 or len(x) != 81 or not np.isfinite(x).all():
        raise ValueError("Unexpected visual grid")
    x = x / np.maximum(1e-8, np.linalg.norm(x, axis=1, keepdims=True))
    return x.reshape(9, -1)/3


def fit(x, y, penalty):
    """Weighted ridge in the dual with an unpenalized intercept."""
    a = x.reshape(-1, x.shape[-1]).astype(float)
    b = y.reshape(-1, 2)
    w = np.where(b.sum(axis=1) > 0, 8., 1.)
    u = np.average(a, axis=0, weights=w)
    v = np.average(b, axis=0, weights=w)
    centered = a-u
    dual = np.linalg.solve(centered @ centered.T + np.diag(penalty/w), b-v)
    coef = centered.T @ dual
    return coef, v-u @ coef


def predict(x, coef, intercept):
    return (x @ coef + intercept).max(axis=-2)


def fingerprint(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def run(root):
    policy, _ = model("projector")
    policy.model.eval()
    train, dev = observations()
    x, valid = [np.stack([encode(policy, im) for _, im in part]) for part in (train, dev)]
    y = targets(train)
    dev_truth = np.array([key[1] >= 7 for key, _ in dev])
    candidates, metrics = {}, []
    for penalty in PENALTIES:
        params = fit(x, y, penalty)
        scores = predict(valid, *params)
        errors = int((scores.argmax(axis=1) != dev_truth).sum())
        candidates[errors, penalty] = params
        metrics.append(dict(penalty=penalty, errors=errors, scores=scores.tolist()))
        print(penalty, errors, flush=True)
    best = min(candidates)
    path = root / "readout.npz"
    coef, intercept = candidates[best]
    np.savez(path, coef=coef, intercept=intercept)
    cfg = dict(model=VLM.name, projector=PROJECTOR, hash=digest(path), penalty=best[1],
               validation=metrics, images=[fingerprint(im) for _, im in train+dev])
    write(root / "readout-lock.json", cfg)
    score_images(policy, root, (render(restore_game(root, i)[0]) for i in range(128)))


def score_images(policy, root, images, replica=False):
    path = root / "readout.npz"
    cfg = read(root / "readout-lock.json")
    if digest(path) != cfg["hash"]:
        raise ValueError("Wrong head")
    folder = root / "replica" if replica else root
    rows = []
    with np.load(path) as saved:
        for i, image in enumerate(images):
            scores = predict(encode(policy, image), saved["coef"], saved["intercept"])
            rows.append(dict(index=i, image=fingerprint(image), scores=scores.tolist()))
            if (i+1) % 32 == 0:
                print(i+1, flush=True)
    write(folder / "readout.json", dict(hash=cfg["hash"], rows=rows))


def verify(root, images, replica=False):
    cfg = read(root / "readout-lock.json")
    folder = root / "replica" if replica else root
    data = read(folder / "readout.json")
    train, dev = observations()
    ids = [fingerprint(im) for _, im in train+dev]
    if (cfg["model"] != VLM.name or cfg["projector"] != PROJECTOR or cfg["hash"] != data["hash"]
            or cfg["images"] != ids or set(ids) & {fingerprint(im) for im in images}):
        raise ValueError("Readout data changed")
    choices = []
    for p, metrics in zip(PENALTIES, cfg["validation"], strict=True):
        scores = np.asarray(metrics["scores"])
        if scores.shape != (len(dev), 2) or not np.isfinite(scores).all():
            raise ValueError("Invalid development scores")
        errors = int((scores.argmax(axis=1) != [k[1] >= 7 for k, _ in dev]).sum())
        if p != metrics["penalty"] or errors != metrics["errors"]:
            raise ValueError("Wrong validation result")
        choices.append((errors, p))
    if min(choices)[1] != cfg["penalty"]:
        raise ValueError("Wrong ridge penalty")
    margins = []
    for i, (image, row) in enumerate(zip(images, data["rows"], strict=True)):
        if (row["image"] != fingerprint(image) or i != row["index"]
                or not np.isfinite(row["scores"]).all()):
            raise ValueError("Readout test image changed")
        left, right = row["scores"]
        margins.append(right-left)
    return np.array(margins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    run(parser.parse_args().root)
