"""Cache spatial features from the locked Qwen projector and earlier ring detector."""

import argparse
from functools import lru_cache
from pathlib import Path
import time

import numpy as np

from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import PROJECTOR, VLM, digest
from research.intervention.vision import render
from research.relearn.games import OUT as PREVIOUS
from research.relearn.readout import encode, predict
from research.selective.learn import model
from research.selector.games import OUT, SIZES, cases, file, observation, validate

HEAD = "dff3479719e85de841534fdaa996c48294a0c5de75b97b91cbc2fb25f0939cf1"
WIDTH = 48
DIM = 9*WIDTH
SEED = 20261212


@lru_cache(maxsize=1)
def projection():
    signs = np.random.default_rng(SEED).integers(2, size=(2560, WIDTH), dtype=np.int8)
    return (2*signs-1).astype(np.float32)/np.float32(np.sqrt(WIDTH))


def compress(tokens, head):
    """Keep a 3 by 3 grid of mean embeddings and the detector's two raw scores."""
    grid = tokens.reshape(3, 3, 3, 3, 2560).mean(axis=(1, 3))
    spatial = (grid @ projection()).reshape(-1)
    return np.r_[spatial, predict(tokens, *head)].astype(np.float32)


def encoder():
    path = PREVIOUS / "readout.npz"
    if digest(path) != HEAD:
        raise ValueError("Expected the locked visual detector from relearn")
    with np.load(path) as data:
        head = data["coef"], data["intercept"]
    policy, _ = model("projector")
    policy.model.eval()

    def extract(image):
        return compress(encode(policy, image), head)

    return extract


def config(split):
    return dict(split=split, model=VLM.name, projector=PROJECTOR, readout=HEAD,
                width=WIDTH, seed=SEED)


def extract_split(root, split, follow=False):
    process = encoder()
    folder = root / "features"
    folder.mkdir(exist_ok=True)
    cfg = dict(config(split), versions=runtime_versions())
    meta = folder / f"{split}.json"
    dest = folder / f"{split}.npy"
    vectors, hashes = [], []
    if meta.exists():
        data = read(meta)
        if data["config"] != cfg or data["digest"] != digest(dest):
            raise ValueError("Feature cache changed")
        hashes = data["images"]
        vectors = list(np.load(dest, allow_pickle=False))
        if len(hashes) != len(vectors) or len(hashes) % 2:
            raise ValueError("Invalid partial cache")
    for i, t in enumerate(cases(split)):
        path = file(root, t)
        limit = time.monotonic() + 300
        while follow and not path.exists() and time.monotonic() < limit:
            time.sleep(2)
        data = read(path)
        validate(t, data)
        for seat in data["seats"]:
            j = 2*i + seat["seat"]
            if j < len(hashes):
                if hashes[j] != seat["image"]:
                    raise ValueError("Opening changed")
                continue
            vectors.append(process(render(observation(t, seat))))
            hashes.append(seat["image"])
        if (i+1) % 40 == 0 and len(hashes) == 2*(i+1):
            tmp = dest.with_suffix(".partial.npy")
            np.save(tmp, np.stack(vectors))
            tmp.replace(dest)
            write(meta, dict(config=cfg, images=hashes, digest=digest(dest)))
            print(split, i+1, "maps", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SIZES)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    extract_split(args.root, args.split, args.follow)
