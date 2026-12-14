"""Collect simultaneous self-play with separate fog-of-war views and no scripted seat."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from clausewitz.grand import GrandEnv
from .observation import terrain_image
from .orders import components, categorical, decode

INIT = 511
DEFAULT = Path("results/independent")
REVISION = "32f3e8ecf65426fc3306969496342d504bfa13f3"


def save_json(path, doc):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(doc, allow_nan=False, separators=(",", ":"))+"\n")
    tmp.replace(path)


def choose(backend, model, obs, board, limit, routes, seed):
    import mlx.core as mx
    from .qwen import inputs

    batch = inputs(backend, obs, board, limit)
    outputs = model(batch)
    mx.eval(outputs)
    logits = {k: np.asarray(v) for k, v in outputs.items()}
    rng = np.random.default_rng([seed, obs["turn"], obs["side"]])
    logp = []
    orders, trace = decode(obs, routes, limit, categorical(logits, rng, logp))
    return dict(orders=orders, logp=sum(logp), factors=len(trace))


def collect(root, site, seed, init=INIT, weights=None):
    root.mkdir(exist_ok=True, parents=True)
    path = root/"episode.json"
    params = dict(site=site, game_seed=seed, init=init, base=REVISION,
                  parent=hashlib.sha256(weights.read_bytes()).hexdigest() if weights else None)
    doc = json.loads(path.read_text()) if path.exists() else dict(config=params, turns=[])
    if doc["config"] != params:
        raise ValueError("Mismatched episode configuration")
    if "returns" in doc:
        return doc
    from .qwen import load
    backend, model, counts = load(init)
    if weights:
        import mlx.core as mx
        from clausewitz.llm.route_learning import restore
        restore(model, mx.load(str(weights)))
    doc["trainable"] = counts
    with GrandEnv() as env:
        a = env.reset(site=site, seed=seed)
        limit = env.terrain["limit"]
        board = terrain_image(env.terrain["tiles"], a["width"])
        routes = components(env.terrain["tiles"], a["width"])
        for pair in doc["turns"]:
            a, _, _ = env.step(pair[0]["orders"], opponent=pair[1]["orders"])
        start = time.monotonic()
        while not a["done"]:
            # Both observations precede either submission.
            pair = [choose(backend, model, obs, board, limit, routes, seed)
                    for obs in (a, env.view(1))]
            a, reward, done = env.step(pair[0]["orders"], opponent=pair[1]["orders"])
            doc["turns"].append(pair)
            if done:
                doc["returns"] = [reward, -reward]
                doc["score"] = [s["score"] for s in a["strategy"]["result"]["sides"]]
            save_json(path, doc)
            if done or len(doc["turns"])%10 == 1:
                print("turn", len(doc["turns"]), "seconds", round(time.monotonic()-start, 1),
                      "return", doc.get("returns"), flush=True)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--site", default="waterloo")
    parser.add_argument("--seed", type=int, default=51001)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    collect(args.root, args.site, args.seed, weights=args.weights)
