"""Reproduce sampled plans from the rollout policy and check a reloaded checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .observation import terrain_image
from .orders import components
from .rollout import REVISION, choose
from .train import indices, log_prob
from .verify import verify


def audit(root, count, weights=None):
    import mlx.core as mx
    from clausewitz.llm.route_learning import restore
    from .qwen import inputs, load

    path = root/"episode.json"
    doc = json.loads(path.read_text())
    cfg = doc["config"]
    report = json.loads((root/"update.json").read_text())
    parent = hashlib.sha256(weights.read_bytes()).hexdigest() if weights else None
    if (cfg["base"] != REVISION or cfg["parent"] != parent
            or report["episode"] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError("Wrong episode or starting policy")
    seed = cfg["game_seed"]
    keep = indices(len(doc["turns"]), count, seed+1987)
    terrain, decisions = verify(doc, keep)
    width = decisions[0][0]["width"]
    board = terrain_image(terrain["tiles"], width)
    routes = components(terrain["tiles"], width)
    backend, net, counts = load(cfg["init"])
    if counts != doc["trainable"]:
        raise ValueError("Wrong actor architecture")
    if weights:
        restore(net, mx.load(str(weights)))
    for obs, _, lp in decisions:
        stored = doc["turns"][obs["turn"]-1][obs["side"]]
        new = choose(backend, net, obs, board, terrain["limit"], routes, seed)
        if (new["orders"] != stored["orders"] or new["factors"] != stored["factors"]
                or not np.isclose(new["logp"], lp, atol=2e-4, rtol=1e-5)):
            raise ValueError("Failed to reproduce a sampled plan")
    print("Reproduced", len(decisions), "plans from the starting policy", flush=True)
    if not any(doc["returns"]):
        if report["status"] != "draw" or report["weights"] != parent or report["decisions"]:
            raise ValueError("Invalid draw record")
        return
    checkpoint = root/"update.safetensors"
    if (report["status"] != "updated"
            or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report["weights"]):
        raise ValueError("Wrong updated checkpoint")
    restore(net, mx.load(str(checkpoint)))
    for row, (obs, trace, lp) in zip(report["decisions"], decisions, strict=True):
        outputs = net(inputs(backend, obs, board, terrain["limit"]))
        actual = log_prob(outputs, trace).item()
        if (row["side"] != obs["side"] or row["turn"] != obs["turn"]
                or row["reward"] != doc["returns"][obs["side"]]
                or not np.allclose([row["logp"], row["new_logp"]], [lp, actual],
                                   atol=2e-4, rtol=1e-5)):
            raise ValueError("Failed to reproduce an updated likelihood")
    print("Verified", len(decisions), "likelihoods after checkpoint reload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    audit(args.root, args.count, args.weights)
