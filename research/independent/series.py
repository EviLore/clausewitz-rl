"""Run a fixed sequence of self-play games, carrying forward every update."""
import argparse
import hashlib
import json
from pathlib import Path

from .rollout import collect, save_json
from .train import train
from .verify import verify


def run(root, site, start, games, count):
    if games < 1 or count < 1:
        raise ValueError("Expected positive games and turns")
    root.mkdir(exist_ok=True, parents=True)
    spec = dict(site=site, first_seed=start, turns_per_game=count)
    protocol = root/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != spec:
        raise ValueError("Use a new folder for a different protocol")
    save_json(protocol, spec)
    weights = None
    for seed in range(start, start+games):
        path = root/str(seed)
        doc = collect(path, site, seed, weights=weights)
        log = path/"update.json"
        if not log.exists():
            weights = train(path, count, weights)
        else:
            # Never silently resume from a different parent or a modified game.
            verify(doc)
            report = json.loads(log.read_text())
            decisive = any(doc["returns"])
            if decisive:
                weights = path/"update.safetensors"
            expected = hashlib.sha256(weights.read_bytes()).hexdigest() if weights else None
            if (report["episode"] != hashlib.sha256((path/"episode.json").read_bytes()).hexdigest()
                    or report["status"] != ("updated" if decisive else "draw")
                    or len(report["decisions"]) != (2*count if decisive else 0)
                    or report["weights"] != expected):
                raise ValueError(f"Invalid update record for {seed}")
        print(seed, doc["returns"], doc["score"], weights, flush=True)
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--site", default="waterloo")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.site, args.start, args.games, args.count)
