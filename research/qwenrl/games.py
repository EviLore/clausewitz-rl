"""Collect the independent matched-game panel for Qwen RL."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from clausewitz.doctrine import THEATER_ORDER
from research.midgame.games import SITES, collect, initialize
from research.qwenrl.board import OUT

PER = 20


def panel():
    return [dict(split="test", campaign=c, site=s, seed=110000000+100000*i+1000*j+n)
            for i, c in enumerate(THEATER_ORDER) for j, s in enumerate(SITES) for n in range(PER)]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--mode", choices=("run", "verify", "resimulate"), default="run")
    args = cli.parse_args()
    (args.root / "test").mkdir(parents=True, exist_ok=True)
    jobs = [(args.root, t, args.mode) for t in panel()]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        for i, _ in enumerate(pool.map(collect, jobs), 1):
            if not i%80:
                print(i, "maps", flush=True)
