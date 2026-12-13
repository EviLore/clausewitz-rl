"""Time the training-only part of a four-campaign pass after loading the cached arrays."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from research.midgame.learn import initialize, network, stream
from research.priority.learn import METHODS, ORDERS, PRIOR, data, fit


def benchmark(previous, repeats=10):
    initialize()
    t = perf_counter()
    x, q, ok, _, _ = data(previous)
    print("Training input seconds", perf_counter()-t, "examples", int(ok.sum()))
    print("Head parameters", sum(w.numel() for w in network(x.shape[1], 41).parameters()))
    y = (q[:, :, 1]-q[:, :, 0]).mean(axis=1)
    for m in ("original", *METHODS):
        times = []
        for i in range(repeats+1):
            start = perf_counter()
            if m == "original":
                list(stream(x, y, ok, ORDERS[0], "anchor", 41+i%5))
            else:
                fit(x, q, ok, ORDERS[0], 41+i%5, m)
            times.append(perf_counter()-start)
        print(m, "first pass", times[0], "warm median", np.median(times[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=PRIOR)
    benchmark(parser.parse_args().previous)
