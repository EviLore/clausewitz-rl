"""Audit the archived full campaigns and estimate paired decoder effects."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .v5_decode import ALL, BASE, FACTORS, FITS, JOBS, check_cell, select_factor

ARCHIVE = Path(__file__).with_name("results_v5_decode.json.gz")
SCHEMA = "v5_decode_v1"


def load_cells(data):
    if data["schema"] != SCHEMA or data["factors"] != list(FACTORS):
        raise ValueError("Unexpected archive format")
    base = json.loads(BASE.read_text())
    cells = {}
    for cell in data["cells"]:
        key = (cell["panel"], cell["fit"], cell["mask"])
        if key in cells:
            raise ValueError("Duplicate cell")
        cells[key] = cell

    def read(panel, masks):
        result = {}
        for sd in FITS:
            result[sd] = {}
            for mask in masks:
                key = (panel, sd, mask)
                if key not in cells:
                    raise ValueError(f"Missing cell {key}")
                result[sd][mask] = check_cell(cells.pop(key), panel, sd, mask, base)
        return result

    screen = read("screen", range(8))
    selected = select_factor(screen)
    repeat = read("repeat", [0, ALL ^ (1 << selected), ALL])
    if cells:
        raise ValueError("Unexpected cells")
    return screen, repeat, selected


def summarize(rows):
    n = len(rows)
    wdl = [sum(r["reward"] == outcome for r in rows) for outcome in (1, 0, -1)]
    turns = sum(r["turns"] for r in rows)
    lost = sum(r["collapsed"] for r in rows)
    return {
        "games": n,
        "turns": turns,
        "wdl": wdl,
        "score": (wdl[0] + 0.5 * wdl[1]) / n,
        "lost": lost,
        "collapse": lost / n,
        "margin": sum(r["margin"] for r in rows) / n,
        "orders_per_turn": sum(r["orders"] for r in rows) / turns,
        "orderless_games": sum(r["orders"] == 0 for r in rows),
        "empty_rate": sum(r["empty_turns"] for r in rows) / turns,
    }


def effect(cells, bit, backgrounds):
    # Positive differences always favor greedy decoding of this factor.
    # check_cell fixes game order to (seed, site, side) across all masks.
    pairs = [(cells[m], cells[m ^ bit]) for m in backgrounds]
    deltas = np.array(
        [
            [
                [
                    float(a["collapsed"]) - float(b["collapsed"]),
                    (b["reward"] - a["reward"]) / 2,
                    b["margin"] - a["margin"],
                ]
                for a, b in zip(sampled, greedy, strict=True)
            ]
            for sampled, greedy in pairs
        ]
    )
    blocks = deltas.mean(axis=0).reshape(-1, len(JOBS), 3).mean(axis=1)
    rng = np.random.default_rng(121917)
    indices = rng.integers(0, len(blocks), size=(5000, len(blocks)))
    interval = np.quantile(blocks[indices].mean(axis=1), [0.025, 0.975], axis=0)
    return {
        metric: {"mean": float(blocks[:, i].mean()), "ci95": interval[:, i].tolist()}
        for i, metric in enumerate(["collapse_reduction", "score_gain", "margin_gain"])
    }


def report(data):
    screen, repeat, selected = load_cells(data)
    chosen = 1 << selected
    result = {"selected": FACTORS[selected], "games": 0, "turns": 0}
    for panel, by_fit in (("screen", screen), ("repeat", repeat)):
        result[panel] = {}
        for sd, cells in by_fit.items():
            summaries = {mask: summarize(rows) for mask, rows in cells.items()}
            result["games"] += sum(r["games"] for r in summaries.values())
            result["turns"] += sum(r["turns"] for r in summaries.values())
            fits = {"cells": summaries, "single": {}, "marginal": {}}
            for i, factor in enumerate(FACTORS):
                bit = 1 << i
                if panel == "screen" or i == selected:
                    fits["single"][factor] = effect(cells, bit, [ALL])
                if panel == "screen":
                    fits["marginal"][factor] = effect(cells, bit, [m for m in range(8) if m & bit])
            fits["by_seat"] = {
                f"{site}-{side}": {
                    mask: summarize([r for r in cells[mask] if (r["site"], r["side"]) == (site, side)])
                    for mask in (ALL, ALL ^ chosen, 0)
                }
                for site, side in JOBS
            }
            result[panel][sd] = fits
    result["replicated"] = all(
        result["repeat"][sd]["single"][FACTORS[selected]]["collapse_reduction"]["ci95"][0] > 0
        for sd in FITS
    )
    return result


def pack(source: Path, output: Path):
    cells = [json.loads(p.read_text()) for p in sorted(source.glob("*.json"))]
    data = {"schema": SCHEMA, "factors": list(FACTORS), "cells": cells}
    report(data)
    blob = gzip.compress(json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    if json.loads(gzip.decompress(blob)) != data:
        raise ValueError("Archive round trip failed")
    with output.open("xb") as stream:
        stream.write(blob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, help="Directory of completed simulation cells")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.pack:
        pack(args.pack, args.archive)
    data = json.loads(gzip.decompress(args.archive.read_bytes()))
    print(json.dumps(report(data), indent=2, allow_nan=False))
