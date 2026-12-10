"""Procedural, point-symmetric theater map generation.

Only the top half of the board (player 1's side) is generated; the bottom half is its
exact 180-degree rotation, so both sides always face a perfectly fair battlefield.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clausewitz.doctrine import DoctrineConfig, Terrain
from clausewitz.hexgrid import COLS, DISTANCE, N_HEX, NEIGHBORS, rotate_180, to_index, to_rowcol

HALF = N_HEX // 2


@dataclass(frozen=True)
class MapLayout:
    terrain: np.ndarray  # int8[N_HEX]
    hq: tuple[int, int]  # HQ hex for player 0 (bottom) and player 1 (top)
    supply_nodes: tuple[int, ...]  # capturable non-HQ depots
    depots: tuple[int, ...]  # all depot hexes (HQs + supply nodes)
    deploy: tuple[np.ndarray, np.ndarray]  # deployment hexes per player


def _grow(
    terrain: np.ndarray,
    rng: np.random.Generator,
    seed: int,
    size: int,
    value: int,
    protected: set[int],
    chain: bool,
) -> int:
    """Grow a blob (or a chain when ``chain``) of ``value`` terrain within the top half."""
    terrain[seed] = value
    placed = [seed]
    attempts = 0
    while len(placed) < size and attempts < 6 * size:
        attempts += 1
        base = placed[-1] if chain else placed[int(rng.integers(len(placed)))]
        options = [
            n for n in NEIGHBORS[base] if n < HALF and terrain[n] == Terrain.OPEN and n not in protected
        ]
        if not options:
            if chain:
                break
            continue
        nxt = options[int(rng.integers(len(options)))]
        terrain[nxt] = value
        placed.append(nxt)
    return len(placed)


def generate_map(cfg: DoctrineConfig, rng: np.random.Generator) -> MapLayout:
    terrain = np.full(N_HEX, int(Terrain.OPEN), dtype=np.int8)

    hq1 = to_index(0, int(rng.integers(4, 8)))
    hq0 = rotate_180(hq1)
    protected: set[int] = {hq1, *NEIGHBORS[hq1]}

    # Capturable supply nodes in the contested middle band (rows 3-5), mirrored below.
    candidates = [h for h in range(to_index(3, 0), HALF) if 1 <= to_rowcol(h)[1] <= COLS - 2]
    nodes: list[int] = []
    for h in rng.permutation(candidates):
        h = int(h)
        if len(nodes) >= cfg.n_supply_nodes // 2:
            break
        if all(DISTANCE[h, c] >= 3 for c in nodes) and DISTANCE[h, rotate_180(h)] >= 3:
            nodes.append(h)
    protected.update(nodes)

    # Cover blobs (urban blocks / forest).
    target_cover = int(round(cfg.cover_frac * HALF))
    placed, attempts = 0, 0
    while placed < target_cover and attempts < 400:
        attempts += 1
        s = int(rng.integers(HALF))
        if terrain[s] != Terrain.OPEN or s in protected:
            continue
        size = min(int(rng.integers(3, 8)), target_cover - placed)
        placed += _grow(terrain, rng, s, size, int(Terrain.COVER), protected, chain=False)

    # Ridge lines (high ground).
    target_ridge = int(round(cfg.ridge_frac * HALF))
    placed, attempts = 0, 0
    while placed < target_ridge and attempts < 400:
        attempts += 1
        s = int(rng.integers(HALF))
        if terrain[s] != Terrain.OPEN or s in protected:
            continue
        size = min(int(rng.integers(2, 5)), target_ridge - placed)
        placed += _grow(terrain, rng, s, size, int(Terrain.RIDGE), protected, chain=True)

    terrain[hq1] = Terrain.DEPOT
    for n in nodes:
        terrain[n] = Terrain.DEPOT

    for h in range(HALF):
        terrain[rotate_180(h)] = terrain[h]

    all_nodes = tuple(sorted(nodes + [rotate_180(n) for n in nodes]))
    depots = tuple(sorted({hq0, hq1, *all_nodes}))
    deploy1 = np.array([h for h in range(to_index(3, 0)) if terrain[h] != Terrain.DEPOT], dtype=np.int64)
    deploy0 = np.array([rotate_180(int(h)) for h in deploy1], dtype=np.int64)
    return MapLayout(
        terrain=terrain,
        hq=(hq0, hq1),
        supply_nodes=all_nodes,
        depots=depots,
        deploy=(deploy0, deploy1),
    )
