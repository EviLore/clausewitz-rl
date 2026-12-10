"""Odd-r offset hex geometry on a 12x12 board with precomputed lookup tables.

Hexes are indexed ``index = row * COLS + col``. Odd rows are shifted half a hex to the
right ("odd-r" layout). Distances are computed exactly via axial/cube coordinates.

A 180-degree board rotation maps ``index -> N_HEX - 1 - index`` and preserves hex
adjacency and distance, which lets every observation be encoded from a canonical
"own side at the bottom" perspective for self-play.
"""

from __future__ import annotations

import math

import numpy as np

ROWS = 12
COLS = 12
N_HEX = ROWS * COLS


def to_index(row: int, col: int) -> int:
    return row * COLS + col


def to_rowcol(index: int) -> tuple[int, int]:
    return divmod(int(index), COLS)


def offset_to_axial(row: int, col: int) -> tuple[int, int]:
    """Convert odd-r offset coordinates to axial ``(q, r)``."""
    q = col - (row - (row & 1)) // 2
    return q, row


def _build_tables() -> tuple[np.ndarray, tuple[tuple[int, ...], ...], np.ndarray]:
    q = np.empty(N_HEX, dtype=np.int64)
    r = np.empty(N_HEX, dtype=np.int64)
    for i in range(N_HEX):
        row, col = to_rowcol(i)
        q[i], r[i] = offset_to_axial(row, col)
    dq = q[:, None] - q[None, :]
    dr = r[:, None] - r[None, :]
    ds = -dq - dr
    dist = np.maximum(np.maximum(np.abs(dq), np.abs(dr)), np.abs(ds)).astype(np.int16)
    neighbors = tuple(tuple(int(j) for j in np.flatnonzero(dist[i] == 1)) for i in range(N_HEX))
    padded = np.full((N_HEX, 6), -1, dtype=np.int64)
    for i, nb in enumerate(neighbors):
        padded[i, : len(nb)] = nb
    return dist, neighbors, padded


DISTANCE, NEIGHBORS, NEIGHBORS_PADDED = _build_tables()
MAX_DISTANCE = int(DISTANCE.max())


def rotate_180(index: int) -> int:
    """Map a hex to its point-symmetric counterpart (180-degree board rotation)."""
    return N_HEX - 1 - int(index)


def within(center: int, radius: int) -> np.ndarray:
    """Boolean mask of hexes within ``radius`` of ``center``."""
    return DISTANCE[int(center)] <= radius


def pixel_center(index: int, size: float = 1.0) -> tuple[float, float]:
    """Pointy-top pixel center for rendering (x right, y down)."""
    row, col = to_rowcol(index)
    x = size * math.sqrt(3.0) * (col + 0.5 * (row & 1))
    y = size * 1.5 * row
    return x, y
