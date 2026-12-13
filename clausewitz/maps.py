"""Procedural, point-symmetric theater map generation across 25 historical battle-site shapes.

Only the top half of the board (player 1's side) is generated; the bottom half is its
exact 180-degree rotation, so both sides always face a perfectly fair battlefield.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clausewitz.battlefields import BATTLES
from clausewitz.doctrine import DoctrineConfig, Terrain
from clausewitz.hexgrid import COLS, DISTANCE, N_HEX, NEIGHBORS, ROWS, rotate_180, to_index, to_rowcol

HALF = N_HEX // 2


@dataclass(frozen=True)
class BoardShapeSpec:
    key: str
    name: str
    description: str
    obstacle_kind: str = "void"  # "void" (off-board margin) | "river" | "cliff"


BOARD_SHAPES: dict[str, BoardShapeSpec] = {
    "austerlitz": BoardShapeSpec(
        key="austerlitz",
        name="Austerlitz (1805 · 12×12 Plateau)",
        description="Full 12×12 classic operational theater: Pratzen Heights maneuver & grand combined-arms envelopment.",
        obstacle_kind="void",
    ),
    "somosierra": BoardShapeSpec(
        key="somosierra",
        name="Somosierra (1808 · 12×6 Gorge)",
        description="Narrow 12×6 alpine pass forcing frontal artillery duels and shock column breakthroughs with no wide flanks.",
        obstacle_kind="void",
    ),
    "waterloo": BoardShapeSpec(
        key="waterloo",
        name="Waterloo (1815 · 8×12 Ridge Front)",
        description="Wide shallow 8×12 battle line: immediate engagement, Infantry Squares on the crest, and rapid flank sweeps.",
        obstacle_kind="void",
    ),
    "borodino": BoardShapeSpec(
        key="borodino",
        name="Borodino (1812 · 10×10 Redoubt)",
        description="Compact 10×10 high-density killing ground centered on fiercely contested field redoubts.",
        obstacle_kind="void",
    ),
    "aspern_essling": BoardShapeSpec(
        key="aspern_essling",
        name="Aspern-Essling (1809 · Twin Bridges)",
        description="Impassable Danube river channel spanned by two fortified flank bridges (On War Bk VI Ch. 18).",
        obstacle_kind="river",
    ),
    "berezina": BoardShapeSpec(
        key="berezina",
        name="Berezina (1812 · Central Causeway)",
        description="Frozen river barrier funneling both armies through one wide central crossing under heavy fire.",
        obstacle_kind="river",
    ),
    "friedland": BoardShapeSpec(
        key="friedland",
        name="Friedland (1807 · Alle Hourglass)",
        description="River-bend hourglass pinching the center while leaving broad rear pockets where overextended corps get trapped.",
        obstacle_kind="void",
    ),
    "leipzig": BoardShapeSpec(
        key="leipzig",
        name="Leipzig (1813 · Nations Octagon)",
        description="Clipped-corner octagonal battlefield encouraging converging multi-axis encirclement.",
        obstacle_kind="void",
    ),
    "jena_auerstedt": BoardShapeSpec(
        key="jena_auerstedt",
        name="Jena-Auerstedt (1806 · Twin Valleys)",
        description="Central impassable escarpment splitting the field into twin eastern & western valleys requiring split-corps command.",
        obstacle_kind="cliff",
    ),
    "wagram": BoardShapeSpec(
        key="wagram",
        name="Wagram (1809 · Marchfeld Oblique)",
        description="Diagonal Marchfeld plain rewarding oblique-order concentration and sweeping flank envelopments.",
        obstacle_kind="void",
    ),
}

# Freeze historical random draws and the research training distribution.
BOARD_SHAPE_ORDER: tuple[str, ...] = tuple(BOARD_SHAPES)
TRANSFER_SITES = tuple(BATTLES)
for key, site in BATTLES.items():
    BOARD_SHAPES[key] = BoardShapeSpec(key, site.name, site.description, site.obstacle_kind)
ALL_SITES = tuple(BOARD_SHAPES)
DEFAULT_BOARD_SHAPE = "austerlitz"


def board_shape_mask(board_shape: str = DEFAULT_BOARD_SHAPE) -> np.ndarray:
    """Return a point-symmetric ``bool[N_HEX]`` playable mask for a historical battle-site shape."""
    if board_shape == "standard_12x12":
        board_shape = "austerlitz"
    if board_shape not in BOARD_SHAPES:
        raise ValueError(f"Unknown board_shape {board_shape!r}; choose from {ALL_SITES}")

    mask = np.zeros(N_HEX, dtype=bool)
    for h in range(HALF):
        r, c = to_rowcol(h)
        if board_shape == "austerlitz":
            ok = True
        elif board_shape == "somosierra":
            ok = 3 <= c <= 8
        elif board_shape == "waterloo":
            ok = r >= 2
        elif board_shape == "borodino":
            ok = r >= 1 and 1 <= c <= 10
        elif board_shape == "aspern_essling":
            ok = (r != 5) or (c in (2, 3, 8, 9))
        elif board_shape == "berezina":
            ok = (r != 5) or (4 <= c <= 7)
        elif board_shape == "friedland":
            if r <= 2:
                ok = 1 <= c <= 10
            elif r <= 4:
                ok = 2 <= c <= 9
            else:
                ok = 3 <= c <= 8
        elif board_shape == "leipzig":
            ok = (r + c >= 3) and (r + (COLS - 1 - c) >= 3)
        elif board_shape == "jena_auerstedt":
            ok = not (r >= 4 and c in (5, 6))
        elif board_shape == "wagram":
            # Oblique beveled plain mirrored symmetrically across the board center
            shift = (5 - r) * 0.42
            ok = abs((c - 5.5) + shift) <= 4.35
        else:
            ok = BATTLES[board_shape].rows[r][c] != "#"
        mask[h] = ok
        mask[rotate_180(h)] = ok
    return mask


@dataclass(frozen=True)
class MapLayout:
    terrain: np.ndarray  # int8[N_HEX]
    hq: tuple[int, int]  # HQ hex for player 0 (bottom) and player 1 (top)
    supply_nodes: tuple[int, ...]  # capturable non-HQ depots
    depots: tuple[int, ...]  # all depot hexes (HQs + supply nodes)
    deploy: tuple[np.ndarray, np.ndarray]  # deployment hexes per player
    board_shape: str = DEFAULT_BOARD_SHAPE
    playable: np.ndarray | None = None  # bool[N_HEX]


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


def generate_map(
    cfg: DoctrineConfig,
    rng: np.random.Generator,
    board_shape: str = DEFAULT_BOARD_SHAPE,
) -> MapLayout:
    if board_shape in ("random", "random_all"):
        pool = BOARD_SHAPE_ORDER if board_shape == "random" else ALL_SITES
        board_shape = pool[int(rng.integers(len(pool)))]
    elif board_shape == "standard_12x12":
        board_shape = "austerlitz"

    playable = board_shape_mask(board_shape)
    terrain = np.where(playable, int(Terrain.OPEN), int(Terrain.VOID)).astype(np.int8)

    top_playable = [h for h in range(HALF) if playable[h]]
    min_row = min(to_rowcol(h)[0] for h in top_playable)
    top_row_hexes = [h for h in top_playable if to_rowcol(h)[0] == min_row]

    # Place P1 HQ in the central band of the northernmost playable row
    cols_in_top = [to_rowcol(h)[1] for h in top_row_hexes]
    c_lo, c_hi = min(cols_in_top), max(cols_in_top)
    center_band = [h for h in top_row_hexes if c_lo + 1 <= to_rowcol(h)[1] <= c_hi - 1]
    hq_pool = [h for h in top_row_hexes if 4 <= to_rowcol(h)[1] <= 7] or center_band or top_row_hexes
    hq1 = int(hq_pool[int(rng.integers(len(hq_pool)))])
    hq0 = rotate_180(hq1)
    protected: set[int] = {hq1, *[n for n in NEIGHBORS[hq1] if playable[n]]}

    # Preserve authored landmarks and count them toward terrain budgets.
    if board_shape in BATTLES:
        markers = {"^": Terrain.RIDGE, "+": Terrain.COVER, "=": Terrain.OPEN}
        for h, symbol in enumerate("".join(BATTLES[board_shape].rows)):
            if symbol in markers:
                protected.add(h)
                terrain[h] = markers[symbol]

    # Capturable supply nodes in the contested middle band (bottom half of top half), mirrored below.
    mid_row_start = max(min_row + 2, 3)
    candidates = [
        h for h in top_playable
        if to_rowcol(h)[0] >= mid_row_start and h not in protected
    ]
    # Prefer interior columns when available
    interior = [h for h in candidates if 1 <= to_rowcol(h)[1] <= COLS - 2]
    pool = interior if len(interior) >= cfg.n_supply_nodes else candidates
    nodes: list[int] = []
    for min_sep in (3, 2, 1):
        for h in rng.permutation(pool):
            h = int(h)
            if len(nodes) >= cfg.n_supply_nodes // 2:
                break
            if h in nodes:
                continue
            if all(DISTANCE[h, c] >= min_sep for c in nodes) and DISTANCE[h, rotate_180(h)] >= min_sep:
                nodes.append(h)
        if len(nodes) >= cfg.n_supply_nodes // 2:
            break
    protected.update(nodes)

    playable_half = len(top_playable)

    # Cover blobs (urban blocks / forest).
    target_cover = int(round(cfg.cover_frac * playable_half))
    placed, attempts = np.count_nonzero(terrain == Terrain.COVER), 0
    while placed < target_cover and attempts < 400:
        attempts += 1
        s = int(top_playable[int(rng.integers(playable_half))])
        if terrain[s] != Terrain.OPEN or s in protected:
            continue
        size = min(int(rng.integers(3, 8)), target_cover - placed)
        placed += _grow(terrain, rng, s, size, int(Terrain.COVER), protected, chain=False)

    # Ridge lines (high ground).
    target_ridge = int(round(cfg.ridge_frac * playable_half))
    placed, attempts = np.count_nonzero(terrain == Terrain.RIDGE), 0
    while placed < target_ridge and attempts < 400:
        attempts += 1
        s = int(top_playable[int(rng.integers(playable_half))])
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

    # Deployment zone: top playable rows (expanding until >= max roster size + margin)
    min_deploy = max(sum(cfg.roster) + 2, 12)
    deploy_rows = 3
    deploy1_list: list[int] = []
    while deploy_rows <= 6:
        deploy1_list = [
            h for h in top_playable
            if to_rowcol(h)[0] < min_row + deploy_rows and terrain[h] != Terrain.DEPOT
        ]
        if len(deploy1_list) >= min_deploy:
            break
        deploy_rows += 1
    deploy1 = np.array(deploy1_list, dtype=np.int64)
    deploy0 = np.array([rotate_180(int(h)) for h in deploy1], dtype=np.int64)
    return MapLayout(
        terrain=terrain,
        hq=(hq0, hq1),
        supply_nodes=all_nodes,
        depots=depots,
        deploy=(deploy0, deploy1),
        board_shape=board_shape,
        playable=playable,
    )
