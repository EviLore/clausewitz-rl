"""Full registry, simulator invariants and standalone browser parity."""

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from clausewitz.battlefields import BATTLES
from clausewitz.doctrine import THEATER_ORDER, Terrain
from clausewitz.game import WargameEnv
from clausewitz.hexgrid import NEIGHBORS
from clausewitz.maps import ALL_SITES, BOARD_SHAPES, BOARD_SHAPE_ORDER, TRANSFER_SITES, board_shape_mask
from clausewitz.server import ArenaManager


def test_roster_and_random_pools():
    assert len(BOARD_SHAPE_ORDER) == 10 and len(TRANSFER_SITES) == 15
    assert ALL_SITES == BOARD_SHAPE_ORDER + TRANSFER_SITES == tuple(BOARD_SHAPES)
    assert tuple(x["key"] for x in ArenaManager().list_meta()["board_shapes"]) == ALL_SITES
    assert len({board_shape_mask(s).tobytes() for s in ALL_SITES}) == 25
    for option, pool in (("random", BOARD_SHAPE_ORDER), ("random_all", ALL_SITES)):
        for seed in range(40):
            env = WargameEnv(seed=seed, board_shape=option)
            assert env.layout.board_shape == pool[np.random.default_rng(seed).integers(len(pool))]


@pytest.mark.parametrize("site", TRANSFER_SITES)
def test_landmarks_and_deployments(site):
    b = BATTLES[site]
    assert len(b.rows) == 6 and all(len(r) == 12 for r in b.rows)
    assert set("".join(b.rows)) <= set("#.^+=")
    mask = board_shape_mask(site)
    assert np.array_equal(mask, mask[::-1])
    todo = [np.flatnonzero(mask)[0]]
    seen = set(todo)
    while todo:
        for n in NEIGHBORS[todo.pop()]:
            if mask[n] and n not in seen:
                seen.add(n)
                todo.append(n)
    assert len(seen) == mask.sum()
    for campaign in THEATER_ORDER:
        for seed in (3, 17, 33):
            env = WargameEnv(campaign, seed=seed, board_shape=site)
            layout = env.layout
            assert np.array_equal(env.terrain, env.terrain[::-1])
            assert np.array_equal(mask, env.terrain != Terrain.VOID)
            for h, mark in enumerate("".join(b.rows)):
                if mark in "^+=":
                    assert (
                        env.terrain[h]
                        == {"^": Terrain.RIDGE, "+": Terrain.COVER, "=": Terrain.OPEN}[mark]
                    )
            assert len(set(layout.depots)) == 2 + env.doctrine.n_supply_nodes
            assert len({u.pos for u in env.units}) == 2 * sum(env.doctrine.roster)
            assert all(u.pos in layout.deploy[u.owner] for u in env.units)
            assert env.action_mask().any()


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for standalone browser engine")
def test_standalone_matches_fixed_geometry():
    script = """
    global.window=global;
    require('./docs/standalone_engine.js');
    const api=StandaloneArena, meta=api.getMeta();
    console.log(JSON.stringify(meta.board_shapes.map(site=>({
        key: site.key, name:site.name, kind:site.obstacle_kind,
        mask:api.boardShapeMask(site.key),preview:api.previewTerrain(site.key),
        runs:meta.theaters.map(t=>api.createGame({theater:t.key,board_shape:site.key,seed:4}).state.terrain)
    }))));
    """
    result = json.loads(
        subprocess.check_output(["node", "-e", script], cwd=Path(__file__).resolve().parents[1])
    )
    assert tuple(x["key"] for x in result) == ALL_SITES
    for data in result:
        key = data["key"]
        assert data["name"] == BOARD_SHAPES[key].name
        assert data["kind"] == BOARD_SHAPES[key].obstacle_kind
        mask = board_shape_mask(key)
        assert data["mask"] == mask.tolist()
        for t in [data["preview"], *data["runs"]]:
            assert t == t[::-1]
            assert np.array_equal(np.array(t) != Terrain.VOID, mask)
            if key in BATTLES:
                for h, mark in enumerate("".join(BATTLES[key].rows)):
                    if mark in "^+=":
                        assert t[h] == {"^": 2, "+": 1, "=": 0}[mark]
