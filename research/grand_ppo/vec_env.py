"""Vectorized persistent Node GrandEnv worker pool."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from clausewitz.grand import GrandEnv
from research.independent.orders import components
from research.independent_v2.scenarios import seat_collapse_flags
from .obs import encode_observation, encode_terrain


@dataclass
class EnvSlot:
    env: GrandEnv
    site: str = "waterloo"
    side: int = 0
    seed: int = 1
    limit: int = 108
    terrain_ch: np.ndarray | None = None
    routes: tuple[dict, np.ndarray] | None = None
    obs: dict[str, Any] | None = None
    opp_obs: dict[str, Any] | None = None


class VecGrandEnv:
    """Runs N persistent Node GrandEnv subprocesses concurrently via thread pool."""

    def __init__(self, n_envs: int, max_workers: int | None = None, *, legacy_weather: bool = False) -> None:
        self.n_envs = int(n_envs)
        self.legacy_weather = bool(legacy_weather)
        self._pool = ThreadPoolExecutor(max_workers=max_workers or min(n_envs, 16))
        self.slots = [EnvSlot(env=GrandEnv()) for _ in range(self.n_envs)]

    def __enter__(self) -> VecGrandEnv:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        for slot in self.slots:
            slot.env.close()
        self._pool.shutdown(wait=True)

    def _reset_one(self, idx: int, site: str, seed: int, side: int) -> tuple[dict, dict | None]:
        s = self.slots[idx]
        obs = s.env.reset(site=site, seed=int(seed), side=int(side))
        s.site = site
        s.side = int(side)
        s.seed = int(seed)
        s.limit = int(s.env.terrain["limit"])
        s.terrain_ch = encode_terrain(s.env.terrain["tiles"], int(obs["width"]))
        s.routes = components(s.env.terrain["tiles"], int(obs["width"]))
        s.obs = obs
        s.opp_obs = s.env.view(1 - s.side)
        enc = encode_observation(obs, s.terrain_ch, s.limit, s.site, s.routes, legacy_weather=self.legacy_weather)
        enc_opp = encode_observation(s.opp_obs, s.terrain_ch, s.limit, s.site, s.routes, legacy_weather=self.legacy_weather)
        return enc, enc_opp

    def reset_all(
        self,
        sites: list[str],
        seeds: list[int],
        sides: list[int],
    ) -> tuple[list[dict], list[dict]]:
        futs = [
            self._pool.submit(self._reset_one, i, sites[i], seeds[i], sides[i])
            for i in range(self.n_envs)
        ]
        out = [f.result() for f in futs]
        return [x[0] for x in out], [x[1] for x in out]

    def reset_one(self, idx: int, site: str, seed: int, side: int) -> tuple[dict, dict]:
        return self._reset_one(idx, site, seed, side)

    def _step_one(self, idx: int, orders: Any, opponent: Any) -> dict[str, Any]:
        s = self.slots[idx]
        obs, reward, done = s.env.step(orders, opponent=opponent)
        s.obs = obs
        s.opp_obs = s.env.view(1 - s.side)
        info: dict[str, Any] = {}
        if done:
            res = obs["strategy"]["result"]["sides"]
            own_score = float(res[s.side]["score"])
            opp_score = float(res[1 - s.side]["score"])
            lost_org, own_broken = seat_collapse_flags(obs, s.side)
            info = dict(
                site=s.site,
                side=s.side,
                seed=s.seed,
                reward=float(reward),
                margin=own_score - opp_score,
                own_score=own_score,
                opp_score=opp_score,
                collapsed=lost_org,
                own_army_broken=own_broken,
                standing=bool(res[s.side]["standing"]),
                turns=int(obs["turn"]),
            )
            return dict(enc=None, enc_opp=None, reward=float(reward), done=True, info=info)
        enc = encode_observation(obs, s.terrain_ch, s.limit, s.site, s.routes, legacy_weather=self.legacy_weather)
        enc_opp = encode_observation(s.opp_obs, s.terrain_ch, s.limit, s.site, s.routes, legacy_weather=self.legacy_weather)
        return dict(enc=enc, enc_opp=enc_opp, reward=float(reward), done=False, info=info)

    def step(self, orders_list: list[Any], opponents_list: list[Any]) -> list[dict[str, Any]]:
        futs = [
            self._pool.submit(self._step_one, i, orders_list[i], opponents_list[i])
            for i in range(self.n_envs)
        ]
        return [f.result() for f in futs]
