"""Interactive Digital Kriegsspiel Arena server: Human vs. AI and AI vs. AI live matches.

Launch locally:
    .venv/bin/python -m clausewitz.server --port 8767

Open http://127.0.0.1:8767/ for Clausewitz II or /arena.html for the research arena.
"""

from __future__ import annotations

import argparse
import json
import threading
import uuid
from copy import copy
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import numpy as np
import torch

from clausewitz.benchmark import METHOD_LABELS
from clausewitz.compare import paired_runs, position, scenario
from clausewitz.doctrine import THEATER_ORDER, UNIT_CODES, UnitType, get_doctrine
from clausewitz.game import HOLD, N_ACTIONS, WargameEnv
from clausewitz.hexgrid import DISTANCE
from clausewitz.maps import ALL_SITES, BOARD_SHAPES, DEFAULT_BOARD_SHAPE
from clausewitz.opponents import RandomBot, TacticalBot
from clausewitz.replay import PolicyAgent

AgentFactory = Callable[[int, bool], object | None]


@dataclass
class AgentSpec:
    agent_id: str
    label: str
    kind: str  # "human" | "heuristic" | "checkpoint" | "llm"
    factory: AgentFactory


class AgentRegistry:
    """Registry of playable commanders (Human, bots, trained RL checkpoints, and MLX LLMs)."""

    def __init__(
        self,
        checkpoints_dir: Path = Path("results/checkpoints"),
        llm_adapters_dir: Path = Path("results/llm/adapters"),
    ) -> None:
        self.checkpoints_dir = checkpoints_dir
        self.llm_adapters_dir = llm_adapters_dir
        self._custom: dict[str, AgentSpec] = {}
        self._ckpt_cache: dict[tuple[Path, bool], PolicyAgent] = {}
        self._llm_cache: dict[tuple[str, str | None], object] = {}
        self._lock = threading.Lock()

    def register(self, spec: AgentSpec) -> None:
        """Register an external commander (e.g., an MLX Qwen3/Qwen3.5 RL agent)."""
        self._custom[spec.agent_id] = spec

    def register_mlx_staff(
        self,
        model_id: str,
        adapter_path: Path | None = None,
        corps_checkpoint: Path | None = None,
        label: str | None = None,
    ) -> None:
        """Register an MLX open-weight General Staff commander (lazy-loaded on first match)."""
        from clausewitz.llm.commander import HierarchicalStaffAgent, MLXStaffBackend

        tag = Path(adapter_path).name if adapter_path else Path(model_id).name
        agent_id = f"llm:{tag}"
        disp = label or (f"🧠 LLM Staff: {Path(model_id).name}" + (f" ({adapter_path.name})" if adapter_path else ""))
        ckpt = corps_checkpoint
        if ckpt is None:
            champ_ckpt = self.checkpoints_dir / "champion_ppo_seed42.pt"
            default_ckpt = self.checkpoints_dir / "doctrine_conditioned_ppo_seed42.pt"
            ckpt = champ_ckpt if champ_ckpt.exists() else (default_ckpt if default_ckpt.exists() else None)

        def _factory(seed: int, det: bool) -> object:
            key = (model_id, str(adapter_path) if adapter_path else None)
            with self._lock:
                backend = self._llm_cache.get(key)
                if backend is None:
                    backend = MLXStaffBackend(model_id=model_id, adapter_path=adapter_path)
                    self._llm_cache[key] = backend
            return HierarchicalStaffAgent(
                backend=backend,
                corps_checkpoint=ckpt,
                deterministic_corps=det,
                seed=seed,
            )

        self.register(AgentSpec(agent_id=agent_id, label=disp, kind="llm", factory=_factory))

    def register_mlx_vlm_staff(
        self,
        model_id: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
        corps_checkpoint: Path | None = None,
        label: str | None = None,
    ) -> None:
        """Register an MLX Vision-Language General Staff commander (renders hex map PNG each turn)."""
        from clausewitz.llm.vision import MLXVLMStaffBackend, VisionStaffAgent

        tag = Path(model_id).name
        agent_id = f"vlm:{tag}"
        disp = label or f"👁 VLM Staff (Vision): {tag}"
        ckpt = corps_checkpoint
        if ckpt is None:
            champ_ckpt = self.checkpoints_dir / "champion_ppo_seed42.pt"
            default_ckpt = self.checkpoints_dir / "doctrine_conditioned_ppo_seed42.pt"
            ckpt = champ_ckpt if champ_ckpt.exists() else (default_ckpt if default_ckpt.exists() else None)

        def _factory(seed: int, det: bool) -> object:
            key = (model_id, "vision")
            with self._lock:
                backend = self._llm_cache.get(key)
                if backend is None:
                    backend = MLXVLMStaffBackend(model_id=model_id, use_vision=True)
                    self._llm_cache[key] = backend
            return VisionStaffAgent(
                backend=backend,
                corps_checkpoint=ckpt,
                deterministic_corps=det,
                use_vision=True,
                seed=seed,
            )

        self.register(AgentSpec(agent_id=agent_id, label=disp, kind="llm", factory=_factory))

    def _load_checkpoint(self, path: Path, deterministic: bool, seed: int | None = None) -> PolicyAgent:
        key = (path.resolve(), bool(deterministic))
        with self._lock:
            agent = self._ckpt_cache.get(key)
            if agent is None:
                device = torch.device("cpu")  # single-step live inference is ~2ms on CPU
                agent = PolicyAgent(path, device=device, deterministic=deterministic)
                self._ckpt_cache[key] = agent
            # Share the read-only network, but keep last_telemetry and RNG local to each seat.
            cloned = copy(agent)
            if seed is not None:
                gen = torch.Generator()
                gen.manual_seed(int(seed))
                cloned.generator = gen
            else:
                cloned.generator = None
            return cloned

    def _discover_checkpoints(self) -> list[AgentSpec]:
        specs: list[AgentSpec] = []
        if not self.checkpoints_dir.exists():
            return specs
        icon_for_method = {
            "naive_ppo": "🌱",
            "replay_ppo": "🔁",
            "ewc_kl_ppo": "⚓",
            "cbp_ppo": "🧬",
            "doctrine_conditioned_ppo": "🎛",
        }
        for path in sorted(self.checkpoints_dir.glob("*.pt")):
            stem = path.stem
            # Pretty label: e.g. doctrine_conditioned_ppo_seed42 -> 🎛 Doctrine-FiLM PPO (seed42)
            label = stem
            if stem.startswith("champion_ppo"):
                suffix = stem[len("champion_ppo"):].lstrip("_")
                label = f"🏆 Champion PPO ({suffix})" if suffix else "🏆 Champion PPO"
            elif stem.startswith("doctrine_conditioned_ppo_league"):
                suffix = stem[len("doctrine_conditioned_ppo_league"):].lstrip("_")
                label = f"🏟 Doctrine-FiLM PPO League ({suffix})" if suffix else "🏟 Doctrine-FiLM PPO League"
            elif stem.startswith("doctrine_conditioned_ppo_10sites"):
                suffix = stem[len("doctrine_conditioned_ppo_10sites"):].lstrip("_")
                label = f"🗺 Doctrine-FiLM PPO 10-Sites ({suffix})" if suffix else "🗺 Doctrine-FiLM PPO 10-Sites"
            else:
                for method_key, pretty in METHOD_LABELS.items():
                    if stem.startswith(method_key):
                        suffix = stem[len(method_key):].lstrip("_")
                        ico = icon_for_method.get(method_key, "🤖")
                        label = f"{ico} {pretty} ({suffix})" if suffix else f"{ico} {pretty}"
                        break
            agent_id = f"ckpt:{stem}"

            def _make(p: Path) -> AgentFactory:
                return lambda seed, det: self._load_checkpoint(p, deterministic=det, seed=seed)

            specs.append(AgentSpec(agent_id=agent_id, label=label, kind="checkpoint", factory=_make(path)))
        return specs

    def all_specs(self) -> list[AgentSpec]:
        builtins = [
            AgentSpec("human", "👤 Human Commander", "human", lambda _seed, _det: None),
            AgentSpec(
                "tactical",
                "🧭 TacticalBot (Heuristic)",
                "heuristic",
                lambda seed, _det: TacticalBot(aggression=1.0, noise=0.10, seed=seed),
            ),
            AgentSpec(
                "random",
                "🎲 RandomBot",
                "heuristic",
                lambda seed, _det: RandomBot(seed=seed),
            ),
        ]
        ckpts = self._discover_checkpoints()
        custom = list(self._custom.values())
        return builtins + ckpts + custom

    def get(self, agent_id: str) -> AgentSpec:
        for spec in self.all_specs():
            if spec.agent_id == agent_id:
                return spec
        raise KeyError(f"Unknown agent_id {agent_id!r}")


@dataclass
class LiveMatch:
    game_id: str
    env: WargameEnv
    p0_id: str
    p1_id: str
    p0_label: str
    p1_label: str
    agents: list[object | None]  # [agent0_or_None_for_human, agent1_or_None_for_human]
    lock: threading.Lock = field(default_factory=threading.Lock)
    series: list[dict] = field(default_factory=list)
    policy_telemetry: list[dict | None] = field(default_factory=lambda: [None, None])


def _snapshot_series_point(env: WargameEnv) -> dict:
    return {
        "turn": int(env.turn),
        "decisions": int(env.n_decisions),
        "score0": round(float(env.score(0)), 4),
        "score1": round(float(env.score(1)), 4),
        "pot0": round(float(env.potential(0)), 4),
        "hp0": round(float(env.hp_fraction(0)), 4),
        "hp1": round(float(env.hp_fraction(1)), 4),
        "mor0": round(float(env.mean_morale(0)), 4),
        "mor1": round(float(env.mean_morale(1)), 4),
        "nodes0": round(float(env.node_share(0)), 4),
        "nodes1": round(float(env.node_share(1)), 4),
    }


def load_research_summary(results_dir: Path = Path("results")) -> dict:
    """Load real experimental benchmark summaries from ``results/`` for the Arena Research Lab."""
    out: dict = {
        "elo_leaderboard": None,
        "neural_cl": None,
        "llm_1_7b": [],
        "llm_4b": [],
        "vlm_cl": [],
        "vision_ablation": None,
        "multishape": None,
    }

    elo_path = results_dir / "elo_leaderboard.json"
    if elo_path.exists():
        try:
            out["elo_leaderboard"] = json.loads(elo_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    bench_path = results_dir / "benchmark_summary.json"
    if bench_path.exists():
        try:
            raw = json.loads(bench_path.read_text(encoding="utf-8"))
            methods = []
            for key, m in raw.get("methods", {}).items():
                cl = m.get("cl_metrics", {})
                wm = m.get("win_matrix_mean", [])
                final_row = wm[-1] if wm else []
                methods.append({
                    "key": key,
                    "label": m.get("label", key),
                    "n_seeds": int(m.get("n_seeds", 1)),
                    "final_wr": round(float(cl.get("final_avg_win_rate", {}).get("mean", 0.0) if isinstance(cl.get("final_avg_win_rate"), dict) else cl.get("final_avg_win_rate", 0.0)), 4),
                    "final_wr_std": round(float(cl.get("final_avg_win_rate", {}).get("std", 0.0) if isinstance(cl.get("final_avg_win_rate"), dict) else 0.0), 4),
                    "forgetting": round(float(cl.get("mean_forgetting", {}).get("mean", 0.0) if isinstance(cl.get("mean_forgetting"), dict) else cl.get("mean_forgetting", 0.0)), 4),
                    "bwt": round(float(cl.get("backward_transfer", {}).get("mean", 0.0) if isinstance(cl.get("backward_transfer"), dict) else cl.get("backward_transfer", 0.0)), 4),
                    "final_row": [round(float(x), 3) for x in final_row],
                })
            methods.sort(key=lambda x: x["final_wr"], reverse=True)
            out["neural_cl"] = {"theaters": raw.get("theaters", list(THEATER_ORDER)), "methods": methods}
        except Exception:
            pass

    for subdir, bucket in (("llm", "llm_1_7b"), ("llm_4b", "llm_4b")):
        d = results_dir / subdir
        if not d.exists():
            continue
        rows = []
        for p in sorted(d.glob("llm_run_*.json")):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                cl = raw.get("cl_metrics", {})
                wm = raw.get("win_matrix", [])
                rows.append({
                    "model_id": raw.get("model_id", ""),
                    "method": raw.get("method", p.stem),
                    "final_wr": round(float(cl.get("final_avg_win_rate", 0.0)), 4),
                    "forgetting": round(float(cl.get("mean_forgetting", 0.0)), 4),
                    "bwt": round(float(cl.get("backward_transfer", 0.0)), 4),
                    "final_row": [round(float(x), 3) for x in (wm[-1] if wm else [])],
                    "elapsed_sec": round(float(raw.get("elapsed_sec", 0.0)), 1),
                })
            except Exception:
                continue
        rows.sort(key=lambda x: x["final_wr"], reverse=True)
        out[bucket] = rows

    vlm_cl_dir = results_dir / "vlm_cl"
    if vlm_cl_dir.exists():
        vrows = []
        for p in sorted(vlm_cl_dir.glob("vlm_cl_*.json")):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                cl = raw.get("cl_metrics", {})
                zs = raw.get("untrained_win_rates", [])
                vrows.append({
                    "mode": raw.get("mode", "vision"),
                    "method": raw.get("method", ""),
                    "zero_shot_wr": round(float(np.mean(zs)), 4) if zs else 0.0,
                    "final_wr": round(float(cl.get("final_avg_win_rate", 0.0)), 4),
                    "forgetting": round(float(cl.get("mean_forgetting", 0.0)), 4),
                    "bwt": round(float(cl.get("backward_transfer", 0.0)), 4),
                    "fwt": round(float(cl.get("forward_transfer", 0.0)), 4),
                })
            except Exception:
                continue
        out["vlm_cl"] = vrows

    for vpath in (
        results_dir / "vision_ablation_6sites" / "vision_ablation.json",
        results_dir / "vision_ablation" / "vision_ablation.json",
    ):
        if vpath.exists():
            try:
                raw = json.loads(vpath.read_text(encoding="utf-8"))
                modes = raw.get("modes", {})
                text_m = modes.get("text_only", {})
                vis_m = modes.get("vision_plus_text", {})
                per_site = []
                for site in raw.get("sites", []):
                    t_s = text_m.get("per_site", {}).get(site, {})
                    v_s = vis_m.get("per_site", {}).get(site, {})
                    per_site.append({
                        "site": site,
                        "text_wr": round(float(t_s.get("win_rate", 0.0)), 3),
                        "vision_wr": round(float(v_s.get("win_rate", 0.0)), 3),
                    })
                out["vision_ablation"] = {
                    "model_id": raw.get("model_id", ""),
                    "theater": raw.get("theater", ""),
                    "n_sites": len(raw.get("sites", [])),
                    "text_wr": round(float(text_m.get("mean_win_rate", 0.0)), 4),
                    "vision_wr": round(float(vis_m.get("mean_win_rate", 0.0)), 4),
                    "delta_wr": round(float(vis_m.get("mean_win_rate", 0.0) - text_m.get("mean_win_rate", 0.0)), 4),
                    "per_site": per_site,
                }
                break
            except Exception:
                pass

    mpath = results_dir / "multishape" / "spatial_generalization_10sites.json"
    if mpath.exists():
        try:
            raw = json.loads(mpath.read_text(encoding="utf-8"))
            out["multishape"] = {
                "single_mean": round(float(raw.get("single_mean", 0.0)), 4),
                "multi_mean": round(float(raw.get("multi_mean", 0.0)), 4),
                "sites": raw.get("sites", []),
            }
        except Exception:
            pass

    return out


class ArenaManager:
    """In-memory manager for concurrent live Kriegsspiel matches."""

    def __init__(self, registry: AgentRegistry | None = None) -> None:
        self.registry = registry or AgentRegistry()
        self._games: dict[str, LiveMatch] = {}
        self._lock = threading.Lock()
        self._comparison = threading.Lock()

    def compare(self, body: dict) -> dict:
        """Only registry checkpoints are eligible. Never step or sample a live seat."""
        specs = [self.registry.get(str(body.get(key, ""))) for key in ("a", "b")]
        if any(spec.kind != "checkpoint" for spec in specs):
            raise ValueError("Select two trained checkpoints.")
        if not self._comparison.acquire(blocking=False):
            raise ValueError("A comparison is running. Try again in a few seconds.")
        try:
            agents = tuple(spec.factory(0, True) for spec in specs)
            labels = [spec.agent_id.removeprefix("ckpt:") for spec in specs]
            if body.get("game"):
                match = self._get_match(str(body["game"]))
                with match.lock:
                    env = match.env
                    if env.done or env.n_decisions != body.get("decision"):
                        raise ValueError("This match has advanced. Pause it and reopen Compare.")
                    return {**scenario(env), "labels": labels, "frozen": position(env, agents)}
            theater, site = body.get("theater"), body.get("site")
            seed = body.get("seed")
            if theater not in THEATER_ORDER or site not in BOARD_SHAPES:
                raise ValueError("Select a theater and site.")
            if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
                raise ValueError("Use an integer seed from 0 to 4294967295.")
            return {**paired_runs(agents, theater, site, seed), "labels": labels}
        finally:
            self._comparison.release()

    def list_meta(self) -> dict:
        theaters = []
        for key in THEATER_ORDER:
            d = get_doctrine(key)
            theaters.append({
                "key": d.key,
                "name": d.name,
                "description": d.description,
                "friction_prob": d.friction_prob,
                "culmination_dist": d.culmination_dist,
                "max_turns": d.max_turns,
            })
        agents = [
            {"id": s.agent_id, "label": s.label, "kind": s.kind}
            for s in self.registry.all_specs()
        ]
        board_shapes = [
            {
                "key": BOARD_SHAPES[k].key,
                "name": BOARD_SHAPES[k].name,
                "description": BOARD_SHAPES[k].description,
                "obstacle_kind": BOARD_SHAPES[k].obstacle_kind,
            }
            for k in ALL_SITES
        ]
        return {"theaters": theaters, "board_shapes": board_shapes, "agents": agents}

    def create_game(
        self,
        theater: str = "schwerpunkt",
        p0_agent: str = "human",
        p1_agent: str = "tactical",
        seed: int | None = None,
        deterministic: bool = False,
        board_shape: str = DEFAULT_BOARD_SHAPE,
    ) -> dict:
        if theater not in THEATER_ORDER:
            raise ValueError(f"Unknown theater {theater!r}; expected one of {THEATER_ORDER}")
        if board_shape not in ("random", "random_all") and board_shape not in BOARD_SHAPES:
            raise ValueError(f"Unknown board_shape {board_shape!r}; expected one of {ALL_SITES}")
        spec0 = self.registry.get(p0_agent)
        spec1 = self.registry.get(p1_agent)
        match_seed = int(seed) if seed is not None else int(np.random.default_rng().integers(1, 100000))

        env = WargameEnv(doctrine=theater, seed=match_seed, record_history=True, board_shape=board_shape)
        a0 = spec0.factory(match_seed + 101, deterministic)
        a1 = spec1.factory(match_seed + 202, deterministic)

        game_id = uuid.uuid4().hex[:10]
        match = LiveMatch(
            game_id=game_id,
            env=env,
            p0_id=spec0.agent_id,
            p1_id=spec1.agent_id,
            p0_label=spec0.label,
            p1_label=spec1.label,
            agents=[a0, a1],
            series=[_snapshot_series_point(env)],
        )
        with self._lock:
            # Cap stored live matches to prevent unbounded memory growth
            if len(self._games) >= 64:
                oldest = next(iter(self._games))
                del self._games[oldest]
            self._games[game_id] = match
        return {"game_id": game_id, "seed": match_seed, "state": self._serialize(match)}

    def _get_match(self, game_id: str) -> LiveMatch:
        with self._lock:
            match = self._games.get(game_id)
        if match is None:
            raise KeyError(f"Unknown game_id {game_id!r}")
        return match

    def get_state(self, game_id: str) -> dict:
        match = self._get_match(game_id)
        with match.lock:
            return self._serialize(match)

    def submit_human_action(self, game_id: str, action: int) -> dict:
        match = self._get_match(game_id)
        with match.lock:
            env = match.env
            if env.done:
                raise ValueError("Match is already finished")
            if match.agents[env.current_player] is not None:
                raise ValueError("It is currently an AI commander's turn")
            act = int(action)
            if not (0 <= act < N_ACTIONS):
                raise ValueError(f"Action {act} out of range [0, {N_ACTIONS - 1}]")
            mask = env.action_mask()
            if not mask[act]:
                raise ValueError(f"Action {act} is not legal for the active unit")
            env.step(act)
            self._record_series(match)
            return self._serialize(match)

    def _record_series(self, match: LiveMatch) -> None:
        pt = _snapshot_series_point(match.env)
        if not match.series or match.series[-1]["turn"] != pt["turn"] or match.env.done:
            match.series.append(pt)
        else:
            match.series[-1] = pt

    def step_ai(self, game_id: str, steps: int = 1, until_human: bool = False) -> dict:
        match = self._get_match(game_id)
        max_steps = 256 if until_human else max(1, min(int(steps), 64))
        with match.lock:
            env = match.env
            executed = 0
            while not env.done and executed < max_steps:
                side = int(env.current_player)
                agent = match.agents[side]
                if agent is None:
                    break
                act = int(agent.act(env))
                tel = getattr(agent, "last_telemetry", None)
                if tel is not None:
                    match.policy_telemetry[side] = dict(tel)
                env.step(act)
                self._record_series(match)
                executed += 1
            state = self._serialize(match)
            state["steps_executed"] = executed
            return state

    def _serialize(self, match: LiveMatch) -> dict:
        env = match.env
        active = env.active_unit() if not env.done else None
        move_mask, atk_mask = env.legal_masks() if not env.done else (
            np.zeros(144, dtype=bool),
            np.zeros(144, dtype=bool),
        )
        legal_moves = [int(h) for h in np.flatnonzero(move_mask)]
        legal_attacks = []
        if active is not None:
            for h in np.flatnonzero(atk_mask):
                h_int = int(h)
                target = env.unit_at(h_int)
                if target is None:
                    continue
                dmg = env.expected_damage(active, target)
                spotted = True
                if active.utype == UnitType.ARTILLERY and DISTANCE[active.pos, target.pos] >= 3:
                    spotted = env._has_forward_observer(target.pos, active.owner)
                legal_attacks.append({
                    "hex": h_int,
                    "target_uid": target.uid,
                    "target_type": UNIT_CODES[target.utype],
                    "expected_damage": round(float(dmg), 2),
                    "flanked": bool(env.is_flanked(target)),
                    "target_shaken": bool(target.is_shaken),
                    "target_square": bool(target.in_square),
                    "spotted": bool(spotted),
                })

        shape_spec = BOARD_SHAPES.get(env.layout.board_shape, BOARD_SHAPES[DEFAULT_BOARD_SHAPE])
        awaiting_human = (not env.done) and (match.agents[env.current_player] is None)
        hq_contested_by: list[int | None] = [None, None]
        for side_idx in (0, 1):
            occ_u = env.unit_at(env.layout.hq[side_idx])
            if occ_u is not None and occ_u.owner != side_idx:
                hq_contested_by[side_idx] = int(occ_u.owner)

        latest_staff: list[dict | None] = [None, None]
        staff_history: list[dict] = []
        friction_events = 0
        for ev in env.history:
            etype = ev.get("type")
            if etype == "staff_order":
                staff_history.append(ev)
                pl = int(ev.get("player", 0))
                if 0 <= pl <= 1:
                    latest_staff[pl] = ev
            elif etype == "move" and ev.get("friction"):
                friction_events += 1

        cfg = env.doctrine
        playable = int(np.sum(env.terrain != 4)) or 1
        vis0_arr = env.visibility_map(0)
        vis1_arr = env.visibility_map(1)
        vis_units0 = [int(uid) for uid in np.flatnonzero(env.visible_units(0))]
        vis_units1 = [int(uid) for uid in np.flatnonzero(env.visible_units(1))]
        vis_pct0 = round(float(np.sum(vis0_arr)) / playable, 3)
        vis_pct1 = round(float(np.sum(vis1_arr)) / playable, 3)

        return {
            "game_id": match.game_id,
            "theater": cfg.key,
            "name": cfg.name,
            "description": cfg.description,
            "board_shape": shape_spec.key,
            "board_shape_name": shape_spec.name,
            "obstacle_kind": shape_spec.obstacle_kind,
            "friction_prob": cfg.friction_prob,
            "culmination_dist": cfg.culmination_dist,
            "max_turns": cfg.max_turns,
            "doctrine_params": {
                "cover_defense": cfg.cover_defense,
                "ridge_defense": cfg.ridge_defense,
                "cavalry_cover_attack_mult": cfg.cavalry_cover_attack_mult,
                "cavalry_cover_move_cost": cfg.cavalry_cover_move_cost,
                "square_vs_cavalry_def": cfg.square_vs_cavalry_def,
                "square_vs_artillery_vuln": cfg.square_vs_artillery_vuln,
                "square_vs_tirailleur_vuln": cfg.square_vs_tirailleur_vuln,
                "tirailleur_cover_bonus": cfg.tirailleur_cover_bonus,
                "flank_attack_mult": cfg.flank_attack_mult,
                "pursuit_shaken_mult": cfg.pursuit_shaken_mult,
                "morale_shock_mult": cfg.morale_shock_mult,
                "friction_prob": cfg.friction_prob,
                "culmination_dist": cfg.culmination_dist,
                "supply_range": cfg.supply_range,
                "out_of_supply_attrition": cfg.out_of_supply_attrition,
                "out_of_supply_attack_mult": cfg.out_of_supply_attack_mult,
                "artillery_range": cfg.artillery_range,
                "artillery_attack": cfg.artillery_attack,
                "hussar_vision": cfg.hussar_vision,
                "hussar_move": cfg.hussar_move,
            },
            "p0_id": match.p0_id,
            "p1_id": match.p1_id,
            "p0_label": match.p0_label,
            "p1_label": match.p1_label,
            "turn": env.turn,
            "current_player": env.current_player,
            "awaiting_human": awaiting_human,
            "done": env.done,
            "winner": env.winner,
            "end_reason": env.end_reason,
            "hq_contested_by": hq_contested_by,
            "latest_staff": latest_staff,
            "event_seq": len(env.history),
            "terrain": env.terrain.tolist(),
            "hq": list(env.layout.hq),
            "supply_nodes": list(env.layout.supply_nodes),
            "depot_owner": env.depot_owner.tolist(),
            "vis0": vis0_arr.astype(int).tolist(),
            "vis1": vis1_arr.astype(int).tolist(),
            "vis_units0": vis_units0,
            "vis_units1": vis_units1,
            "sup0": (env.supply_dist[0] >= 0).astype(int).tolist(),
            "sup1": (env.supply_dist[1] >= 0).astype(int).tolist(),
            "sup_dist0": env.supply_dist[0].astype(int).tolist(),
            "sup_dist1": env.supply_dist[1].astype(int).tolist(),
            "hp0": round(env.hp_fraction(0), 4),
            "hp1": round(env.hp_fraction(1), 4),
            "morale0": round(env.mean_morale(0), 4),
            "morale1": round(env.mean_morale(1), 4),
            "nodes0": round(env.node_share(0), 4),
            "nodes1": round(env.node_share(1), 4),
            "active_uid": active.uid if active is not None else None,
            "active_pos": int(active.pos) if active is not None else None,
            "active_friction": round(env.command_friction_prob(active), 3) if active is not None else 0.0,
            "hold_action": HOLD,
            "legal_moves": legal_moves,
            "legal_attacks": legal_attacks,
            "research": {
                "score0": round(float(env.score(0)), 4),
                "score1": round(float(env.score(1)), 4),
                "potential0": round(float(env.potential(0)), 4),
                "n_decisions": int(env.n_decisions),
                "friction_events": int(friction_events),
                "vis_pct0": vis_pct0,
                "vis_pct1": vis_pct1,
                "policy_telemetry": match.policy_telemetry,
                "staff_history": staff_history[-12:],
                "series": match.series[-40:],
            },
            "units": [
                {
                    "uid": u.uid,
                    "owner": u.owner,
                    "type": UNIT_CODES[u.utype],
                    "hp": round(u.hp, 2),
                    "max_hp": u.max_hp,
                    "morale": round(u.morale, 2),
                    "shaken": bool(u.is_shaken),
                    "square": bool(u.in_square),
                    "entrenched": bool(u.entrenched),
                    "pos": int(u.pos),
                    "alive": bool(u.alive),
                    "ready": bool(u.ready),
                    "in_supply": bool(u.in_supply),
                    "attack": round(float(env.stats(u.utype).attack), 1),
                    "move": int(env.stats(u.utype).move),
                    "attack_range": int(env.stats(u.utype).attack_range + (1 if u.utype == UnitType.ARTILLERY and env.terrain[u.pos] == 2 else 0)),
                    "min_range": int(env.stats(u.utype).min_range),
                    "vision": int(env.vision_range(u)),
                    "friction_prob": round(float(env.command_friction_prob(u)), 3),
                    "culmination_mult": round(float(env.culmination_factor(u)), 2),
                    "supply_dist": int(env.supply_dist[u.owner][u.pos]),
                }
                for u in env.units
            ],
            "events": env.history[-14:],
        }


def make_handler(docs_dir: Path, manager: ArenaManager) -> type[SimpleHTTPRequestHandler]:
    """Build an HTTP handler serving ``docs_dir`` plus the ``/api/*`` live Arena endpoints."""

    class ArenaHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(docs_dir), **kwargs)

        def log_message(self, format: str, *args) -> None:
            # Keep terminal output concise
            pass

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            super().end_headers()

        def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/api/meta":
                self._send_json(manager.list_meta())
                return
            if path == "/api/research":
                self._send_json(load_research_summary(manager.registry.checkpoints_dir.parent))
                return
            if path.startswith("/api/games/"):
                parts = [p for p in path.split("/") if p]
                if len(parts) == 3:
                    try:
                        self._send_json(manager.get_state(parts[2]))
                    except KeyError as exc:
                        self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                    return
            if path in ("/", "/grand") and (docs_dir / "grand.html").is_file():
                self.path = "/grand.html"
            elif path == "/arena":
                self.path = "/arena.html"
            super().do_GET()

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json()
                if path == "/api/compare":
                    self._send_json(manager.compare(body))
                    return
                if path == "/api/games":
                    res = manager.create_game(
                        theater=str(body.get("theater", "schwerpunkt")),
                        p0_agent=str(body.get("p0_agent", "human")),
                        p1_agent=str(body.get("p1_agent", "tactical")),
                        seed=body.get("seed"),
                        deterministic=bool(body.get("deterministic", False)),
                        board_shape=str(body.get("board_shape", DEFAULT_BOARD_SHAPE)),
                    )
                    self._send_json(res, HTTPStatus.CREATED)
                    return
                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "games":
                    game_id, action_verb = parts[2], parts[3]
                    if action_verb == "action":
                        if "action" not in body:
                            raise ValueError("Missing 'action' field")
                        state = manager.submit_human_action(game_id, int(body["action"]))
                        self._send_json(state)
                        return
                    if action_verb == "step":
                        state = manager.step_ai(
                            game_id,
                            steps=int(body.get("steps", 1)),
                            until_human=bool(body.get("until_human", False)),
                        )
                        self._send_json(state)
                        return
                self._send_json({"error": f"Unknown endpoint {path}"}, HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # pragma: no cover - defensive server boundary
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return ArenaHandler


def serve(
    host: str = "127.0.0.1",
    port: int = 8767,
    docs_dir: Path = Path("docs"),
    checkpoints_dir: Path = Path("results/checkpoints"),
    llm_model: str | None = None,
    llm_adapter: Path | None = None,
    vlm_model: str | None = None,
) -> None:
    registry = AgentRegistry(checkpoints_dir=checkpoints_dir)
    if llm_model:
        registry.register_mlx_staff(model_id=llm_model, adapter_path=llm_adapter)
    if vlm_model:
        registry.register_mlx_vlm_staff(model_id=vlm_model)
    manager = ArenaManager(registry=registry)
    handler = make_handler(docs_dir=docs_dir, manager=manager)

    class ArenaServer(ThreadingHTTPServer):
        # Browsers can open six asset connections at once. Python 3.12's
        # default backlog of five can drop the last script on a cold load.
        request_queue_size = max(32, ThreadingHTTPServer.request_queue_size)

    httpd = ArenaServer((host, port), handler)
    meta = manager.list_meta()
    n_ckpts = sum(1 for a in meta["agents"] if a["kind"] == "checkpoint")
    n_llms = sum(1 for a in meta["agents"] if a["kind"] == "llm")
    if (docs_dir / "grand.html").is_file():
        print(f"Clausewitz II at http://{host}:{port}/")
    print(f"clausewitz-rl Digital Kriegsspiel Arena running at http://{host}:{port}/arena.html")
    print(f"Replay Viewer: http://{host}:{port}/index.html")
    print(f"Discovered {n_ckpts} RL checkpoint(s) and {n_llms} MLX LLM Staff commander(s)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Arena server.")
    finally:
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the interactive Digital Kriegsspiel Arena server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("results/checkpoints"))
    parser.add_argument("--llm-model", default=None, help="Optional MLX model ID (e.g. mlx-community/Qwen3-1.7B-4bit)")
    parser.add_argument("--llm-adapter", type=Path, default=None, help="Optional LoRA adapter directory for --llm-model")
    parser.add_argument("--vlm-model", default=None, help="Optional MLX Vision model ID (e.g. mlx-community/Qwen3.5-4B-MLX-4bit)")
    args = parser.parse_args()
    serve(
        host=args.host,
        port=args.port,
        docs_dir=args.docs_dir,
        checkpoints_dir=args.checkpoints_dir,
        llm_model=args.llm_model,
        llm_adapter=args.llm_adapter,
        vlm_model=args.vlm_model,
    )


if __name__ == "__main__":
    main()
