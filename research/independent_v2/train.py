"""Full-trajectory multi-map PPO + GAE + Visual Ablation runner for independent v2.

Key upgrades over v1 (`research/independent/`):
  1. Persistent FP32-master AdamW (`optim.py`) with exact bias correction,
     differential group LRs, and projector warmup (no step-1 3.16x SignSGD).
  2. Spatially-grounded 2D visual pointer head (`qwen.py`) over Qwen's 12x12
     visual tokens + Value Critic & Auxiliary score-margin heads.
  3. Full-trajectory GAE across 100% of turns with per-seat advantage centering
     and per-factor clipped PPO surrogate (eliminating plan-length domination).
  4. Pure self-play + frozen own-checkpoint pool across Waterloo, Austerlitz,
     and Leipzig (zero scripted opponents or demonstrations in training).
  5. Built-in locked seat-swapped evaluation vs initial weights & external staff,
     plus matched intact / blank / shuffled board visual dependence checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from clausewitz.grand import GrandEnv
from research.independent.evaluate import bootstrap_ci, summarize_pairs
from research.independent.rollout import INIT, REVISION, save_json
from .observation import draw_v2, prompt_v2, terrain_image
from .orders import CELLS, HORIZON, MAX_CORPS, MAX_UNITS, categorical_v2, components, decode_v2
from .scenarios import DEV_EVAL_SEEDS, V2_JOINT_TRAIN_START, engine_sha256, seat_collapse_flags

SITES = ("waterloo", "austerlitz", "leipzig")


def compute_gae(rewards: list[float], values: list[float], gamma: float = 0.995, lam: float = 0.95):
    """Standard GAE over a complete episode trajectory."""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_val = 0.0 if t == T - 1 else float(values[t + 1])
        delta = float(rewards[t]) + gamma * next_val - float(values[t])
        last_gae = delta + gamma * lam * last_gae
        adv[t] = last_gae
    returns = adv + np.asarray(values, dtype=np.float32)
    return adv, returns


def choose_v2(
    backend,
    model,
    obs: dict,
    board: np.ndarray,
    limit: int,
    routes,
    seed: int,
    *,
    allow_schedule: bool = False,
    max_orders: int = 2,
    board_mode: str = "intact",
    policy_seed: int = 0,
):
    import mlx.core as mx
    from .qwen import inputs_v2

    batch = inputs_v2(backend, obs, board, limit, board_mode=board_mode, seed=seed)
    outputs = model(batch)
    mx.eval(outputs)
    logits = {k: np.asarray(v) for k, v in outputs.items() if k not in ("value", "aux_margin")}
    val = float(outputs["value"].item())
    margin_pred = float(outputs["aux_margin"].item())
    rng_key = [seed, int(obs["turn"]), int(obs["side"])] if policy_seed == 0 else [int(policy_seed), seed, int(obs["turn"]), int(obs["side"])]
    rng = np.random.default_rng(rng_key)
    factor_logps: list[float] = []
    orders, trace = decode_v2(
        obs,
        routes,
        limit,
        categorical_v2(logits, rng, factor_logps),
        allow_schedule=allow_schedule,
        max_orders=max_orders,
    )
    return dict(
        orders=orders,
        trace=trace,
        factor_logps=factor_logps,
        logp=float(sum(factor_logps)),
        factors=len(trace),
        value=val,
        margin_pred=margin_pred,
    )


def choose_control_v2(
    control: str,
    obs: dict,
    limit: int,
    routes,
    seed: int,
    *,
    allow_schedule: bool = False,
    max_orders: int = 2,
    policy_seed: int = 0,
    target_stop_rate: float = 0.05,
):
    """Cheap matched control policies sharing the exact v2 legal action decoder."""
    if control == "standing_orders":
        return dict(orders=[], trace=[], factor_logps=[], logp=0.0, factors=0, value=0.0, margin_pred=0.0)

    n = MAX_CORPS + MAX_UNITS
    logits = {
        "kind": np.zeros((1, 3), dtype=np.float32),
        "actor": np.zeros((1, n), dtype=np.float32),
        "mode": np.zeros((n, 7), dtype=np.float32),
        "date": np.zeros((n, HORIZON), dtype=np.float32),
        "target": np.zeros((n, CELLS), dtype=np.float32),
        "later": np.zeros((n, 2), dtype=np.float32),
    }
    if control == "tempo_matched_random":
        # Bias `kind` logit[0] (Stop) vs non-Stop so Stop probability matches `target_stop_rate`,
        # while keeping actor/mode/target completely uniform over legal options.
        p_stop = float(np.clip(target_stop_rate, 1e-4, 1.0 - 1e-4))
        # In decode_v2, valid kinds are [0 (Stop), 1 (Corps)] or [0, 1, 2 (Unit)].
        # Adjust Stop logit relative to the count of non-stop legal kinds so exact P(Stop) == p_stop.
        has_corps = any(not c.get("broken") for c in obs.get("corps", []))
        has_units = bool(obs.get("units"))
        n_act_kinds = int(has_corps) + int(has_units)
        if n_act_kinds > 0:
            stop_logit = math.log((p_stop * n_act_kinds) / (1.0 - p_stop))
            logits["kind"][0, 0] = stop_logit
    elif control != "uniform_factors":
        raise ValueError(f"Unknown control policy: {control!r}")

    rng_key = [seed, int(obs["turn"]), int(obs["side"])] if policy_seed == 0 else [int(policy_seed), seed, int(obs["turn"]), int(obs["side"])]
    rng = np.random.default_rng(rng_key)
    factor_logps: list[float] = []
    orders, trace = decode_v2(
        obs,
        routes,
        limit,
        categorical_v2(logits, rng, factor_logps),
        allow_schedule=allow_schedule,
        max_orders=max_orders,
    )
    return dict(
        orders=orders,
        trace=trace,
        factor_logps=factor_logps,
        logp=float(sum(factor_logps)),
        factors=len(trace),
        value=0.0,
        margin_pred=0.0,
    )


def collect_selfplay_episode(
    backend,
    model,
    site: str,
    seed: int,
    *,
    opponent_backend=None,
    opponent_model=None,
    learner_side: int | None = None,
    allow_schedule: bool = False,
    max_orders: int = 2,
):
    """Play one full self-play (or frozen-snapshot) episode and return full trajectories."""
    with GrandEnv() as env:
        a = env.reset(site=site, seed=seed)
        limit = int(env.terrain["limit"])
        board = terrain_image(env.terrain["tiles"], int(a["width"]))
        routes = components(env.terrain["tiles"], int(a["width"]))
        trajs: list[list[dict]] = [[], []]
        t0 = time.monotonic()

        while not a["done"]:
            obs_pair = (a, env.view(1))
            picks = []
            for side, obs in enumerate(obs_pair):
                use_opp = opponent_model is not None and learner_side is not None and side != learner_side
                b = opponent_backend if use_opp else backend
                m = opponent_model if use_opp else model
                pick = choose_v2(
                    b,
                    m,
                    obs,
                    board,
                    limit,
                    routes,
                    seed,
                    allow_schedule=allow_schedule,
                    max_orders=max_orders,
                )
                picks.append(pick)
                if not use_opp:
                    trajs[side].append(
                        dict(
                            obs=obs,
                            trace=pick["trace"],
                            factor_logps=pick["factor_logps"],
                            value=pick["value"],
                            orders=pick["orders"],
                            side=side,
                            turn=int(obs["turn"]),
                        )
                    )
            a, reward, done = env.step(picks[0]["orders"], opponent=picks[1]["orders"])

        scores = [float(s["score"]) for s in a["strategy"]["result"]["sides"]]
        returns = [float(reward), float(-reward)]
        elapsed = time.monotonic() - t0
        return dict(
            site=site,
            seed=seed,
            limit=limit,
            board=board,
            returns=returns,
            scores=scores,
            turns=int(a["turn"]),
            trajs=trajs,
            elapsed=elapsed,
        )


def _ppo_decision_loss(model, batch, trace, old_lps, adv, ret_target, margin_target, clip_eps, vf_coef, aux_coef, ent_coef):
    import mlx.core as mx
    import mlx.nn as nn

    outputs = model(batch)
    pg_terms = []
    ent_terms = []
    ratio_vals = []
    for p, old_lp in zip(trace, old_lps, strict=True):
        valid_idx = mx.array(p.valid)
        logits = outputs[p.head][p.actor, valid_idx]
        lps = nn.log_softmax(logits)
        new_lp = lps[p.choice]
        diff = mx.clip(new_lp - mx.array(old_lp, dtype=mx.float32), -10.0, 10.0)
        ratio = mx.exp(diff)
        s1 = ratio * adv
        s2 = mx.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        pg_terms.append(-mx.minimum(s1, s2))
        probs = mx.exp(lps)
        ent = -mx.sum(probs * lps) / math.log(max(len(p.valid), 2))
        ent_terms.append(ent)
        ratio_vals.append(ratio)

    # Mean across factors -> equal weight for 1-factor Stop vs multi-order plans!
    pg_loss = sum(pg_terms) / len(pg_terms)
    mean_ent = sum(ent_terms) / len(ent_terms)
    mean_ratio = sum(ratio_vals) / len(ratio_vals)

    v_err = outputs["value"] - ret_target
    vf_loss = v_err * v_err
    m_err = outputs["aux_margin"] - margin_target
    aux_loss = mx.where(mx.abs(m_err) < 1.0, 0.5 * m_err * m_err, mx.abs(m_err) - 0.5)

    total = pg_loss + vf_coef * vf_loss + aux_coef * aux_loss - ent_coef * mean_ent
    return total, (pg_loss, vf_loss, aux_loss, mean_ent, mean_ratio)


def _prior_kl_loss(model, batch, trace, ref_probs):
    """Exact forward KL(p_ref || q_new) averaged across decision factors on cached prior-map states."""
    import mlx.core as mx
    import mlx.nn as nn

    outputs = model(batch)
    kl_terms = []
    for p, p_ref_np in zip(trace, ref_probs, strict=True):
        valid_idx = mx.array(p.valid)
        logits = outputs[p.head][p.actor, valid_idx].astype(mx.float32)
        log_q = nn.log_softmax(logits)
        p_ref = mx.array(p_ref_np, dtype=mx.float32)
        log_p = mx.log(mx.maximum(p_ref, 1e-8))
        kl = mx.sum(mx.where(p_ref > 1e-8, p_ref * (log_p - log_q), 0.0))
        kl_terms.append(kl)
    return sum(kl_terms) / max(len(kl_terms), 1)


def paired_difference_summary(eval_a: dict, eval_b: dict) -> dict:
    """Compute matched (site, seed) paired differences (eval_a - eval_b) on exact seed intersection."""
    shared_sites = [s for s in SITES if s in eval_a["by_site"] and s in eval_b["by_site"]]
    seed_diffs: dict[int, list[float]] = {}
    margin_seed_diffs: dict[int, list[float]] = {}
    by_site: dict[str, dict] = {}
    all_score_diffs: list[float] = []
    all_margin_diffs: list[float] = []

    seeds_a = list(eval_a.get("seeds", []))
    seeds_b = list(eval_b.get("seeds", []))
    shared_seeds = [s for s in seeds_a if s in seeds_b]

    for site in shared_sites:
        idx_a = {sd: i for i, sd in enumerate(seeds_a)}
        idx_b = {sd: i for i, sd in enumerate(seeds_b)}
        sc_a = eval_a["by_site"][site]["per_seed_scores"]
        sc_b = eval_b["by_site"][site]["per_seed_scores"]
        mg_a = eval_a["by_site"][site].get("per_seed_margins")
        mg_b = eval_b["by_site"][site].get("per_seed_margins")
        s_diffs = []
        m_diffs = []
        for sd in shared_seeds:
            da = float(sc_a[idx_a[sd]]) - float(sc_b[idx_b[sd]])
            s_diffs.append(da)
            all_score_diffs.append(da)
            seed_diffs.setdefault(sd, []).append(da)
            if mg_a is not None and mg_b is not None:
                dm = float(mg_a[idx_a[sd]]) - float(mg_b[idx_b[sd]])
                m_diffs.append(dm)
                all_margin_diffs.append(dm)
                margin_seed_diffs.setdefault(sd, []).append(dm)
        by_site[site] = dict(
            shared_seeds=shared_seeds,
            mean_score_diff=round(float(np.mean(s_diffs)), 4) if s_diffs else 0.0,
            mean_margin_diff=round(float(np.mean(m_diffs)), 3) if m_diffs else None,
        )

    # Cluster bootstrap over shared game seeds (each seed averages across all shared maps)
    clustered_scores = [float(np.mean(seed_diffs[sd])) for sd in shared_seeds]
    clustered_margins = [float(np.mean(margin_seed_diffs[sd])) for sd in shared_seeds if sd in margin_seed_diffs]
    return dict(
        shared_sites=shared_sites,
        shared_seeds=shared_seeds,
        mean_score_diff=round(float(np.mean(all_score_diffs)), 4) if all_score_diffs else 0.0,
        score_diff_ci95_seed_clustered=[round(float(x), 4) for x in bootstrap_ci(clustered_scores)] if clustered_scores else None,
        mean_margin_diff=round(float(np.mean(all_margin_diffs)), 3) if all_margin_diffs else None,
        margin_diff_ci95_seed_clustered=[round(float(x), 3) for x in bootstrap_ci(clustered_margins)] if clustered_margins else None,
        ci_conditional_on_checkpoint=True,
        by_site=by_site,
    )


def evaluate_v2(
    backend_c,
    model_c,
    backend_b,
    model_b,
    sites: tuple[str, ...],
    seeds: list[int],
    *,
    allow_schedule: bool = False,
    max_orders: int = 2,
    board_mode: str = "intact",
    vs_staff: bool = False,
    challenger_control: str | None = None,
    baseline_control: str | None = None,
    target_stop_rate: float = 0.05,
    policy_seed: int = 0,
    baseline_policy_seed: int = 0,
):
    """Unified locked seat-swapped evaluation across sites/seeds with full per-game provenance."""
    if model_c is not None:
        model_c.eval()
    if model_b is not None:
        model_b.eval()

    by_site = {}
    all_pair_scores = []
    all_pair_margins = []
    seed_cluster_scores: dict[int, list[float]] = {int(sd): [] for sd in seeds}
    seed_cluster_margins: dict[int, list[float]] = {int(sd): [] for sd in seeds}
    per_game_records: list[dict] = []

    def _pick_challenger(obs, board, limit, routes, seed):
        if challenger_control is not None:
            return choose_control_v2(
                challenger_control, obs, limit, routes, seed,
                allow_schedule=allow_schedule, max_orders=max_orders,
                policy_seed=policy_seed, target_stop_rate=target_stop_rate,
            )
        return choose_v2(
            backend_c, model_c, obs, board, limit, routes, seed,
            allow_schedule=allow_schedule, max_orders=max_orders,
            board_mode=board_mode, policy_seed=policy_seed,
        )

    def _pick_baseline(obs, board, limit, routes, seed):
        if vs_staff:
            return "staff", None
        if baseline_control is not None:
            p = choose_control_v2(
                baseline_control, obs, limit, routes, seed,
                allow_schedule=allow_schedule, max_orders=max_orders,
                policy_seed=baseline_policy_seed, target_stop_rate=target_stop_rate,
            )
            return p["orders"], p
        p = choose_v2(
            backend_b, model_b, obs, board, limit, routes, seed,
            allow_schedule=allow_schedule, max_orders=max_orders,
            board_mode="intact", policy_seed=baseline_policy_seed,
        )
        return p["orders"], p

    for site in sites:
        site_pairs = []
        site_margins = []
        for seed in seeds:
            rec = dict(seed=int(seed))
            for leg, ch_side in (("challenger_as_0", 0), ("challenger_as_1", 1)):
                with GrandEnv() as env:
                    a = env.reset(site=site, seed=int(seed))
                    limit = int(env.terrain["limit"])
                    board = terrain_image(env.terrain["tiles"], int(a["width"]))
                    routes = components(env.terrain["tiles"], int(a["width"]))
                    turns_log = []
                    while not a["done"]:
                        obs0, obs1 = a, env.view(1)
                        if ch_side == 0:
                            p0 = _pick_challenger(obs0, board, limit, routes, int(seed))
                            o0 = p0["orders"]
                            o1, p1 = _pick_baseline(obs1, board, limit, routes, int(seed))
                        else:
                            o0, p0 = _pick_baseline(obs0, board, limit, routes, int(seed))
                            p1 = _pick_challenger(obs1, board, limit, routes, int(seed))
                            o1 = p1["orders"]
                        a, reward, done = env.step(o0, opponent=o1)
                        # Always record actual orders issued by the engine (including delegated staff plans!)
                        issued0, issued1 = env.last_issued[0], env.last_issued[1]
                        turns_log.append([
                            dict(orders=issued0, factors=p0["factors"] if p0 is not None else len(issued0)),
                            dict(orders=issued1, factors=p1["factors"] if p1 is not None else len(issued1)),
                        ])
                    res = a["strategy"]["result"]
                    lost0, brk0 = seat_collapse_flags(a, 0)
                    lost1, brk1 = seat_collapse_flags(a, 1)

                    def _stats(seat):
                        n = max(len(turns_log), 1)
                        stops = sum(1 for pr in turns_log if not pr[seat]["orders"])
                        ords = sum(len(pr[seat]["orders"]) for pr in turns_log)
                        sched = sum(sum(1 for o in pr[seat]["orders"] if "at" in o) for pr in turns_log)
                        return dict(
                            turns=len(turns_log),
                            stops=stops,
                            stop_rate=stops / n,
                            orders=ords,
                            orders_per_turn=ords / n,
                            scheduled=sched,
                            scheduled_rate=sched / max(ords, 1),
                        )

                    leg_doc = dict(
                        returns=[int(reward), int(-reward)],
                        score=[float(s["score"]) for s in res["sides"]],
                        collapsed=[lost0, lost1],
                        own_army_broken=[brk0, brk1],
                        standing=[bool(res["sides"][0]["standing"]), bool(res["sides"][1]["standing"])],
                        seat_stats=[_stats(0), _stats(1)],
                    )
                    rec[leg] = leg_doc
                    per_game_records.append(
                        dict(
                            site=site,
                            seed=int(seed),
                            challenger_side=ch_side,
                            leg=leg,
                            challenger_return=int(leg_doc["returns"][ch_side]),
                            challenger_margin=float(leg_doc["score"][ch_side] - leg_doc["score"][1 - ch_side]),
                            **leg_doc,
                        )
                    )
                    print(
                        f"[v2 eval mode={board_mode} vs_staff={vs_staff} ctrl={challenger_control}] "
                        f"{site} seed={seed} {leg} ret={leg_doc['returns']} score={leg_doc['score']} "
                        f"lost_org={leg_doc['collapsed']}",
                        flush=True,
                    )
            site_pairs.append(rec)
        s_sum = summarize_pairs(site_pairs)
        for rec in site_pairs:
            m0 = rec["challenger_as_0"]["score"][0] - rec["challenger_as_0"]["score"][1]
            m1 = rec["challenger_as_1"]["score"][1] - rec["challenger_as_1"]["score"][0]
            pm = 0.5 * (m0 + m1)
            site_margins.append(float(pm))
            all_pair_margins.append(float(pm))
            seed_cluster_margins[int(rec["seed"])].append(float(pm))
        for rec, ps in zip(site_pairs, s_sum["per_seed_scores"], strict=True):
            seed_cluster_scores[int(rec["seed"])].append(float(ps))
        s_sum["per_seed_margins"] = site_margins
        by_site[site] = s_sum
        all_pair_scores.extend(s_sum["per_seed_scores"])

    clustered_scores = [float(np.mean(seed_cluster_scores[int(sd)])) for sd in seeds if seed_cluster_scores[int(sd)]]
    clustered_margins = [float(np.mean(seed_cluster_margins[int(sd)])) for sd in seeds if seed_cluster_margins[int(sd)]]
    return dict(
        board_mode=board_mode,
        vs_staff=vs_staff,
        challenger_control=challenger_control,
        baseline_control=baseline_control,
        policy_seed=int(policy_seed),
        baseline_policy_seed=int(baseline_policy_seed),
        engine_sha256=engine_sha256(),
        seeds=[int(sd) for sd in seeds],
        ci_conditional_on_checkpoint=True,
        overall_paired_score=float(np.mean(all_pair_scores)),
        overall_score_ci95=bootstrap_ci(all_pair_scores),
        overall_score_ci95_seed_clustered=bootstrap_ci(clustered_scores),
        overall_paired_margin=float(np.mean(all_pair_margins)),
        overall_margin_ci95=bootstrap_ci(all_pair_margins),
        overall_margin_ci95_seed_clustered=bootstrap_ci(clustered_margins),
        all_pair_scores=[float(x) for x in all_pair_scores],
        all_pair_margins=[float(x) for x in all_pair_margins],
        by_site=by_site,
        per_game_records=per_game_records,
    )


class V2Session:
    """Persistent in-memory v2 training session for resumable round-by-round Colab execution."""

    def __init__(
        self,
        out_dir: Path,
        *,
        init_seed: int = INIT,
        start_seed: int = V2_JOINT_TRAIN_START,
        sites: tuple[str, ...] = SITES,
        allow_schedule: bool = False,
        max_orders: int = 2,
        projector_warmup_steps: int = 6,
        resume_weights: Path | None = None,
        resume_optimizer: Path | None = None,
        init_weights: Path | None = None,
    ) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from clausewitz.llm.route_learning import restore, save
        from .optim import MasterAdamW
        from .qwen import load_v2

        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.init_seed = int(init_seed)
        self.start_seed = int(start_seed)
        self.sites = tuple(sites)
        self.allow_schedule = bool(allow_schedule)
        self.max_orders = int(max_orders)
        self.projector_warmup_steps = int(projector_warmup_steps)

        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(2 * 1024**3)

        self.backend, self.model, self.counts = load_v2(self.init_seed)
        self.init_path = self.out_dir / "init.safetensors"
        if init_weights is not None:
            restore(self.model, mx.load(str(init_weights)))
            if not self.init_path.exists():
                save(self.model, self.init_path)
        elif not self.init_path.exists():
            save(self.model, self.init_path)
        if resume_weights is not None:
            restore(self.model, mx.load(str(resume_weights)))
        self.optimizer = MasterAdamW(
            self.model,
            lrs=dict(heads=3e-4, lora=1e-4, projector=2e-5),
            weight_decay=1e-2,
            projector_warmup_steps=self.projector_warmup_steps,
        )
        self.resumed_optimizer = False
        if resume_optimizer is not None:
            self.optimizer.load(Path(resume_optimizer), self.model)
            self.resumed_optimizer = True
        self.session_start_opt_steps = int(self.optimizer.step_count)
        self.grad_fn = nn.value_and_grad(self.model, _ppo_decision_loss)
        self.kl_grad_fn = nn.value_and_grad(self.model, _prior_kl_loss)
        self.history: list[dict] = []
        self.pfsp_stats: dict[str, dict[str, float]] = {}
        self.last_episodes: list[dict] = []
        print(
            f"[v2] session ready trainable={self.counts} sites={self.sites} "
            f"resumed_weights={resume_weights is not None} resumed_opt={self.resumed_optimizer} "
            f"opt_step={self.optimizer.step_count}",
            flush=True,
        )

    def _pick_pfsp_snapshot(self, opponent_pool: list[Path], rng: np.random.Generator) -> Path:
        paths = [Path(p) for p in opponent_pool]
        weights = []
        for p in paths:
            st = self.pfsp_stats.setdefault(p.name, dict(wins=1.0, games=2.0))
            wr = st["wins"] / max(st["games"], 1.0)
            weights.append((1.0 - wr + 0.15) ** 2)
        w = np.asarray(weights, dtype=np.float64)
        probs = w / w.sum()
        idx = int(rng.choice(len(paths), p=probs))
        return paths[idx]

    def run_round(
        self,
        rnd: int,
        *,
        games_per_round: int = 3,
        update_turns_per_game: int = 16,
        ppo_epochs: int = 2,
        micro_batch: int = 16,
        round_sites: list[str] | tuple[str, ...] | None = None,
        opponent_pool: list[Path] | None = None,
        prior_kl_buffer=None,
        kl_coef: float = 0.0,
        kl_batch: int = 4,
    ) -> dict:
        import mlx.core as mx
        from mlx.utils import tree_map
        from clausewitz.llm.route_learning import restore, save
        from .qwen import inputs_v2, load_v2

        t_r = time.monotonic()
        self.model.eval()
        rng = np.random.default_rng(self.start_seed + rnd * 997)
        samples = []
        round_games = []
        self.last_episodes = []
        base_idx = (rnd - 1) * games_per_round
        pfsp_game_idx = (rnd - 1) % games_per_round if opponent_pool else -1

        for g in range(games_per_round):
            idx_global = base_idx + g
            if round_sites is not None:
                site = str(round_sites[g % len(round_sites)])
            else:
                site = self.sites[idx_global % len(self.sites)]
            g_seed = self.start_seed + idx_global

            opp_backend = None
            opp_model = None
            learner_side = None
            opp_name = "self"
            if opponent_pool and g == pfsp_game_idx:
                snap_path = self._pick_pfsp_snapshot(opponent_pool, rng)
                opp_name = snap_path.name
                learner_side = (rnd - 1) % 2
                mx.clear_cache()
                opp_backend, opp_model, _ = load_v2(self.init_seed)
                restore(opp_model, mx.load(str(snap_path)))
                opp_model.eval()

            ep = collect_selfplay_episode(
                self.backend,
                self.model,
                site,
                g_seed,
                opponent_backend=opp_backend,
                opponent_model=opp_model,
                learner_side=learner_side,
                allow_schedule=self.allow_schedule,
                max_orders=self.max_orders,
            )
            if opp_model is not None:
                sc = (
                    1.0 if ep["returns"][learner_side] > 0
                    else 0.5 if ep["returns"][learner_side] == 0
                    else 0.0
                )
                st = self.pfsp_stats.setdefault(opp_name, dict(wins=1.0, games=2.0))
                st["wins"] += sc
                st["games"] += 1.0
                del opp_model, opp_backend
            mx.clear_cache()

            self.last_episodes.append(ep)
            round_games.append(
                dict(
                    seed=g_seed,
                    site=site,
                    opponent=opp_name,
                    learner_side=learner_side,
                    returns=ep["returns"],
                    scores=ep["scores"],
                    turns=ep["turns"],
                    elapsed=round(ep["elapsed"], 1),
                )
            )
            print(
                f"[v2 r{rnd}] game {g+1}/{games_per_round} {site} seed={g_seed} "
                f"opp={opp_name} side={learner_side} ret={ep['returns']} score={ep['scores']} ({ep['elapsed']:.1f}s)",
                flush=True,
            )

            for side in (0, 1):
                traj = ep["trajs"][side]
                if not traj:
                    continue
                T = len(traj)
                rewards = [0.0] * (T - 1) + [ep["returns"][side]]
                values = [step["value"] for step in traj]
                adv, ret = compute_gae(rewards, values, gamma=0.995, lam=0.95)
                margin_target = float(np.clip((ep["scores"][side] - ep["scores"][1 - side]) / 8.0, -2.0, 2.0))

                if update_turns_per_game <= 0 or update_turns_per_game >= T:
                    keep_idx = list(range(T))
                else:
                    edges = np.linspace(0, T, update_turns_per_game + 1, dtype=int)
                    keep_idx = [int(rng.integers(edges[k], max(edges[k] + 1, edges[k + 1]))) for k in range(update_turns_per_game)]

                for idx in keep_idx:
                    st = traj[idx]
                    samples.append(
                        dict(
                            site=site,
                            side=side,
                            board=ep["board"],
                            limit=ep["limit"],
                            obs=st["obs"],
                            trace=st["trace"],
                            old_lps=st["factor_logps"],
                            adv=float(adv[idx]),
                            ret=float(ret[idx]),
                            margin=margin_target,
                        )
                    )

        for side in (0, 1):
            idxs = [i for i, s in enumerate(samples) if s["side"] == side]
            if len(idxs) >= 2:
                vals = np.array([samples[i]["adv"] for i in idxs], dtype=np.float64)
                mean, std = float(vals.mean()), float(vals.std())
                for i in idxs:
                    samples[i]["adv_norm"] = float((samples[i]["adv"] - mean) / (std + 1e-6)) if std > 1e-6 else 0.0
            else:
                for i in idxs:
                    samples[i]["adv_norm"] = 0.0

        # Precompute multimodal inputs once per sample and reuse across PPO epochs
        cached_batches = [inputs_v2(self.backend, s["obs"], s["board"], s["limit"]) for s in samples]

        self.model.train()
        pg_logs, vf_logs, aux_logs, ent_logs, ratio_logs, kl_logs, opt_logs = [], [], [], [], [], [], []
        use_prior_kl = prior_kl_buffer is not None and len(prior_kl_buffer) > 0 and kl_coef > 0.0
        for _ in range(ppo_epochs):
            order = rng.permutation(len(samples)).tolist()
            for mb_start in range(0, len(order), micro_batch):
                mb_ids = order[mb_start : mb_start + micro_batch]
                if not mb_ids:
                    continue
                acc = None
                for step_i, sid in enumerate(mb_ids):
                    s = samples[sid]
                    batch = cached_batches[sid]
                    (_, (pg_l, vf_l, aux_l, ent_v, rat_v)), delta = self.grad_fn(
                        self.model,
                        batch,
                        s["trace"],
                        s["old_lps"],
                        mx.array(s["adv_norm"], dtype=mx.float32),
                        mx.array(s["ret"], dtype=mx.float32),
                        mx.array(s["margin"], dtype=mx.float32),
                        0.2,
                        0.5,
                        0.2,
                        0.01,
                    )
                    mx.eval(pg_l, vf_l, aux_l, ent_v, rat_v, delta)
                    pg_logs.append(float(pg_l.item()))
                    vf_logs.append(float(vf_l.item()))
                    aux_logs.append(float(aux_l.item()))
                    ent_logs.append(float(ent_v.item()))
                    ratio_logs.append(float(rat_v.item()))
                    scaled = tree_map(lambda x: x.astype(mx.float32) / len(mb_ids), delta)
                    acc = scaled if acc is None else tree_map(lambda a, b: a + b, acc, scaled)
                    mx.eval(acc)
                    del delta, scaled
                    if (step_i + 1) % 8 == 0:
                        mx.clear_cache()

                if use_prior_kl:
                    kl_samples = prior_kl_buffer.sample(rng, kl_batch)
                    for ks in kl_samples:
                        kb = inputs_v2(self.backend, ks["obs"], ks["board"], ks["limit"])
                        kl_val, kl_delta = self.kl_grad_fn(self.model, kb, ks["trace"], ks["ref_probs"])
                        mx.eval(kl_val, kl_delta)
                        kl_logs.append(float(kl_val.item()))
                        scaled_kl = tree_map(
                            lambda x: x.astype(mx.float32) * (float(kl_coef) / len(kl_samples)),
                            kl_delta,
                        )
                        acc = tree_map(lambda a, b: a + b, acc, scaled_kl)
                        mx.eval(acc)
                        del kl_delta, scaled_kl, kb
                    mx.clear_cache()

                opt_stat = self.optimizer.step(self.model, acc, max_norm=1.0)
                opt_logs.append(opt_stat)
                del acc
                mx.clear_cache()
        del cached_batches
        mx.clear_cache()
        self.model.eval()

        ckpt_path = self.out_dir / f"round_{rnd:02d}.safetensors"
        save(self.model, ckpt_path)
        save(self.model, self.out_dir / "final.safetensors")
        self.optimizer.save(self.out_dir / "optimizer.safetensors")

        rec = dict(
            round=rnd,
            games=round_games,
            n_samples=len(samples),
            round_opt_steps=len(opt_logs),
            opt_steps=self.optimizer.step_count,
            session_opt_steps=self.optimizer.step_count - self.session_start_opt_steps,
            pg_loss=round(float(np.mean(pg_logs)), 4),
            vf_loss=round(float(np.mean(vf_logs)), 4),
            aux_loss=round(float(np.mean(aux_logs)), 4),
            entropy=round(float(np.mean(ent_logs)), 4),
            kl_loss=round(float(np.mean(kl_logs)), 4) if kl_logs else 0.0,
            mean_ratio=round(float(np.mean(ratio_logs)), 4),
            ratio_min=round(float(np.min(ratio_logs)), 4),
            ratio_max=round(float(np.max(ratio_logs)), 4),
            delta_heads=round(float(np.mean([o["delta_heads"] for o in opt_logs])), 5),
            delta_lora=round(float(np.mean([o["delta_lora"] for o in opt_logs])), 5),
            delta_projector=round(float(np.mean([o["delta_projector"] for o in opt_logs])), 5),
            pfsp_stats={k: dict(wins=round(v["wins"], 2), games=round(v["games"], 2)) for k, v in self.pfsp_stats.items()} if self.pfsp_stats else None,
            peak_gb=round(mx.get_peak_memory() / 1e9, 2),
            elapsed=round(time.monotonic() - t_r, 1),
            weights_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        )
        self.history.append(rec)
        save_json(self.out_dir / f"round_{rnd:02d}.json", rec)
        save_json(self.out_dir / "history.json", dict(trainable=self.counts, history=self.history))
        print(
            f"[v2 r{rnd}] opt_step={rec['opt_steps']} n={rec['n_samples']} "
            f"pg={rec['pg_loss']:.4f} vf={rec['vf_loss']:.4f} kl={rec['kl_loss']:.4f} ent={rec['entropy']:.3f} "
            f"ratio=[{rec['ratio_min']:.3f},{rec['ratio_max']:.3f}] "
            f"d_heads={rec['delta_heads']:.5f} d_lora={rec['delta_lora']:.5f} d_proj={rec['delta_projector']:.5f} "
            f"({rec['elapsed']}s)",
            flush=True,
        )
        return rec

    def prepare_eval(self) -> None:
        import mlx.core as mx
        from clausewitz.llm.route_learning import restore
        from .qwen import load_v2

        if hasattr(self, "optimizer") and self.optimizer is not None:
            del self.optimizer
            self.optimizer = None
        if hasattr(self, "grad_fn") and self.grad_fn is not None:
            del self.grad_fn
            self.grad_fn = None
        if hasattr(self, "kl_grad_fn") and self.kl_grad_fn is not None:
            del self.kl_grad_fn
            self.kl_grad_fn = None
        self.last_episodes = []
        mx.clear_cache()
        self.backend_init, self.model_init, _ = load_v2(self.init_seed)
        restore(self.model_init, mx.load(str(self.init_path)))
        self.model_init.eval()
        self.model.eval()

    def run_eval_block(self, name: str, seeds: list[int], *, board_mode: str = "intact", vs_staff: bool = False) -> dict:
        res = evaluate_v2(
            self.backend,
            self.model,
            None if vs_staff else self.backend_init,
            None if vs_staff else self.model_init,
            self.sites,
            seeds,
            allow_schedule=self.allow_schedule,
            max_orders=self.max_orders,
            board_mode=board_mode,
            vs_staff=vs_staff,
        )
        save_json(self.out_dir / f"{name}.json", res)
        print(
            f"[v2 {name}] paired_score={res['overall_paired_score']:.4f} "
            f"CI95={res['overall_score_ci95']} margin={res['overall_paired_margin']:.2f}",
            flush=True,
        )
        return res


def train_v2(
    out_dir: Path,
    rounds: int = 8,
    games_per_round: int = 3,
    update_turns_per_game: int = 24,
    ppo_epochs: int = 2,
    micro_batch: int = 16,
    init_seed: int = INIT,
    start_seed: int = 71001,
    eval_pairs_per_site: int = 2,
    sites: tuple[str, ...] = SITES,
    allow_schedule: bool = False,
    max_orders: int = 2,
    projector_warmup_steps: int = 8,
    run_visual_ablation: bool = True,
):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map
    from clausewitz.llm.route_learning import restore, save
    from .optim import MasterAdamW
    from .qwen import inputs_v2, load_v2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    # Cap MLX's allocator cache so variable-length sequence buffers don't starve CUDA graph allocation.
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(2 * 1024**3)

    backend, model, counts = load_v2(init_seed)
    optimizer = MasterAdamW(
        model,
        lrs=dict(heads=3e-4, lora=1e-4, projector=2e-5),
        weight_decay=1e-2,
        projector_warmup_steps=projector_warmup_steps,
    )
    print(f"[v2] trainable={counts} rounds={rounds} games/round={games_per_round} sites={sites}", flush=True)

    # Save initial weights digest for provenance (loaded later for frozen eval without double VRAM during training)
    init_path = out_dir / "init.safetensors"
    save(model, init_path)

    grad_fn = nn.value_and_grad(model, _ppo_decision_loss)
    rng = np.random.default_rng(start_seed)
    seed_cursor = start_seed
    history = []

    for rnd in range(1, rounds + 1):
        t_r = time.monotonic()
        model.eval()
        samples = []
        round_games = []

        for g in range(games_per_round):
            site = sites[(seed_cursor - start_seed) % len(sites)]
            g_seed = seed_cursor
            seed_cursor += 1

            ep = collect_selfplay_episode(
                backend,
                model,
                site,
                g_seed,
                allow_schedule=allow_schedule,
                max_orders=max_orders,
            )
            mx.clear_cache()
            round_games.append(
                dict(
                    seed=g_seed,
                    site=site,
                    vs_init=False,
                    learner_side=None,
                    returns=ep["returns"],
                    scores=ep["scores"],
                    turns=ep["turns"],
                    elapsed=round(ep["elapsed"], 1),
                )
            )
            print(
                f"[v2 r{rnd}] game {g+1}/{games_per_round} {site} seed={g_seed} "
                f"ret={ep['returns']} score={ep['scores']} ({ep['elapsed']:.1f}s)",
                flush=True,
            )

            # Compute full-trajectory GAE for each active learner seat
            for side in (0, 1):
                traj = ep["trajs"][side]
                if not traj:
                    continue
                T = len(traj)
                rewards = [0.0] * (T - 1) + [ep["returns"][side]]
                values = [step["value"] for step in traj]
                adv, ret = compute_gae(rewards, values, gamma=0.995, lam=0.95)
                margin_target = float(np.clip((ep["scores"][side] - ep["scores"][1 - side]) / 8.0, -2.0, 2.0))

                # Select turns to differentiate (0 = all turns; else stratified uniform subset across episode)
                if update_turns_per_game <= 0 or update_turns_per_game >= T:
                    keep_idx = list(range(T))
                else:
                    # Stratified selection across the episode so early, mid, and late turns are evenly covered
                    edges = np.linspace(0, T, update_turns_per_game + 1, dtype=int)
                    keep_idx = [int(rng.integers(edges[k], max(edges[k] + 1, edges[k + 1]))) for k in range(update_turns_per_game)]

                for idx in keep_idx:
                    st = traj[idx]
                    samples.append(
                        dict(
                            site=site,
                            side=side,
                            board=ep["board"],
                            limit=ep["limit"],
                            obs=st["obs"],
                            trace=st["trace"],
                            old_lps=st["factor_logps"],
                            adv=float(adv[idx]),
                            ret=float(ret[idx]),
                            margin=margin_target,
                        )
                    )

        # Per-seat advantage centering/standardization (kills asymmetric-seat reward bias!)
        for side in (0, 1):
            idxs = [i for i, s in enumerate(samples) if s["side"] == side]
            if len(idxs) >= 2:
                vals = np.array([samples[i]["adv"] for i in idxs], dtype=np.float64)
                mean, std = float(vals.mean()), float(vals.std())
                for i in idxs:
                    samples[i]["adv_norm"] = float((samples[i]["adv"] - mean) / (std + 1e-6)) if std > 1e-6 else 0.0
            else:
                for i in idxs:
                    samples[i]["adv_norm"] = 0.0

        # PPO epochs with gradient accumulation + persistent FP32-master AdamW
        model.train()
        pg_logs, vf_logs, aux_logs, ent_logs, ratio_logs, opt_logs = [], [], [], [], [], []
        for ep_i in range(ppo_epochs):
            order = rng.permutation(len(samples)).tolist()
            for mb_start in range(0, len(order), micro_batch):
                mb_ids = order[mb_start : mb_start + micro_batch]
                if not mb_ids:
                    continue
                acc = None
                for sid in mb_ids:
                    s = samples[sid]
                    batch = inputs_v2(backend, s["obs"], s["board"], s["limit"])
                    (_, (pg_l, vf_l, aux_l, ent_v, rat_v)), delta = grad_fn(
                        model,
                        batch,
                        s["trace"],
                        s["old_lps"],
                        mx.array(s["adv_norm"], dtype=mx.float32),
                        mx.array(s["ret"], dtype=mx.float32),
                        mx.array(s["margin"], dtype=mx.float32),
                        0.2,
                        0.5,
                        0.2,
                        0.01,
                    )
                    mx.eval(pg_l, vf_l, aux_l, ent_v, rat_v, delta)
                    pg_logs.append(float(pg_l.item()))
                    vf_logs.append(float(vf_l.item()))
                    aux_logs.append(float(aux_l.item()))
                    ent_logs.append(float(ent_v.item()))
                    ratio_logs.append(float(rat_v.item()))
                    scaled = tree_map(lambda x: x.astype(mx.float32) / len(mb_ids), delta)
                    acc = scaled if acc is None else tree_map(lambda a, b: a + b, acc, scaled)
                    mx.eval(acc)
                    del delta, scaled, batch
                    mx.clear_cache()
                opt_stat = optimizer.step(model, acc, max_norm=1.0)
                opt_logs.append(opt_stat)
                del acc
                mx.clear_cache()
        model.eval()

        ckpt_path = out_dir / f"round_{rnd:02d}.safetensors"
        save(model, ckpt_path)
        rec = dict(
            round=rnd,
            games=round_games,
            n_samples=len(samples),
            opt_steps=optimizer.step_count,
            pg_loss=round(float(np.mean(pg_logs)), 4),
            vf_loss=round(float(np.mean(vf_logs)), 4),
            aux_loss=round(float(np.mean(aux_logs)), 4),
            entropy=round(float(np.mean(ent_logs)), 4),
            mean_ratio=round(float(np.mean(ratio_logs)), 4),
            ratio_min=round(float(np.min(ratio_logs)), 4),
            ratio_max=round(float(np.max(ratio_logs)), 4),
            delta_heads=round(float(np.mean([o["delta_heads"] for o in opt_logs])), 5),
            delta_lora=round(float(np.mean([o["delta_lora"] for o in opt_logs])), 5),
            delta_projector=round(float(np.mean([o["delta_projector"] for o in opt_logs])), 5),
            peak_gb=round(mx.get_peak_memory() / 1e9, 2),
            elapsed=round(time.monotonic() - t_r, 1),
            weights_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        )
        history.append(rec)
        print(
            f"[v2 r{rnd}] opt_step={rec['opt_steps']} n={rec['n_samples']} "
            f"pg={rec['pg_loss']:.4f} vf={rec['vf_loss']:.4f} ent={rec['entropy']:.3f} "
            f"ratio=[{rec['ratio_min']:.3f},{rec['ratio_max']:.3f}] "
            f"d_heads={rec['delta_heads']:.5f} d_lora={rec['delta_lora']:.5f} d_proj={rec['delta_projector']:.5f} "
            f"({rec['elapsed']}s)",
            flush=True,
        )

    final_path = out_dir / "final.safetensors"
    save(model, final_path)
    optimizer.save(out_dir / "optimizer.safetensors")

    # Release optimizer states before loading frozen initial model for paired evaluation
    del optimizer, grad_fn
    mx.clear_cache()
    backend_init, model_init, _ = load_v2(init_seed)
    restore(model_init, mx.load(str(init_path)))
    model_init.eval()

    # Locked held-out seat-swapped evaluation (unseen seeds 75001..)
    eval_seeds = list(range(75001, 75001 + eval_pairs_per_site))
    print(f"[v2] Running locked paired eval vs init on seeds={eval_seeds} sites={sites}...", flush=True)
    eval_vs_init = evaluate_v2(
        backend, model, backend_init, model_init, sites, eval_seeds,
        allow_schedule=allow_schedule, max_orders=max_orders, board_mode="intact", vs_staff=False,
    )
    print(
        f"[v2] Eval vs init: paired_score={eval_vs_init['overall_paired_score']:.4f} "
        f"CI95={eval_vs_init['overall_score_ci95']} margin={eval_vs_init['overall_paired_margin']:.2f}",
        flush=True,
    )

    print(f"[v2] Running locked paired eval vs staff on seeds={eval_seeds} sites={sites}...", flush=True)
    eval_vs_staff = evaluate_v2(
        backend, model, None, None, sites, eval_seeds,
        allow_schedule=allow_schedule, max_orders=max_orders, board_mode="intact", vs_staff=True,
    )
    print(
        f"[v2] Eval vs staff: paired_score={eval_vs_staff['overall_paired_score']:.4f} "
        f"margin={eval_vs_staff['overall_paired_margin']:.2f}",
        flush=True,
    )

    visual_ablation = None
    if run_visual_ablation:
        ab_seeds = list(eval_seeds)
        print(f"[v2] Running matched visual ablation (blank / shuffled vs init) on exact seeds={ab_seeds}...", flush=True)
        eval_blank = evaluate_v2(
            backend, model, backend_init, model_init, sites, ab_seeds,
            allow_schedule=allow_schedule, max_orders=max_orders, board_mode="blank", vs_staff=False,
        )
        eval_shuffled = evaluate_v2(
            backend, model, backend_init, model_init, sites, ab_seeds,
            allow_schedule=allow_schedule, max_orders=max_orders, board_mode="shuffled", vs_staff=False,
        )
        visual_ablation = dict(
            seeds=ab_seeds,
            intact_score=eval_vs_init["overall_paired_score"],
            blank_score=eval_blank["overall_paired_score"],
            shuffled_score=eval_shuffled["overall_paired_score"],
            intact_minus_blank=paired_difference_summary(eval_vs_init, eval_blank),
            intact_minus_shuffled=paired_difference_summary(eval_vs_init, eval_shuffled),
            blank=eval_blank,
            shuffled=eval_shuffled,
        )

    summary = dict(
        protocol=dict(
            base=REVISION,
            init_seed=init_seed,
            rounds=rounds,
            games_per_round=games_per_round,
            update_turns_per_game=update_turns_per_game,
            ppo_epochs=ppo_epochs,
            micro_batch=micro_batch,
            sites=list(sites),
            allow_schedule=allow_schedule,
            max_orders=max_orders,
            projector_warmup_steps=projector_warmup_steps,
            eval_seeds=eval_seeds,
        ),
        trainable=counts,
        total_elapsed_sec=round(time.monotonic() - t_start, 1),
        history=history,
        eval_vs_init=eval_vs_init,
        eval_vs_staff=eval_vs_staff,
        visual_ablation=visual_ablation,
        final_weights_sha256=hashlib.sha256(final_path.read_bytes()).hexdigest(),
    )
    save_json(out_dir / "summary.json", summary)
    print(f"[v2] DONE in {summary['total_elapsed_sec']}s.", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/independent_v2"))
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--games-per-round", type=int, default=3)
    p.add_argument("--update-turns", type=int, default=24)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--eval-pairs", type=int, default=2)
    p.add_argument("--projector-warmup", type=int, default=6)
    p.add_argument("--allow-schedule", action="store_true")
    p.add_argument("--max-orders", type=int, default=2)
    p.add_argument("--no-ablation", action="store_true")
    args = p.parse_args()
    train_v2(
        args.out,
        rounds=args.rounds,
        games_per_round=args.games_per_round,
        update_turns_per_game=args.update_turns,
        ppo_epochs=args.ppo_epochs,
        micro_batch=args.micro_batch,
        eval_pairs_per_site=args.eval_pairs,
        allow_schedule=args.allow_schedule,
        max_orders=args.max_orders,
        projector_warmup_steps=args.projector_warmup,
        run_visual_ablation=not args.no_ablation,
    )
