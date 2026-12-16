"""Sequential cross-map continual learning (Waterloo -> Austerlitz -> Leipzig) for independent v2.

Supports a clean 2x2 factorial equal-budget design (replay in {off, on} x prior_kl in {off, on}):
  - `naive`: Pure sequential PPO (6W -> 6A -> 6L).
  - `prior_kl`: Sequential PPO (6W -> 6A -> 6L) + exact forward behavioral KL
    evaluated on per-episode cached prior-map states (`PriorKLBuffer`, storing
    each episode's exact terrain image, game seed, and terrain SHA-256).
  - `replay_only`: Equal-budget interleaved live self-play replay
    (6W -> 4A+2W -> 4L+1W+1A) with zero KL penalty.
  - `replay_kl`: Equal-budget live replay combined with `PriorKLBuffer` at the
    EXACT same `kl_coef` as `prior_kl` so replay and KL effects are cleanly isolated.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from research.independent.rollout import INIT, save_json
from .scenarios import DEV_EVAL_SEEDS, V2_CL_TRAIN_START, assert_disjoint_panels
from .train import SITES, V2Session, collect_selfplay_episode, evaluate_v2

CL_MODES = ("naive", "prior_kl", "replay_only", "replay_kl")


def compute_cl_metrics(matrix: list[list[float]], baseline: float = 0.5) -> dict[str, float]:
    """Compute continual-learning summary metrics from a KxK stage-by-task matrix.

    matrix[s][t] = score on task t after finishing stage s (0-indexed).

    `avg_forgetting` uses standard post-acquisition forgetting:
      mean_{t < K-1} [ max_{s in t..K-1}(m[s, t]) - m[K-1, t] ]
    so pre-training zero-shot scores cannot create spurious forgetting, and
    the final row is included in the max (ensuring forgetting >= 0).
    The legacy pre-acquisition formula is retained separately as
    `avg_forgetting_incl_pretrain` for historical comparability.
    """
    m = np.asarray(matrix, dtype=np.float64)
    k = m.shape[0]
    if m.shape != (k, k) or k < 2:
        raise ValueError(f"Expected square matrix of size >= 2, got {m.shape}")

    final_avg = float(m[-1].mean())
    immediate_avg = float(np.diag(m).mean())
    # Backward transfer: final performance on earlier tasks minus performance right after learning them
    bwt = float(np.mean([m[-1, t] - m[t, t] for t in range(k - 1)]))
    # Standard post-acquisition forgetting: max score from task acquisition (s >= t) through final minus final
    forgetting_post_acq = float(np.mean([float(np.max(m[t:, t]) - m[-1, t]) for t in range(k - 1)]))
    # Legacy formula including pre-training rows (0..k-2) for historical archive comparison
    forgetting_legacy = float(np.mean([float(np.max(m[: k - 1, t]) - m[-1, t]) for t in range(k - 1)]))
    # Zero-shot forward transfer: score on task t immediately before training on it minus baseline (0.5)
    fwt = float(np.mean([m[t - 1, t] - baseline for t in range(1, k)]))
    return dict(
        final_avg_score=round(final_avg, 4),
        immediate_avg_score=round(immediate_avg, 4),
        backward_transfer=round(bwt, 4),
        avg_forgetting=round(forgetting_post_acq, 4),
        avg_forgetting_incl_pretrain=round(forgetting_legacy, 4),
        forward_transfer=round(fwt, 4),
    )


def replay_schedule(
    stages: tuple[str, ...],
    stage_idx: int,
    rounds_per_stage: int = 2,
    games_per_round: int = 3,
) -> list[list[str]]:
    """Return per-round site lists for strictly equal-budget live replay.

    Stage 0 plays all games on stage 0. Each subsequent stage allocates
    `games_per_round - 1` games per round to the current map and 1 replay game
    rotating evenly across prior stages (e.g. 6W -> 4A+2W -> 4L+1W+1A).
    """
    cur = stages[stage_idx]
    if stage_idx == 0 or games_per_round <= 1:
        return [[cur] * games_per_round for _ in range(rounds_per_stage)]
    priors = stages[:stage_idx]
    out: list[list[str]] = []
    for r in range(rounds_per_stage):
        prior_site = priors[r % len(priors)]
        out.append([cur] * (games_per_round - 1) + [prior_site])
    return out


class PriorKLBuffer:
    """Compact CPU-RAM anchor buffer storing prior-map states with exact per-episode terrain & probs."""

    def __init__(self) -> None:
        self.by_site: dict[str, list[dict]] = {}

    def __len__(self) -> int:
        return sum(len(v) for v in self.by_site.values())

    def site_counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in sorted(self.by_site.items())}

    def unique_terrain_hashes(self, site: str) -> set[str]:
        return {str(item["terrain_sha256"]) for item in self.by_site.get(site, [])}

    def capture(
        self,
        backend,
        model,
        episodes: list[dict],
        site: str,
        per_site: int = 48,
    ) -> int:
        """Capture `per_site` stratified states from `site`, preserving each episode's OWN terrain board."""
        import mlx.core as mx
        from .qwen import inputs_v2

        site_eps = [ep for ep in episodes if ep["site"] == site]
        candidates: list[dict] = []
        for ep in site_eps:
            ep_board = np.asarray(ep["board"], dtype=np.uint8)
            ep_hash = hashlib.sha256(ep_board.tobytes()).hexdigest()
            ep_seed = int(ep["seed"])
            ep_limit = int(ep["limit"])
            for side in (0, 1):
                for st in ep["trajs"][side]:
                    if st["trace"]:
                        candidates.append(
                            dict(
                                site=site,
                                seed=ep_seed,
                                board=ep_board,
                                terrain_sha256=ep_hash,
                                limit=ep_limit,
                                obs=st["obs"],
                                trace=st["trace"],
                            )
                        )
        if not candidates:
            raise ValueError(f"No non-empty trajectory states found for site={site!r}")

        n_keep = min(int(per_site), len(candidates))
        idxs = np.linspace(0, len(candidates) - 1, n_keep, dtype=int)
        model.eval()
        captured: list[dict] = []
        for idx in idxs:
            c = candidates[int(idx)]
            batch = inputs_v2(backend, c["obs"], c["board"], c["limit"])
            outputs = model(batch)
            ref_probs: list[np.ndarray] = []
            for p in c["trace"]:
                valid_idx = mx.array(p.valid)
                logits = outputs[p.head][p.actor, valid_idx].astype(mx.float32)
                probs = mx.softmax(logits, axis=-1)
                mx.eval(probs)
                ref_probs.append(np.asarray(probs, dtype=np.float32))
            captured.append(
                dict(
                    site=site,
                    seed=c["seed"],
                    board=c["board"],
                    terrain_sha256=c["terrain_sha256"],
                    limit=c["limit"],
                    obs=c["obs"],
                    trace=c["trace"],
                    ref_probs=ref_probs,
                )
            )
            del batch, outputs
        mx.clear_cache()
        self.by_site[site] = captured
        return len(captured)

    def sample(self, rng: np.random.Generator, k: int) -> list[dict]:
        """Balanced draw of `k` states evenly distributed across all stored prior sites."""
        sites = sorted(s for s, items in self.by_site.items() if items)
        if not sites or k <= 0:
            return []
        per = max(1, k // len(sites))
        rem = k - per * len(sites)
        chosen: list[dict] = []
        for i, s in enumerate(sites):
            items = self.by_site[s]
            n = per + (1 if i < rem else 0)
            replace = n > len(items)
            idxs = rng.choice(len(items), size=n, replace=replace)
            for idx in idxs:
                chosen.append(items[int(idx)])
        return chosen[:k]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self.by_site, fh)

    @classmethod
    def load(cls, path: Path) -> PriorKLBuffer:
        buf = cls()
        with Path(path).open("rb") as fh:
            buf.by_site = pickle.load(fh)
        return buf


class SequentialCLSession:
    """Runs K sequential map stages while evaluating all K maps on the exact same panel after each stage."""

    def __init__(
        self,
        out_dir: Path,
        *,
        stages: tuple[str, ...] = SITES,
        mode: str = "naive",
        kl_coef: float = 0.0,
        kl_batch: int = 4,
        kl_per_site: int = 48,
        init_seed: int = INIT,
        start_seed: int = V2_CL_TRAIN_START,
        eval_seeds: list[int] | None = None,
        projector_warmup_steps: int = 6,
        resume_weights: Path | None = None,
        resume_optimizer: Path | None = None,
        init_weights: Path | None = None,
    ) -> None:
        if mode not in CL_MODES:
            raise ValueError(f"Unknown CL mode {mode!r}; expected one of {CL_MODES}")
        if mode in ("naive", "replay_only") and kl_coef > 0.0:
            raise ValueError(f"mode={mode!r} must use kl_coef=0.0, got {kl_coef}")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.stages = tuple(stages)
        self.mode = mode
        self.kl_coef = float(kl_coef)
        self.kl_batch = int(kl_batch)
        self.kl_per_site = int(kl_per_site)
        self.init_seed = int(init_seed)
        self.start_seed = int(start_seed)
        self.eval_seeds = list(eval_seeds or DEV_EVAL_SEEDS[:4])
        # Guard against train/eval seed overlap!
        assert_disjoint_panels(
            cl_train=range(self.start_seed, self.start_seed + 100),
            cl_eval=self.eval_seeds,
        )
        self.sess = V2Session(
            self.out_dir,
            init_seed=self.init_seed,
            start_seed=self.start_seed,
            sites=self.stages,
            allow_schedule=False,
            max_orders=2,
            projector_warmup_steps=projector_warmup_steps,
            resume_weights=resume_weights,
            resume_optimizer=resume_optimizer,
            init_weights=init_weights,
        )
        self.kl_buffer = PriorKLBuffer()
        self.stage_reports: list[dict] = []
        self.score_matrix: list[list[float]] = []
        self.margin_matrix: list[list[float]] = []
        self.branched_from_stage1: str | None = None
        self.optimizer_continuity: str = "full_state_carry" if resume_optimizer is not None else "fresh_start"

    def preload_stage_report(self, report_path: Path, kl_buffer_path: Path | None = None) -> None:
        """Reuse a verified Stage 1 report & saved PriorKLBuffer for controlled full-state branching."""
        report = json.loads(Path(report_path).read_text())
        self.stage_reports.append(report)
        self.score_matrix.append([float(x) for x in report["score_row"]])
        self.margin_matrix.append([float(x) for x in report["margin_row"]])
        self.branched_from_stage1 = str(report.get("weights_sha256", ""))
        if kl_buffer_path is not None and Path(kl_buffer_path).exists():
            self.kl_buffer = PriorKLBuffer.load(Path(kl_buffer_path))
            print(
                f"[v2-cl mode={self.mode}] loaded PriorKLBuffer {self.kl_buffer.site_counts()} "
                f"from {kl_buffer_path}",
                flush=True,
            )

    def capture_site_buffer(self, site: str, seeds: list[int], save_path: Path | None = None) -> int:
        """Roll out `seeds` on `site` with current model to populate PriorKLBuffer after branching."""
        import mlx.core as mx

        self.sess.model.eval()
        eps = []
        for s in seeds:
            ep = collect_selfplay_episode(
                self.sess.backend,
                self.sess.model,
                site,
                int(s),
                allow_schedule=self.sess.allow_schedule,
                max_orders=self.sess.max_orders,
            )
            eps.append(ep)
            mx.clear_cache()
        n = self.kl_buffer.capture(self.sess.backend, self.sess.model, eps, site=site, per_site=self.kl_per_site)
        if save_path is not None:
            self.kl_buffer.save(save_path)
        print(
            f"[v2-cl mode={self.mode}] captured {n} anchor states for {site} "
            f"(total={self.kl_buffer.site_counts()}, unique_terrains={len(self.kl_buffer.unique_terrain_hashes(site))})",
            flush=True,
        )
        return n

    def run_stage(
        self,
        stage_idx: int,
        *,
        rounds_per_stage: int = 2,
        games_per_round: int = 3,
        update_turns_per_game: int = 16,
        ppo_epochs: int = 2,
        micro_batch: int = 16,
        save_stage_optimizer: bool = True,
    ) -> dict:
        import mlx.core as mx
        from clausewitz.llm.route_learning import restore, save
        from .qwen import load_v2

        site = self.stages[stage_idx]
        self.sess.sites = (site,)
        use_replay = self.mode in ("replay_only", "replay_kl")
        sched = (
            replay_schedule(self.stages, stage_idx, rounds_per_stage, games_per_round)
            if use_replay
            else [[site] * games_per_round for _ in range(rounds_per_stage)]
        )
        use_kl = self.mode in ("prior_kl", "replay_kl") and self.kl_coef > 0.0

        round_logs = []
        stage_episodes = []
        for local_r in range(1, rounds_per_stage + 1):
            global_r = stage_idx * rounds_per_stage + local_r
            rec = self.sess.run_round(
                global_r,
                games_per_round=games_per_round,
                update_turns_per_game=update_turns_per_game,
                ppo_epochs=ppo_epochs,
                micro_batch=micro_batch,
                round_sites=sched[local_r - 1],
                prior_kl_buffer=self.kl_buffer if use_kl else None,
                kl_coef=self.kl_coef if use_kl else 0.0,
                kl_batch=self.kl_batch,
            )
            round_logs.append(rec)
            stage_episodes.extend(self.sess.last_episodes)

        stage_ckpt = self.out_dir / f"stage_{stage_idx + 1}_{site}.safetensors"
        save(self.sess.model, stage_ckpt)
        if save_stage_optimizer:
            self.sess.optimizer.save(self.out_dir / f"stage_{stage_idx + 1}_{site}_optimizer.safetensors")

        # Always capture anchor buffer after Stage 0 (so full-state Stage-1 branch can serve all 4 arms!)
        # and after subsequent non-final stages whenever KL mode is active.
        if (stage_idx == 0 or self.mode in ("prior_kl", "replay_kl")) and stage_idx < len(self.stages) - 1:
            n_cap = self.kl_buffer.capture(
                self.sess.backend,
                self.sess.model,
                stage_episodes,
                site=site,
                per_site=self.kl_per_site,
            )
            self.kl_buffer.save(self.out_dir / f"kl_buffer_after_stage_{stage_idx + 1}.pkl")
            print(
                f"[v2-cl mode={self.mode}] captured {n_cap} anchor states for {site} "
                f"(buffer={self.kl_buffer.site_counts()}, unique_terrains={len(self.kl_buffer.unique_terrain_hashes(site))})",
                flush=True,
            )
        del stage_episodes
        self.sess.last_episodes = []

        # Evaluate across ALL maps against frozen initial policy without keeping a permanent second model in VRAM.
        mx.clear_cache()
        b_init, m_init, _ = load_v2(self.init_seed)
        restore(m_init, mx.load(str(self.sess.init_path)))
        m_init.eval()
        self.sess.model.eval()
        ev = evaluate_v2(
            self.sess.backend,
            self.sess.model,
            b_init,
            m_init,
            self.stages,
            self.eval_seeds,
            allow_schedule=self.sess.allow_schedule,
            max_orders=self.sess.max_orders,
            board_mode="intact",
            vs_staff=False,
        )
        del m_init, b_init
        mx.clear_cache()

        score_row = [float(ev["by_site"][s]["paired_mean_score"]) for s in self.stages]
        margin_row = [float(ev["by_site"][s]["paired_mean_margin"]) for s in self.stages]
        self.score_matrix.append(score_row)
        self.margin_matrix.append(margin_row)

        report = dict(
            stage_index=stage_idx + 1,
            site=site,
            mode=self.mode,
            optimizer_continuity=self.optimizer_continuity,
            round_schedule=sched,
            kl_coef=self.kl_coef if use_kl else 0.0,
            kl_buffer_counts=self.kl_buffer.site_counts(),
            kl_unique_terrains={s: len(self.kl_buffer.unique_terrain_hashes(s)) for s in self.kl_buffer.by_site},
            rounds=round_logs,
            stage_opt_steps=sum(int(r.get("round_opt_steps", 0)) for r in round_logs),
            eval_all_sites=ev,
            score_row=score_row,
            margin_row=margin_row,
            weights_sha256=hashlib.sha256(stage_ckpt.read_bytes()).hexdigest(),
        )
        self.stage_reports.append(report)
        save_json(self.out_dir / f"stage_{stage_idx + 1}_{site}.json", report)

        total_opt = sum(
            int(r.get("round_opt_steps", 0))
            for st in self.stage_reports
            for r in st.get("rounds", [])
        )
        summary = dict(
            mode=self.mode,
            optimizer_continuity=self.optimizer_continuity,
            kl_coef=self.kl_coef,
            kl_batch=self.kl_batch,
            kl_per_site=self.kl_per_site,
            branched_from_stage1=self.branched_from_stage1,
            total_opt_steps_from_logs=total_opt,
            stages=list(self.stages),
            eval_seeds=self.eval_seeds,
            score_matrix=self.score_matrix,
            margin_matrix=self.margin_matrix,
            stage_reports=self.stage_reports,
        )
        if len(self.score_matrix) == len(self.stages):
            summary["cl_metrics"] = compute_cl_metrics(self.score_matrix)
        save_json(self.out_dir / "cl_summary.json", summary)
        print(
            f"[v2-cl mode={self.mode} stage {stage_idx+1}/{len(self.stages)} {site}] "
            f"scores={dict(zip(self.stages, score_row))} margins={dict(zip(self.stages, margin_row))}",
            flush=True,
        )
        return report
