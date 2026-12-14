"""Sequential cross-map continual learning (Waterloo -> Austerlitz -> Leipzig) for independent v2.

Trains sequentially on one campaign map per stage from the same initial seed
(`init=511`), evaluating all three maps (seat-swapped vs frozen initial policy)
after every stage to construct the full 3x3 continual-learning score & margin
retention matrix (final score, average forgetting, backward transfer, forward
transfer) comparable directly to joint multi-map v2 training.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from research.independent.rollout import INIT, save_json
from .train import SITES, V2Session, evaluate_v2


def compute_cl_metrics(matrix: list[list[float]], baseline: float = 0.5) -> dict[str, float]:
    """Compute standard continual-learning summary metrics from a KxK stage-by-task matrix.

    matrix[s][t] = score on task t after finishing stage s (0-indexed).
    """
    m = np.asarray(matrix, dtype=np.float64)
    k = m.shape[0]
    if m.shape != (k, k) or k < 2:
        raise ValueError(f"Expected square matrix of size >= 2, got {m.shape}")

    final_avg = float(m[-1].mean())
    immediate_avg = float(np.diag(m).mean())
    # Backward transfer: final performance on earlier tasks minus performance right after learning them
    bwt = float(np.mean([m[-1, t] - m[t, t] for t in range(k - 1)]))
    # Average forgetting: max historical score on task t minus final score on task t
    forgetting = float(np.mean([float(np.max(m[: k - 1, t]) - m[-1, t]) for t in range(k - 1)]))
    # Zero-shot forward transfer: score on task t immediately before training on it minus baseline (0.5)
    fwt = float(np.mean([m[t - 1, t] - baseline for t in range(1, k)]))
    return dict(
        final_avg_score=round(final_avg, 4),
        immediate_avg_score=round(immediate_avg, 4),
        backward_transfer=round(bwt, 4),
        avg_forgetting=round(forgetting, 4),
        forward_transfer=round(fwt, 4),
    )


class SequentialCLSession:
    """Runs K sequential map stages while evaluating all K maps after each stage."""

    def __init__(
        self,
        out_dir: Path,
        *,
        stages: tuple[str, ...] = SITES,
        init_seed: int = INIT,
        start_seed: int = 81001,
        eval_seeds: list[int] | None = None,
        projector_warmup_steps: int = 6,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.stages = tuple(stages)
        self.init_seed = int(init_seed)
        self.start_seed = int(start_seed)
        self.eval_seeds = list(eval_seeds or [75001, 75002])
        self.sess = V2Session(
            self.out_dir,
            init_seed=self.init_seed,
            start_seed=self.start_seed,
            sites=self.stages,
            allow_schedule=False,
            max_orders=2,
            projector_warmup_steps=projector_warmup_steps,
        )
        self.stage_reports: list[dict] = []
        self.score_matrix: list[list[float]] = []
        self.margin_matrix: list[list[float]] = []

    def run_stage(
        self,
        stage_idx: int,
        *,
        rounds_per_stage: int = 2,
        games_per_round: int = 3,
        update_turns_per_game: int = 16,
        ppo_epochs: int = 2,
        micro_batch: int = 16,
    ) -> dict:
        import mlx.core as mx
        from clausewitz.llm.route_learning import restore, save
        from .qwen import load_v2

        site = self.stages[stage_idx]
        self.sess.sites = (site,)
        round_logs = []
        for local_r in range(1, rounds_per_stage + 1):
            global_r = stage_idx * rounds_per_stage + local_r
            rec = self.sess.run_round(
                global_r,
                games_per_round=games_per_round,
                update_turns_per_game=update_turns_per_game,
                ppo_epochs=ppo_epochs,
                micro_batch=micro_batch,
            )
            round_logs.append(rec)

        stage_ckpt = self.out_dir / f"stage_{stage_idx + 1}_{site}.safetensors"
        save(self.sess.model, stage_ckpt)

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
            rounds=round_logs,
            eval_all_sites=ev,
            score_row=score_row,
            margin_row=margin_row,
            weights_sha256=hashlib.sha256(stage_ckpt.read_bytes()).hexdigest(),
        )
        self.stage_reports.append(report)
        save_json(self.out_dir / f"stage_{stage_idx + 1}_{site}.json", report)

        summary = dict(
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
            f"[v2-cl stage {stage_idx+1}/{len(self.stages)} {site}] "
            f"scores={dict(zip(self.stages, score_row))} margins={dict(zip(self.stages, margin_row))}",
            flush=True,
        )
        return report
