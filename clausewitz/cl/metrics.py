"""Continual Learning evaluation metrics on the T x T sequential theater win-rate matrix.

Given ``R[i, j]`` = win rate on theater ``j`` after finishing training on theater ``i``
(and ``R_rand[j]`` = untrained baseline win rate on theater ``j``):
  - Final Average Win Rate: mean_j R[T-1, j]
  - Backward Transfer (BWT): mean_{j < T-1} (R[T-1, j] - R[j, j])  (< 0 means forgetting)
  - Mean Forgetting: mean_{j < T-1} max_{k <= T-1} (R[k, j] - R[T-1, j])
  - Forward Transfer (FWT): mean_{j > 0} (R[j-1, j] - R_rand[j])  (zero-shot transfer)
"""

from __future__ import annotations

import numpy as np


def compute_cl_metrics(
    win_matrix: np.ndarray,
    untrained_scores: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standard Continual Learning metrics from a ``[T, T]`` performance matrix."""
    R = np.asarray(win_matrix, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"Expected square [T, T] matrix, got shape {R.shape}")
    T = R.shape[0]

    final_avg = float(np.mean(R[T - 1]))
    diag_avg = float(np.mean(np.diag(R)))

    if T > 1:
        bwt = float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))
        forgetting = float(np.mean([np.max(R[:T, j]) - R[T - 1, j] for j in range(T - 1)]))
    else:
        bwt = 0.0
        forgetting = 0.0

    if untrained_scores is not None and T > 1:
        base = np.asarray(untrained_scores, dtype=np.float64)
        fwt = float(np.mean([R[j - 1, j] - base[j] for j in range(1, T)]))
    else:
        fwt = 0.0

    return {
        "final_avg_win_rate": round(final_avg, 4),
        "immediate_avg_win_rate": round(diag_avg, 4),
        "backward_transfer": round(bwt, 4),
        "mean_forgetting": round(forgetting, 4),
        "forward_transfer": round(fwt, 4),
    }
