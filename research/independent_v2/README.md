# Independent VLM PPO v2 (`Qwen3.5-4B-MLX-4bit`)

Upgrades [research/independent](../independent/README.md) (Pilot v1) to fix five structural bottlenecks uncovered by forensic code audit and confirmed by the locked Pilot v1 paired evaluation ([pilot_eval_51008.json](../independent/pilot_eval_51008.json): `0.375` vs. `load(511)`).

## Five Upgrades Over Pilot v1
1. **Persistent FP32-master `MasterAdamW` (`optim.py`):** Fixes v1's per-game fresh `optim.Adam(bias_correction=False)` bug (which acted as memoryless SignSGD at `3.16×` nominal LR and hammered the BF16 visual projector `6.4×` harder in L2 than the random heads). Keeps FP32 master weights & moments, per-group bias correction, differential LRs (`heads=3e-4`, `lora=1e-4`, `projector=2e-5`), and projector warmup.
2. **2D Spatial Visual Pointer Head (`qwen.py`):** Replaces v1's blind `nn.Linear(32, 4096)` target head with a `SpatialPointerDecoder` that extracts Qwen3.5's `12×12` visual token grid from the final language layer, upsamples to `64×64` fused with 2D sinusoidal coordinates, and scores legal hexes via actor-conditioned dot-product attention. Adds Value Critic and Auxiliary Score-Margin heads.
3. **Full-Trajectory GAE + Per-Seat Advantage Centering + Per-Factor Clipped PPO (`train.py`):** Computes GAE across 100% of episode turns, standardizes advantages separately by seat (eliminating Waterloo's asymmetric-seat reward confound), and averages clipped surrogate losses across decision factors (eliminating multi-order plan-length gradient domination).
4. **Richer Pure Public Observations & Clean Action Grammar (`observation.py`, `orders.py`):** Encodes public unit types, supply/readiness, and numeric corps labels on the `384×384` board while strictly excluding `corps.goal`, historical names, and private state. Disables random future-turn scheduling by default (which wasted `~47%` of Pilot v1 orders).
5. **Multi-Map Training & Continual Learning Suite (`train.py`, `continual.py`):** Trains purely from self-play across Waterloo, Austerlitz, and Leipzig (zero scripted opponents or demonstrations in training) with round-by-round local checkpoint sync, locked seat-swapped evaluation (`vs init` and `vs staff`), matched `blank`/`shuffled` visual ablations, and a sequential `Waterloo → Austerlitz → Leipzig` continual-learning harness.

## Round 1–4 Milestone (`round4_summary.json`, 12 Multi-Map Campaigns / 48 `MasterAdamW` Steps)
- **Training convergence:** Critic `vf_loss` dropped `6.2×` (`0.2732 → 0.0440`); auxiliary margin loss dropped `17×` (`0.3267 → 0.0192`); policy entropy sharpened cleanly (`0.708 → 0.603`); heads led projector updates as intended (`delta_heads=0.070` vs `delta_proj=0.033`).
- **Locked paired evaluation vs. `init` (12 held-out games across 3 maps):** **`0.625`** overall (margin **`+1.17`**, `95% CI [0.333, 0.875]`), led by **Austerlitz `0.875`** (`3W–1D–0L`, margin `+3.00`, `CI [0.75, 1.00]`), vs. Pilot v1's `0.375` (`-0.92`). Learned seat-adaptive tempo on Waterloo (`33%` stop rate as France vs `65%` as Coalition).
- **External benchmark vs. built-in `staff`:** `0.000` (`0/12`, margin `-7.17`) after 12 self-play games.

## Round 5–8 Scaling & Visual Ablation (`round8_summary.json`, 24 Total Campaigns / 96 Steps)
- **First autonomous win & draw vs. built-in `staff` from pure self-play (zero `staff` in training):**
  - Overall score vs. `staff` rose from **`0.000 → 0.125`** (`1W–1D–10L`, winning Austerlitz Coalition with `+3.50` mean Coalition margin and drawing Leipzig France).
  - Overall score margin against `staff` improved by **`+2.58` points** (`-7.17`, CI `[-7.83, -6.50]` at R4 → **`-4.58`**, CI `[-6.25, -2.75]` at R8 — non-overlapping 95% CIs), and Waterloo collapse rate vs. `staff` dropped from `50% → 0%`.
- **Matched visual ablation at Round 8 (12 games each on seeds `[75001, 75002]` vs. `init`):**
  - **Intact board (`18` games across `[75001..75003]`):** `0.444` (`+0.22` margin; Austerlitz `0.750` on `[75001, 75002]`, Waterloo Coalition `86.1%` stop rate vs France `23.1%` = `63` pt seat spread).
  - **Shuffled 16×16 patches (`12` games):** `0.458` (`+1.00` margin), collapsing Waterloo Coalition's holding `stop_rate` from **`86.1% → 54.2%`** (`32` pt drop) and dropping Austerlitz `0.750 → 0.625`.
  - **Blank gray board (`12` games):** dropped to **`0.375` (`-1.08` margin, CI `[-2.42, 0.00]`)**, cutting Austerlitz from **`0.750 → 0.250`** and collapsing the Waterloo stop-rate spread from `63` pts → `22` pts.
- **Self-play non-stationarity observation:** While `vs staff` improved significantly at R8, Leipzig Side 1 slipped vs. `init` (`0W–3L`) under pure identical-weight self-play without an opponent pool, motivating opponent-pool anchoring in longer runs.

## Sequential Cross-Map Continual Learning (`cl_summary.json`, `Waterloo → Austerlitz → Leipzig`)
Trained sequentially (2 rounds = 6 games per stage, 18 games / 72 `MasterAdamW` steps total) from `init=511`, evaluating all three maps (12 games, seeds `[75001, 75002]`, seat-swapped vs. `init`) after each stage:

| After Stage | Waterloo (Score / Margin) | Austerlitz (Score / Margin) | Leipzig (Score / Margin) |
| :--- | :---: | :---: | :---: |
| **1. Waterloo** (6 games) | `0.500` (`-2.25`) | **`0.875` (`+4.25`)** | `0.500` (`-0.50`) |
| **2. Austerlitz** (+6 games) | `0.500` (**`+1.75`**) | **`1.000` (`+4.75`)** | `0.250` (`-2.00`) |
| **3. Leipzig** (+6 games) | `0.500` (`-0.75`) | **`0.625` (`-1.75`)** | **`0.750` (`+0.50`)** |

- **Continual-learning summary metrics:**
  - **Immediate avg score:** **`0.750`** (each stage strongly learned its target map: Austerlitz `1.000`, Leipzig `0.250 → 0.750`)
  - **Final avg score:** **`0.625`** (`CI [0.500, 0.792]`)
  - **Forward transfer (FWT):** **`+0.0625`** (`+0.375` zero-shot on Austerlitz after Waterloo; `-0.250` on Leipzig after Austerlitz)
  - **Backward transfer (BWT) / Avg forgetting:** **`-0.1875` / `0.1875`** — Stage 3 (`Leipzig`) caused clear forgetting on Austerlitz (`1.000 / +4.75 → 0.625 / -1.75`, `-6.50` margin loss) and Waterloo (`+1.75 → -0.75`), creating a clean, reproducible `64×64` continual-learning benchmark for testing replay and KL anchoring next.
