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
  - **Backward transfer (BWT) / Avg forgetting:** **`-0.1875` / `0.1875`** — Stage 3 (`Leipzig`) caused clear forgetting on Austerlitz (`1.000 / +4.75 → 0.625 / -1.75`, `-6.50` margin loss) and Waterloo (`+1.75 → -0.75`), creating a clean, reproducible `64×64` continual-learning benchmark.

## Three-Arm Sequential Continual Learning — Pre-Audit Historical Baseline (`cl_prior_kl_summary.json`, `cl_replay_kl_summary.json`, `final_eval_4seed.json`)

> **Historical pre-audit note (Issue #1):** In these Dec 15 exploratory runs, (1) `PriorKLBuffer.capture()` reused seed `81007`'s terrain image across all Stage-2 Austerlitz anchor states (corrupting ~5/6 of Austerlitz anchors in Stage 3); (2) Arm A & Arm B used weight-only resume from Stage 1 (fresh `MasterAdamW`) while Naive carried moments continuously; (3) Arm B changed both replay and `kl_coef` simultaneously; and (4) collapse rates reflected either-side `brokenAt` while `vs_staff` baseline stop rates were unrecorded placeholders. All defects are now fixed in code (`continual.py`, `train.py`, `scenarios.py`, `worker.cjs`) for the clean matched re-evaluation and 2×2 factorial CL rerun.

| CL Arm (Historical Pre-Audit, 18g) | 2-Seed Final `W / A / L` | 2-Seed Forgetting / BWT / FWT | **4-Seed Final `vs init`** (`24g`) | **4-Seed Austerlitz** | **External `vs staff`** (`12g`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive** (`6W→6A→6L`) | `0.50 / 0.625 / 0.75` (`0.625`) | `0.1875 / -0.1875 / +0.0625` | `0.4375` (`-1.92`) | `0.312` (`-3.88`) | `0.2083` (`-5.58`, `W=0.375`, `L=0.250`) |
| **Arm A: Prior-KL** (`kl=0.20`, pre-fix terrain cache) | `0.50 / 1.00 / 0.125` (`0.542`) | `0.0000 / 0.0000 / +0.1250` | `0.4167` (`-0.83`) | `0.562` (`+1.00`) | `0.1667` (`-5.17`) |
| **Arm B: Replay + Prior-KL** (`kl=0.15`, pre-fix terrain cache) | `0.50 / 0.50 / 0.75` (`0.583`) | `0.0000 post-acq (0.1875 incl. pretrain) / 0.0000 / +0.1250` | `0.5000` (`-0.29`) | `0.625` (`+1.00`) | `0.0833` (`-6.50`) |

## Joint `v2.1 + PFSP` Scaling & The Self-Play Tempo Trap (`round14_summary.json`, 42 Total Campaigns / 156 Logged Opt Steps)

Resumed from `final_r8.safetensors` for Rounds 9–14 (10 optimizer steps per PFSP round on 80 learner samples → `48 + 48 + 60 = 156` total steps) with rollout-only PFSP over `[init, R4, R8, R10, R12]`:

- **4-Seed Locked Eval vs. `init` (`[75001–75004]`, 24 games):** **`0.7500`** (`17W–2D–5L`, checkpoint-conditional `95% CI [0.625, 0.875]`, margin **`+2.75`**, `CI [+0.88, +4.54]`) — **Waterloo `0.625`** (`0W–2D–2L` as France, `4W–0L` as Coalition), **Austerlitz `0.750`**, **Leipzig `0.875`**. Held across both seed halves (`0.875` on `[75001, 75002]`, `0.625` on `[75003, 75004]`).
- **The Self-Play Tempo Trap (Exposed by Visual Ablation & `vs staff` + Cheap Controls):**
  - `v2.1 R14` drove its `stop_rate` down to `1–7%` on most seats (`23.4%` on Waterloo Coalition vs. `init`), still beating passive `init` under **`blank` (`0.750`, `+3.00`)** and **`shuffled` (`0.833`, `+3.00`)** boards (intact `[75001, 75002]` scored `0.875`, half a point over shuffled across 12 games).
  - Against external **`staff`** (`[75001–75004]`, 24 games), R14 scored **`0.0417` (`1W–0D–23L`, `-6.21`)** — **below** a zero-logit uniform-factor legal control (`0.0833`, `1W–2D–21L`, `-5.42`) on the exact same 24 games — proving internal self-play dominance against weak snapshots does not imply tactical strength against external opponents.

## Post-Audit Matched Controls Benchmark (`phase2_dev_controls.json`, 384 Games on Disjoint Dev Panel `[82001–82004]`)

Following Issue #1, we fixed all measurement, seat-collapse, staff-telemetry, weather, terrain-cache, optimizer-resume, and RNG defects, and ran a **zero-training 16-condition re-evaluation** (24 games per condition = **384 full games**) on the completely disjoint development panel `[82001–82004]` (leaving `[92001–92016]` locked):

### A. Existing Checkpoints vs. Cheap Controls Against Built-In `staff` (24 games each)

| Policy | Score vs. `staff` | Margin | Own Stop Rate | Real `staff` Stop | Own `lost_org` | W / A / L Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `standing_orders` control | `0.0000` | `-7.33` | `1.00` | `0.89` | `0/24` (`0%`) | `0.00 / 0.00 / 0.00` |
| `uniform_factors` control | `0.1042` | `-4.92` | `0.52` | `0.67` | `19/24` (`79%`) | `0.125 / 0.00 / 0.188` |
| **`tempo_matched_random` (`p_stop=0.05`)** | **`0.1250`** | `-5.21` | `0.32` | `0.69` | `17/24` (`71%`) | `0.250 / 0.00 / 0.125` |
| `tempo_matched_random` (`p_stop=0.27`) | `0.0625` | `-4.33` | `0.50` | `0.64` | `20/24` (`83%`) | `0.188 / 0.00 / 0.00` |
| **`Grand PPO v2` (`u160`, `legacy_weather`)** | **`0.1667`** | `-5.75` | — | — | `17/24` (`71%`) | **`0.500`** `/ 0.00 / 0.00` |
| `Grand PPO v1` (`legacy_weather`) | `0.1250` | `-5.83` | — | — | `6/24` (`25%`) | `0.250 / 0.00 / 0.125` |
| `VLM CL Naive` (Stage 3, 18g) | `0.0833` | `-6.33` | `0.27` | `0.76` | **`2/24` (`8%`)** | `0.250 / 0.00 / 0.00` |
| `VLM init` (`511`) | `0.0417` | `-6.71` | `0.58` | `0.74` | `11/24` (`46%`) | `0.00 / 0.00 / 0.125` |
| `VLM Joint R4` / `R8` | `0.0208` | `-6.88 / -6.83` | `0.52 / 0.44` | `0.71 / 0.69` | `11–12/24` | `0.062 / 0.00 / 0.00` |
| `VLM Joint R14 + PFSP` | `0.0000` | `-6.96` | `0.18` | `0.71` | `8/24` (`33%`) | `0.00 / 0.00 / 0.00` |

### B. Tempo Control & Aligned 4-Seed Visual Ablation vs. `vlm_init` (Exact Same 24 Games `[82001–82004]`)

| Policy vs. `vlm_init` | Score (`95% seed-clustered CI`) | Margin | Stop Rate | Own `lost_org` | Paired Diff vs. `R14 intact` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`tempo_matched_random` (`p_stop=0.05`)** | **`0.7500`** `[0.667, 0.854]` | **`+4.50`** | `0.07` | `3/24` (`12%`) | `R14 − tempo05 = −0.0833` `[−0.146, −0.021]`, **`−3.42` margin** `[−5.00, −1.83]` |
| `VLM R14 intact` | `0.6667` `[0.542, 0.792]` | `+1.08` | `0.10` | `1/24` (`4%`) | baseline |
| `VLM R14 shuffled` (16×16) | `0.6042` `[0.458, 0.750]` | `+0.62` | `0.12` | `4/24` (`17%`) | `intact − shuffled = +0.0625` `[−0.083, +0.208]` (inconclusive) |
| `VLM R14 blank` (gray) | `0.5625` `[0.354, 0.667]` | `+1.04` | `0.02` | `1/24` (`4%`) | `intact − blank = +0.1042` `[0.000, +0.208]`, `+0.04` margin (inconclusive) |
| `uniform_factors` control | `0.5417` `[0.500, 0.583]` | `+1.50` | `0.41` | `9/24` (`38%`) | — |

### Key Conclusions & Decision Gate
1. **The `vs_init` gain was a tempo artifact:** Simply sampling **100% random legal actions** at `5%` stop probability (`ctrl_tempo05`) scored **`75.00%` (`+4.50`)** against passive `vlm_init` (`58%` stop rate) — **statistically beating** 42-game trained `VLM R14` (`66.67%`, `+1.08`; paired diff **`−8.33%` / `−3.42` margin**, CI excluding zero).
2. **Survival learned, offense not yet:** Trained VLMs dramatically lowered true seat-specific `lost_org` (`CL Naive`: `8%`, `R14`: `33%` vs. random's `71–83%`), **but** zero trained VLM checkpoints outperformed `ctrl_uniform` (`10.42%`) or `ctrl_tempo05` (`12.50%`) against `staff`. Only `Grand PPO v2` (`16.67%`, Waterloo `50.0%`) edged above random controls on `staff`.
3. **Why we paused the 2×2 VLM CL rerun:** Spending ~4.5 hours of GPU compute on a 4-arm continual-learning factorial of a VLM trainer that currently loses to `tempo_matched_random` would measure retention of stop-rate/survival drift rather than real tactical skill. We must first solve sparse-reward learning efficiency (so the learner decisively beats `ctrl_tempo05` and `ctrl_uniform` on `dev`), or validate our fixed-code `Grand PPO v2.1` baseline first.
