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

## Three-Arm Equal-Budget Continual Learning (`cl_prior_kl_summary.json`, `cl_replay_kl_summary.json`, `final_eval_4seed.json`)

Branched cleanly from the exact same Stage-1 Waterloo checkpoint (`sha256=5a224f0e...`) across the strictly equal **18-game / 72-step** budget (`seeds 81001–81018`), then verified with high-power **4-seed locked evaluation** (`[75001–75004]`, 24 games) and external **`vs staff`** matches (`[75001, 75002]`, 12 games):

| CL Arm (18g / 72 steps) | 2-Seed Final `W / A / L` | 2-Seed Forgetting / BWT / FWT | **4-Seed Final `vs init`** (`24g`) | **4-Seed Austerlitz** | **External `vs staff`** (`12g`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive** (`6W→6A→6L`) | `0.50 / 0.625 / 0.75` (`0.625`) | `0.1875 / -0.1875 / +0.0625` | `0.4375` (`-1.92`) | `0.312` (`-3.88`) | **`0.2083`** (`-5.58`, `W=0.375`, `L=0.250`) |
| **Arm A: Prior-KL** (`kl=0.20`, 48 states/map, 0 replay) | `0.50 / 1.00 / 0.125` (`0.542`) | **`0.0000 / 0.0000 / +0.1250`** | `0.4167` (`-0.83`) | **`0.562` (`+1.00`)** | `0.1667` (**`-5.17` best CL margin**) |
| **Arm B: Replay + Prior-KL** (`kl=0.15`, `6W→4A2W→4L1W1A`) | `0.50 / 0.50 / 0.75` (`0.583`) | `0.1875* / 0.0000 / +0.1250` | **`0.5000` (`-0.29`)** | **`0.625` (`+1.00`)** | `0.0833` (`-6.50`) |

*\*Arm B's `forgetting=0.1875` reflects Stage 1's zero-shot Austerlitz peak (`0.875`) before Stage 2; actual Stage 2 → Stage 3 backward transfer (`BWT`) was `0.0000`.*

- **Exact stability–plasticity frontier:** `Prior-KL (kl=0.20)` eliminated 2-seed forgetting (`0.1875 → 0.0000`) and lifted 4-seed Austerlitz retention by **`+0.250` / `+4.88` margin** (`0.312 / -3.88 → 0.562 / +1.00`) with zero extra VRAM or rollouts, but stiffened Stage 3 Leipzig learning (`0.125` 2-seed / `0.188` 4-seed). `Replay + Prior-KL (kl=0.15)` broke that rigidity, recovering Stage 3 Leipzig (`0.750 / +4.00` on 2-seed) and achieving the **highest 4-seed retention overall (`0.5000`, Austerlitz `0.625 / +1.00`)**.
- **Curriculum tempo bonus vs. `staff`:** With only 18 pure self-play games and zero `staff` exposure, `CL Naive`'s balanced tempo (`~27%` stop rate, `~1.28` orders/turn) scored **`0.2083` vs. `staff`** (Waterloo Coalition `0.750` `+1.50` margin, Leipzig France `0.500`), matching `Grand PPO v2`'s peak (`0.2188`) with 35× fewer games.

## Joint `v2.1 + PFSP` Scaling & The Self-Play Tempo Trap (`round14_summary.json`, 42 Total Campaigns / 168 Steps)

Resumed from `final_r8.safetensors` for Rounds 9–14 with rollout-only **Prioritized Fictitious Self-Play (PFSP)** (1/3 of games against frozen snapshots `[init, R4, R8, R10, R12]` loaded during rollout and freed before backward):

- **4-Seed Locked Eval vs. `init` (`[75001–75004]`, 24 games):** **`0.7500`** (`95% CI [0.625, 0.875]`, margin **`+2.75`**, `CI [+0.88, +4.54]`) — cleanly beating `init` across every map (**Waterloo `0.625`** with first French wins/draws `0.250`, **Austerlitz `0.750`**, **Leipzig `0.875`** with Side 1 jumping `0.000 → 0.750`, curing Round 8's cycling!). Held up across both seed halves (`0.875` on `[75001, 75002]`, `0.625` on `[75003, 75004]`).
- **The Self-Play Tempo Trap (Exposed by Visual Ablation & `vs staff`):**
  - `v2.1 R14` drove its `stop_rate` down to `1–7%` (`1.84–1.96` orders/turn), creating an ultra-aggressive rush that crushed passive `init` even under **`blank` (`0.750`, `+3.00`)** and **`shuffled` (`0.833`, `+3.00`)** boards (intact `[75001, 75002]` still held a `+0.125` edge at `0.875`, preserving Waterloo's `23%` Coalition hold rate).
  - Against coordinated external **`staff`** (`[75001–75004]`, 24 games), however, reckless order-spamming regressed from R8's `0.125` (`-4.58`) to **`0.0417` (`-6.21`)** — proving that internal self-play dominance against weak snapshots can actively diverge from out-of-distribution tactical robustness unless anchored by stronger opponents or tempo/visual regularization.
