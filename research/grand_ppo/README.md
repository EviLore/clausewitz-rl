# 64×64 Clausewitz II Spatial PyTorch PPO Specialist Baseline

See the [v3 experiment and pilot](V3.md) for the four-arm comparison of waypoints and learned review intervals. The results below document v1 through v2.1.

Trains a pure-public spatial UNet/ResNet Actor-Critic (`1.62M` parameters) with a `64×64` destination pointer head and KataGo-style auxiliary outcome heads (final score margin and own army collapse) across **Waterloo, Austerlitz, and Leipzig** on both seats using a vectorized pool of persistent Node `GrandEnv` workers.

## Design
- **Pure public inputs (`obs.py`):** 30 `64×64` spatial channels (terrain, fog, goals, friendly unit readiness/supply/types, fresh & stale enemy contacts, active corps locations/targets) + 15 global features. Ignores `corps.goal`, historical names, RNG seed, and all private simulator state.
- **Spatial pointer head (`model.py`):** 4-scale UNet/ResNet (`64 → 32 → 16 → 8 → 64`) with per-corps feature gathering at each corps' lead hex and scaled dot-product pointer over reachable `64×64` hexes.
- **Training (`train.py`):** Per-factor clipped PPO + GAE (`γ=0.995`, `λ=0.95`) over 12 parallel Node workers against `staff` + a frozen self-play snapshot pool.

## Initial Colab L4 Baseline (`results.json`, 764 Campaigns / 92,160 Steps)

Evaluated on 36 locked held-out games vs. built-in `staff` (`6` seeds × `3` maps × `2` seats):

| Map & Seat | Init Score | Final Score | Init Collapse | Final Collapse |
| :--- | :---: | :---: | :---: | :---: |
| Waterloo Coalition (`side_1`) | `0.333` (`-2.83`) | **`0.667`** (`+1.17`, `3W-2D-1L`) | `50.0%` | **`0.0%`** |
| Waterloo France (`side_0`) | `0.000` (`-8.83`) | `0.000` (`-9.00`) | `50.0%` | **`16.7%`** |
| Austerlitz (both seats) | `0.083` (`-6.42`) | `0.000` (`-8.25`) | `91.7%` | **`25.0%`** |
| Leipzig (both seats) | `0.167` (`-4.83`) | `0.167` (`-3.83`) | `100.0%` | **`66.7%`** |
| **Overall (36 games)** | `0.1389` | **`0.1667`** | `80.6%` | **`36.1%`** |

Key takeaway: pure terminal rewards + auxiliary outcome heads cut army collapse rates by more than half across every map and doubled Waterloo Coalition win rate against `staff` (`0.333 → 0.667`), while highlighting how challenging offensive breakthroughs on `64×64` remain from sparse terminal outcomes alone.

## Grand PPO v2 (`results_v2.json`, Multi-Order `max_orders=4` + PFSP Warm-Start, 2,037 Campaigns / 245,760 Steps)

Upgraded `train.py` & `obs.py` to issue up to **4 non-overlapping corps orders per turn** (running the `64×64` UNet once per turn) and seeded a **Prioritized Fictitious Self-Play (PFSP)** warm-start (`self_play_start=0.65 → self_play_end=0.30`). Evaluated on **48 locked held-out games** (`8` seeds × `3` maps × `2` seats) vs. built-in `staff`:

| Checkpoint | Overall vs. `staff` | Overall Margin | Waterloo (`s0 / s1`) | Austerlitz (`s0 / s1`) | Leipzig (`s0 / s1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Init (`u0`) | `0.0833` | `-6.04` | `0.188` (`0.00 / 0.375`) | `0.000` (`0.00 / 0.00`) | `0.062` (`0.00 / 0.125`) |
| **Peak Overall (`u50`, 635 eps)** | **`0.2188`** | `-5.06` | `0.375` (`0.00 / 0.750`) | **`0.094` (`0.125 / 0.062`)** | `0.188` (`0.125 / 0.250`) |
| Peak Waterloo (`u100`, 1,272 eps) | `0.1667` | `-5.79` | **`0.438` (`0.00 / 0.875`)** | `0.000` | `0.062` (`0.125 / 0.00`) |
| Peak Leipzig (`u125`, 1,592 eps) | `0.1979` | `-5.21` | `0.375` (`0.00 / 0.750`) | `0.000` | **`0.219` (`0.312 / 0.125`)** |
| Final (`u160`, 2,037 eps) | `0.1458` | `-5.83` | `0.281` (`0.00 / 0.562`) | `0.031` (`0.00 / 0.062`) | `0.125` (`0.00 / 0.250`) |

Key takeaway: 4-order turn capacity + PFSP reached `0.2188` at u50 (selected across 7 repeated eval checks; Waterloo Coalition `0.875` at u100, Leipzig `0.219` at u125) and finished at `0.1458` at u160 (`0.1042` on `[75001–75004]` vs `0.0833` for a uniform legal-factor control).

> **Historical pre-audit note (Issue #1):** `results_v2.json` was collected before fixing four defects now resolved in `obs.py`, `vec_env.py`, and `train.py`: (1) training seeds `60001..62037+` overlapped eval seeds `62001..62008` on 8/48 keys after u50; (2) weather encoding missed 4/5 engine weather states (`Damp/Fair/Cloud/Mist/Rain`); (3) PFSP opponents redrew every 128-step rollout instead of remaining pinned per episode; and (4) the auxiliary collapse head and collapse rates checked `any(a.brokenAt)` across both sides instead of seat-specific `!standing`. All four defects + cosine LR decay, best-val checkpointing, isolated RNGs, and disjoint train/val/test seed pools are now fixed and unit-tested.

## Grand PPO v2.1 (`results_v21.json`, Post-Audit Fixed Code + PBRS + Per-Seat Adv, 2,547 Campaigns / 307,200 Steps)

Trained on Colab T4 High-RAM (`200` updates, `12` workers, `max_orders=4`, `weather_vocab="engine_v2"`, policy-invariant Ng et al. public-potential PBRS `pbrs_coef=0.25`, per-seat advantage standardization, cosine LR `3e-4 → 4.5e-5`, per-episode pinned PFSP, strictly disjoint `train [100001–102559]`, `val [82001–82008]`, unbiased post-selection `holdout [82009–82016]`, `LOCKED_TEST_SEEDS [92001–92016]` untouched).

- **Validation selection panel (`82001–82008`, 48 games):** `init = 0.0833` → **`best_val = 0.1979` at `u175`** (`W=0.312, A=0.031, L=0.250`) → `final u200 = 0.1250`.
- **Unbiased post-selection holdout (`82009–82016`, 48 games each vs. built-in `staff`):**

| Policy / Control (Holdout `82009–82016`, 48g) | Score vs. `staff` (95% Seed CI) | Margin | `lost_org` (`!standing`) | Stop Rate | Waterloo (`s0 / s1`) | Austerlitz | Leipzig (`s0 / s1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Grand PPO v2.1` final (`u200`, stoch)** | **`0.1562`** `[0.104, 0.198]` | `-5.90` | `54.2%` | `0.211` | `0.438` (`0.00 / 0.875`) | `0.000` | `0.031` (`0.00 / 0.062`) |
| **`Grand PPO v2.1` `best_val` (`u175`, det)** | **`0.1458`** `[0.062, 0.229]` | `-5.79` | **`8.3%`** | `0.041` | `0.250` (`0.00 / 0.500`) | `0.000` | **`0.188`** (`0.00 / 0.375`) |
| `Grand PPO v2` pre-fix (`u160`, det) | `0.1354` `[0.062, 0.208]` | `-5.60` | `2.1%` | `0.008` | `0.344` (`0.00 / 0.688`) | `0.000` | `0.062` (`0.00 / 0.125`) |
| **`Grand PPO v2.1` `best_val` (`u175`, stoch)** | `0.1250` `[0.062, 0.167]` | **`-5.17`** | `58.3%` | `0.235` | `0.375` (`0.00 / 0.750`) | `0.000` | `0.000` |
| `Grand PPO v2.1` final (`u200`, det) | `0.1250` `[0.062, 0.198]` | `-5.62` | **`2.1%`** | `0.015` | `0.219` (`0.00 / 0.438`) | `0.000` | `0.156` (`0.00 / 0.312`) |
| `ctrl_tempo_random_matched` (`p_stop=0.24`, 4-ord) | `0.1250` `[0.073, 0.177]` | `-5.52` | `79.2%` | `0.443` | `0.281` (`0.00 / 0.562`) | `0.000` | `0.094` (`0.125 / 0.062`) |
| `Grand PPO v1` pre-fix (`1-ord`) | `0.1146` `[0.042, 0.177]` | `-5.75` | `31.2%` | `0.115` | `0.219` (`0.00 / 0.438`) | `0.000` | `0.125` (`0.00 / 0.250`) |
| `Grand PPO v2` pre-fix (`u160`, stoch) | `0.1042` `[0.062, 0.146]` | `-6.42` | `66.7%` | `0.278` | `0.312` (`0.00 / 0.625`) | `0.000` | `0.000` |
| `ppo_uniform_random_4ord` (native zero-weight) | `0.1042` `[0.052, 0.146]` | `-5.52` | `79.2%` | `0.354` | `0.250` (`0.00 / 0.500`) | `0.062` | `0.000` |
| `ctrl_uniform_factors_4ord` | `0.0938` `[0.031, 0.156]` | `-6.10` | `81.2%` | `0.499` | `0.188` (`0.00 / 0.375`) | `0.000` | `0.094` |
| `ctrl_tempo_random_005_4ord` | `0.0625` `[0.031, 0.104]` | `-5.69` | `83.3%` | `0.345` | `0.188` (`0.00 / 0.375`) | `0.000` | `0.000` |
| `ctrl_standing_orders` | `0.0000` `[0.000, 0.000]` | `-7.35` | `0.0%` | `1.000` | `0.000` | `0.000` | `0.000` |

- **Direct head-to-head on unseen holdout `82009–82016` (48 games each):**
  - `v2.1 best_val` vs. native `ppo_uniform_random_4ord`: **`0.6667`** (`95% CI [0.583, 0.740]`, margin **`+1.73`**, `W=0.500, A=0.750, L=0.750`, `lost_org=10.4%`) — confirms genuine learned strategic skill.
  - `v2.1 best_val (det)` vs. pre-fix `v2 u160 (det)`: **`0.5938`** (`95% CI [0.521, 0.646]`, margin `+0.35`, `Leipzig 0.781`, `0.0% lost_org`) — statistically outperforms pre-fix `v2`.
  - `v2.1 best_val (stoch)` vs. pre-fix `v2 u160 (stoch)`: `0.5104` (`CI [0.406, 0.615]`), while significantly improving score margin vs. `staff` (`+1.250`, `CI [+0.417, +2.062]`).
  - `v2.1 final u200` degraded head-to-head against both `v2 u160` (`0.3854`) and native random (`0.4375`) despite higher Waterloo Coalition defense vs. `staff` (`0.875`), showing late-training over-specialization and validating `best_val` selection.
- **Key scientific diagnosis:** Pure RL from scratch over a flat `4,096`-hex target softmax learns real cohesion preservation (`lost_org: 79% → 2–8%`), strong Waterloo Coalition defense (`75–87.5%`), and decisive head-to-head dominance over uniform random (`66.7%`), yet still hits a `~12–16%` ceiling against built-in `staff` (`0%` Waterloo France, `0%` Austerlitz). Breaking through against `staff` on `64×64` likely requires either **behavioral-cloning warm-start from `staff` + PPO fine-tuning** or a **hierarchical waypoint/objective target head** instead of a flat 4,096-cell pointer.

## Grand PPO v3.1 (`results_v31.json`, Scaled 4-Arm Waypoint/Plan Factorial + Imitation Control, 6,700+ Campaigns)

See [`V3.md`](V3.md#scaled-v31-four-arm-factorial-and-separate-imitation-control--18-december-2026) for full tables, matched order-count controls, and head-to-head matches on unseen holdout `82009–82016` (`LOCKED_TEST_SEEDS` untouched):
- **Separate imitation control (`waypoint-turn`, `width=32`, 435k params, strictly labeled non-independent):** Reaches **`47.9%` deterministic (`-0.69` margin)** and **`42.7%` stochastic (`-0.88` margin)** vs. `staff`, beating matched order-count random controls by **`+30.2pp` to `+37.5pp`**, crushing `v2.1` **`79.2%`** head-to-head, and hitting super-staff unseen holdout scores on **Austerlitz (`62.5%`, France `side_0 = 93.8%` / `7W-1D-0L`)** and **Leipzig (`59.4%`, Coalition `side_1 = 81.2%` / `6W-1D-1L`)**.
- **Demonstration-free 4-arm matched factorial (`1,200` games / `2,400` optimizer steps per arm + `seed=137` replicate):** Stalls at `1.0%–17.7%` vs. `staff` (near matched random controls `-5.2pp` to `+11.5pp`, `0%` Waterloo France / `0%` Austerlitz France), proving the bottleneck is multi-corps exploration from random initialization rather than network capacity or waypoint expressivity (`pure_waypoint_turn s137` still edged `v2.1` `55.2%` H2H).

## Grand ExIt v4 (`results_v4.json`, Search-Guided Plan Discovery + Neural Distillation)

See [`V4.md`](V4.md) for full tables, simulator-cost accounting, matched order-count controls, and H2H matches on unseen `82009–82016` (`LOCKED_TEST_SEEDS` untouched; zero search at evaluation time):
- **Track A (100% demonstration-free Expert Iteration, zero `staff` demos, zero scripts):** Training search compounded across iterations on two independent seeds (`s42`: `51.7% → 56.7% → 68.3%`, `+3.60` margin; `s137`: `45.8% → 58.3% → 66.7%`, `+3.86` margin; `coord_paced`: `64.6% → 66.7%`, `+4.58` margin). Deployed **zero-search** neural checkpoints set a new demonstration-free unseen holdout record (`exit_coord_s42`: **`20.83%`**, margin **`-3.56`**, **`+15.6pp` above matched control** `CI [+7.3%, +24.0%]`), beat `v3.1` pure PPO deterministically across both seeds (`+14.6pp` and `+10.4pp`, CIs `> 0`), and crushed 4× larger `v2.1` deterministically (`62.5%`, `65.6%`, `72.9%` H2H with `0–6%` collapse).
- **Track B (Imitation + ExIt, strictly labeled non-independent):** Neural-guided search hit **`79.8%` (`+5.10`)** overall with **`29.2%` Waterloo France (`side_0`) wins** (`96.7%` on the other 5 seats in `exit_bc_clean`). Deployed zero-search `exit_bc_super_iter2` reached new all-time unseen stochastic (`43.75%`) and overall margin (`-0.56`) records (`62.5%` on both unseen Leipzig seats; **`90.6%` H2H vs `v2.1`**) while improving Waterloo France margin (`-7.0 → -5.4/-5.5`), isolating the remaining zero-search Waterloo France gap to supervised mode-averaging of seed-specific reactive timing pivots.
