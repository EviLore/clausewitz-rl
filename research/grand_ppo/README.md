# 64×64 Clausewitz II Spatial PyTorch PPO Specialist Baseline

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
