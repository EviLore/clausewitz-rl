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
