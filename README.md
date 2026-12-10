# clausewitz-rl

Continual Reinforcement Learning in a **12×12 Fog-of-War Combined-Arms Hex Wargame** across sequential operational doctrines and theater shifts.

## Overview

`clausewitz-rl` is a lean, deterministic PyTorch & NumPy benchmark designed to study **Reinforcement Learning (PPO + invalid-action masking)** and **Continual Learning (catastrophic forgetting & plasticity loss)** when operational rules, terrain, sensors, and logistics shift over time.

### The Operational Wargame (`clausewitz/`)
- **12×12 Point-Symmetric Hex Grid (`144` hexes):** Odd-r hex geometry with precomputed neighbor/distance tables and exact 180° egocentric board rotation so policies always view their own HQ at the bottom.
- **5 Combined-Arms Units:** `Infantry`, `Armor`, `Artillery`, `ISR Drone`, and `Air Defense / EW` operating under fog of war, terrain cover concealment, ridge elevation bonuses, EW jamming, and BFS supply lines from depots.
- **Unit-Sequential Pointer Action Space (`145` actions):** Each ready unit chooses a target hex (`0..143`, move or attack) or `HOLD (144)` with exact boolean invalid-action masking.
- **4 Sequential Operational Theaters (`DoctrineConfig`):**
  1. **`open_maneuver`** — Open ground & ridges favoring armored breakthroughs and spotted artillery.
  2. **`urban_asymmetric`** — Dense cover & ambush multipliers where frontal armor pushes fail.
  3. **`drone_ew`** — High-lethality long-range ISR/strike drones requiring air defense and EW counterplay.
  4. **`contested_logistics`** — Short supply range and severe out-of-supply attrition favoring depot interdiction.

### Continual RL Suite (`clausewitz/rl/`, `clausewitz/cl/`)
- **Architecture (`HexPolicyNet`):** Residual Spatial Hex-CNN + 2-layer Pre-LN Transformer over 144 hex tokens + masked pointer policy head + optional **FiLM Doctrine Conditioning** + built-in **Dormant Neuron Ratio (ReDo)** and **Effective Rank** plasticity probes.
- **5 Benchmarked Continual RL Methods:**
  1. `naive_ppo` — Sequential PPO baseline across Theaters 1 → 4
  2. `replay_ppo` — Episodic prior-theater experience replay
  3. `ewc_kl_ppo` — Online Elastic Weight Consolidation (diagonal Fisher) + Behavioral Policy-KL Anchoring
  4. `cbp_ppo` — Continual Backprop selective dormant-neuron reset + Shrink-and-Perturb plasticity restoration
  5. `doctrine_conditioned_ppo` — FiLM doctrine-briefing conditioning + replay + KL anchor
- **Metrics:** Full 4×4 Theater Win-Rate Matrix, Final Average Win Rate, **Backward Transfer (BWT)**, **Mean Forgetting**, **Forward Transfer (FWT)**, and per-stage plasticity diagnostics.

## Quickstart

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

Run a sequential 4-theater experiment:

```bash
.venv/bin/python -m clausewitz.train \
  --method doctrine_conditioned_ppo \
  --updates-per-theater 25 \
  --rollout-steps 1024 \
  --eval-games 20
```

© 2026 Tyler Malka.
