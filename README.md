# clausewitz-rl

Continual Reinforcement Learning in a **12×12 Digital *Kriegsspiel* Hex Wargame** grounded in Carl von Clausewitz's ***On War*** (*Vom Kriege*, 1832) and Napoleonic combined-arms operational doctrine.

## Overview

`clausewitz-rl` is a deterministic PyTorch & NumPy operational wargaming environment built to study **Reinforcement Learning** (PPO with invalid-action masking) and **Continual Learning** (catastrophic forgetting & loss of plasticity) across sequential non-stationary campaigns.

### Clausewitzian Mechanics & Napoleonic Arms (`clausewitz/`)
- **12×12 Point-Symmetric Hex Grid (`144` hexes):** Odd-r hex geometry with precomputed distance/neighbor tables and exact 180° egocentric board rotation (`P0` south, `P1` north).
- **5 Napoleonic Corps Arms (*On War*, Book V Ch. 4 — *Relation of the Three Arms*):**
  - **`INF` Line Infantry:** Backbone of the army; holding position (`HOLD`) forms **Infantry Square (*Le Carré*)** — halving incoming Cavalry shock while exposing the dense formation to Gribeauval Artillery (`1.45×`) and Tirailleurs.
  - **`CAV` Heavy Cavalry (Cuirassiers):** Open-ground shock breakthrough & **Pursuit** (`1.45×` vs. Shaken troops and exposed Artillery).
  - **`ART` Gribeauval Field Artillery:** Mobile 4/8/12-lb guns (`2–4` hexes, ridge bonus), shatters Squares & drains Morale, requires forward spotting at long range, helpless in melee.
  - **`HUS` Hussar Vedettes:** Fast scouting screen piercing the **Fog of War**, spotting for Artillery, and raiding enemy Magazines.
  - **`TIR` Tirailleurs / Jäger Skirmishers:** Loose-order light infantry thriving in woods/villages with range-2 harassing fire.
- **Core Principles from *On War* Built Directly Into the Dynamics:**
  - **Fog of War (*Nebel des Krieges*, Bk I Ch. 6):** Double-blind imperfect information with cover concealment and Hussar vedette spotting.
  - **Distance-Scaled Command Friction (*Reibung*, Bk I Ch. 7 & 1824 *Kriegsspiel* couriers):** Multi-hex marches suffer stochastic hesitation/fatigue that scales with courier distance from Army HQ, supply isolation, and shaken morale.
  - **Moral Forces & Pursuit (*Moralische Größen*, Bk III Ch. 3–5, Bk IV Ch. 12):** Dual **Strength (HP) + Morale (`0–1`)**; artillery bombardment, flanking, and supply isolation push units into **Shaken** disorder (`< 0.30`), unlocking lethal Cavalry Pursuit.
  - **Culminating Point (*Kulminationspunkt*, Bk VII Ch. 5):** Offensive power decays past friendly Magazine reach (`culmination_dist`), while severing supply lines causes winter attrition and morale collapse.
  - **Center of Gravity (*Schwerpunkt*, Bk VI Ch. 27 / Bk VIII Ch. 4):** Capturing an enemy Magazine inflicts army-wide morale shock; holding the enemy Command HQ through a full counter-turn wins the campaign.
- **4 Sequential Operational Campaigns (Continual Learning Regimes):**
  1. **`schwerpunkt`** *(1805 Open Maneuver)* — Rolling plains & heights; Heavy Cavalry + Ridge Artillery concentration.
  2. **`kleinkrieg`** *(Villages & Squares)* — Dense woods & villages where defense is the stronger form; Line Infantry + Tirailleurs dominate.
  3. **`nebel_vedettes`** *(1806 Deep Fog)* — Restricted base vision & high morale shock; Hussar screens + spotted Artillery + flank pursuit.
  4. **`kulminationspunkt`** *(1812 Winter Logistics)* — High courier Friction (`18%`), short Magazine reach (`4` hexes), severe winter attrition.

### Continual RL Suite (`clausewitz/rl/`, `clausewitz/cl/`)
- **`HexPolicyNet`:** Residual Spatial Hex-CNN + 2-layer Pre-LN Transformer over 144 hex tokens + masked pointer policy head (`145` actions) + optional **FiLM Campaign Briefing Conditioning** + built-in **Dormant Neuron Ratio (`ReDo`)** and **Effective Rank** plasticity probes.
- **5 Benchmarked Continual RL Methods:**
  1. `naive_ppo` — Sequential PPO baseline across Campaigns 1 → 4
  2. `replay_ppo` — Episodic prior-campaign experience replay
  3. `ewc_kl_ppo` — Online Elastic Weight Consolidation (diagonal Fisher) + Behavioral Policy-KL Anchoring
  4. `cbp_ppo` — Continual Backprop selective dormant-neuron reset (*Nature* 2024 / *ReDo*) + Shrink-and-Perturb
  5. `doctrine_conditioned_ppo` — FiLM campaign-briefing conditioning + replay + KL anchor
- **Metrics:** Full 4×4 Campaign Win-Rate Matrix, **Backward Transfer (BWT)**, **Mean Forgetting**, **Forward Transfer (FWT)**, and per-stage plasticity curves.

## Quickstart

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

Record tactical replays and launch the digital *Kriegsspiel* viewer:

```bash
.venv/bin/python -m clausewitz.replay
python3 -m http.server 8767 --directory docs
```

Run a sequential 4-campaign Continual RL experiment:

```bash
.venv/bin/python -m clausewitz.train \
  --method doctrine_conditioned_ppo \
  --updates-per-theater 25 \
  --rollout-steps 1024 \
  --eval-games 20
```

© 2026 Tyler Malka.
