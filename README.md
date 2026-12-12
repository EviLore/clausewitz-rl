# clausewitz-rl

Continual Reinforcement Learning in a **12×12 Digital *Kriegsspiel* Hex Wargame** grounded in Carl von Clausewitz's ***On War*** (*Vom Kriege*, 1832) and Napoleonic combined-arms operational doctrine.

## Overview

`clausewitz-rl` is a deterministic PyTorch, Apple MLX, & NumPy operational wargaming environment built to study **Reinforcement Learning** (PPO with invalid-action masking + LoRA-GRPO), **Continual Learning** (catastrophic forgetting & loss of plasticity), and **Multimodal Vision-Language Strategy** across sequential non-stationary campaigns.

![Digital Kriegsspiel Live Arena — 1824 Prussian Map, Napoleonic Unit Counters & Tactical Hover Tooltips](docs/figures/arena_showcase.png)
![Digital Kriegsspiel Scientific Research Lab — Live RL Telemetry, Doctrine Vector & Benchmarks](docs/figures/arena_research_lab.png)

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
- **10 Point-Symmetric Historical Battle Sites (Spatial Generalization):** `austerlitz` (12×12 Plateau), `somosierra` (12×6 Gorge), `waterloo` (8×12 Ridge Front), `borodino` (10×10 Redoubt), `aspern_essling` (Danube Twin Bridges), `berezina` (Central Ice Causeway), `friedland` (Alle Hourglass), `leipzig` (Nations Octagon), `jena_auerstedt` (Twin Valleys Escarpment), and `wagram` (Marchfeld Oblique), plus `--board-shape random` domain randomization.

### Continual RL Suite (`clausewitz/rl/`, `clausewitz/cl/`)
- **`HexPolicyNet`:** Residual Spatial Hex-CNN + 2-layer Pre-LN Transformer over 144 hex tokens + masked pointer policy head (`145` actions) + optional **FiLM Campaign Briefing Conditioning** + built-in **Dormant Neuron Ratio (`ReDo`)** and **Effective Rank** plasticity probes.
- **5 Benchmarked Continual RL Methods:**
  1. `naive_ppo` — Sequential PPO baseline across Campaigns 1 → 4
  2. `replay_ppo` — Episodic prior-campaign experience replay
  3. `ewc_kl_ppo` — Online Elastic Weight Consolidation (diagonal Fisher) + Behavioral Policy-KL Anchoring
  4. `cbp_ppo` — Continual Backprop selective dormant-neuron reset (*Nature* 2024 / *ReDo*) + Shrink-and-Perturb
  5. `doctrine_conditioned_ppo` — FiLM campaign-briefing conditioning + replay + KL anchor
- **Metrics:** Full 4×4 Campaign Win-Rate Matrix, **Backward Transfer (BWT)**, **Mean Forgetting**, **Forward Transfer (FWT)**, and per-stage plasticity curves.

## Benchmark Results (Apple M1 Max MPS, 3-Seed × 5-Method Continual RL vs. `TacticalBot`)

All 5 methods trained sequentially (`schwerpunkt` → `kleinkrieg` → `nebel_vedettes` → `kulminationspunkt`) across **3 seeds (`42, 43, 44`, 15 full sequential runs ≈ 7.4M environment steps)** for `60` PPO updates × `2,048` steps per campaign (`num_envs=32`, `d_model=96`, evaluated over 20 balanced games per campaign; `mean ± std`):

| Method | Final Avg WR | Immediate WR | BWT | Mean Forgetting | Forward Transfer | Dormant (C4) | Eff. Rank (C4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`replay_ppo`** | **0.496 ± 0.075** | 0.412 ± 0.077 | **+0.111 ± 0.119** | **0.050 ± 0.071** | +0.317 ± 0.041 | 36.5 ± 4.9% | 56.4 ± 6.4 |
| **`doctrine_conditioned_ppo`** | **0.479 ± 0.091** | **0.442 ± 0.012** | +0.050 ± 0.106 | 0.078 ± 0.069 | **+0.383 ± 0.119** | 32.7 ± 6.2% | 60.7 ± 1.1 |
| `cbp_ppo` | 0.429 ± 0.024 | 0.350 ± 0.044 | +0.105 ± 0.091 | 0.072 ± 0.051 | +0.278 ± 0.070 | 37.5 ± 1.3% | 59.8 ± 2.4 |
| `naive_ppo` | 0.396 ± 0.072 | 0.346 ± 0.056 | +0.067 ± 0.167 | 0.072 ± 0.067 | +0.300 ± 0.027 | 39.6 ± 2.9% | 60.8 ± 1.8 |
| `ewc_kl_ppo` | 0.342 ± 0.041 | 0.379 ± 0.016 | -0.050 ± 0.036 | 0.100 ± 0.024 | +0.289 ± 0.091 | **32.2 ± 1.8%** | **64.9 ± 1.5** |

**3-Seed Key Findings:** Both **`Replay PPO`** (`0.496 ± 0.075`, lowest forgetting `0.050`, best BWT `+0.111`) and **`Doctrine-FiLM PPO`** (`0.479 ± 0.091`, highest immediate acquisition `0.442 ± 0.012` and forward transfer `+0.383`) decisively beat `Naive PPO` (`0.396 ± 0.072`) by **+8.3% to +10.0%**, while `CBP / S&P PPO` (`0.429 ± 0.024`) delivers the tightest cross-seed stability and `EWC + KL PPO` (`0.342 ± 0.041`, negative BWT) confirms that diagonal-Fisher rigidity degrades continual RL under doctrine shift.

![4x4 Campaign Win-Rate Matrices](docs/figures/win_rate_matrices.png)
![Continual RL Metrics Comparison](docs/figures/cl_metrics_comparison.png)
![Sequential Learning and Neural Plasticity](docs/figures/plasticity_and_learning.png)

### Open-Weight LLM General Staff (`Qwen3-1.7B` vs. `Qwen3-4B`, MLX LoRA-GRPO, 10 Battle Sites)

Zero-shot spatial generalization of `doctrine_conditioned_ppo` (trained only on 12×12 *Austerlitz*) drops from **`0.80` (`Austerlitz`)** to **`0.445` mean** across all 10 battle sites on *Schwerpunkt* (`0.35` on *Aspern-Essling*, `0.25` on *Berezina*). Training multi-shape (`--board-shape random`) reaches **`0.500` final avg WR** across all 4 campaigns with only `0.017` forgetting (`0.65` on *Kulminationspunkt*), though fixed 60-update budgets trade single-campaign density for cross-campaign breadth:

![Spatial Generalization Across 10 Historical Battle Sites](docs/figures/spatial_generalization_10sites.png)

Pairing the Corps executor with a once-per-turn **Qwen3 General Staff** post-trained via Apple Silicon **MLX LoRA-GRPO** (`8` steps/campaign × `G=4` rollouts across randomized 10 battle sites) reveals a clear scale-dependent **RL plasticity vs. alignment-tax** trade-off:
- **`Qwen3-1.7B-4bit`** starts weak zero-shot (**`0.250`**) and surges **+20.8% (`0.250 → 0.458`)** under online LoRA-GRPO.
- **`Qwen3-4B-4bit`** already hits **`0.500` zero-shot** (`0.67 / 0.33 / 0.67 / 0.33`) out of the box. Short-horizon `naive_grpo` / `kl_anchored_grpo` at `lr=2e-5` eroded Campaign 1 retention (`0.00` / `0.17`, final `0.333`), whereas true zero-memory **Base-KL + Prior-Stage-KL anchoring (`base_kl_grpo`, `lr=5e-6`, 3-turn lookahead)** recovered **+8.4% final win rate (`0.417`)**, slashed forgetting **3–5× (`0.056`)**, held Campaign 1 at **`0.50`**, and maintained **`100.0%` valid orders (`128/128`)**.

| Open-Weight Model & Method | Zero-Shot WR | Final Avg WR (10 Sites) | Immediate WR | BWT | Mean Forgetting | Forward Transfer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B-4bit` (`naive_grpo`) | 0.250 | **0.458** | 0.417 | +0.056 | 0.167 | **+0.167** |
| `Qwen3-1.7B-4bit` (`replay_grpo`) | 0.250 | 0.375 | **0.458** | -0.111 | 0.167 | +0.111 |
| `Qwen3-1.7B-4bit` (`kl_anchored_grpo`) | 0.250 | 0.375 | **0.458** | -0.111 | 0.111 | **+0.167** |
| `Qwen3-4B-4bit` (`zero-shot base`) | **0.500** | **0.500** | — | — | — | — |
| `Qwen3-4B-4bit` (`naive_grpo`, gated) | 0.500 | 0.333 | 0.292 | +0.056 | 0.167 | -0.278 |
| `Qwen3-4B-4bit` (`kl_anchored_grpo`, gated) | 0.500 | 0.333 | 0.417 | -0.111 | 0.278 | -0.278 |
| **`Qwen3-4B-4bit` (`base_kl_grpo`, gated)** | 0.500 | **0.417** | 0.333 | **+0.111** | **0.056** | -0.222 |
| `Qwen3-4B-4bit` (`outcome_base_kl_grpo`, full-ep) | 0.500 | 0.375 | 0.333 | +0.056 | 0.333 | **0.000** |

![Qwen3-1.7B MLX LoRA-GRPO Continual RL](docs/figures/llm_grpo_comparison.png)
![Qwen3-4B MLX LoRA-GRPO Continual RL](docs/figures/qwen3_4b_grpo_comparison.png)

### Vision-Language Ablation (`Qwen3.5-4B-MLX-4bit` via `mlx-vlm`)

Comparing **Text-Only Briefing** vs. **Rendered Fog-of-War Tactical Map PNG + Text** on the exact same `Qwen3.5-4B-MLX-4bit` weights across 6 topologies (`10` balanced games/site = **120 games total** on *Schwerpunkt*):

| Battle Site Topology | Text-Only WR | Vision (Hex Map) + Text WR | Delta |
| :--- | :---: | :---: | :---: |
| *Aspern-Essling* (Danube Twin Bridges) | 0.200 | **0.400** | **+0.200 (2×)** |
| *Friedland* (Alle River Hourglass) | 0.200 | **0.600** | **+0.400 (3×)** |
| *Somosierra* (12×6 Alpine Gorge) | 0.200 | **0.300** | **+0.100** |
| *Berezina* (Single Central Causeway) | 0.300 | 0.300 | 0.000 |
| *Jena-Auerstedt* (Twin Valleys Escarpment) | 0.400 | 0.400 | 0.000 |
| *Wagram* (Marchfeld Open Plain) | **0.600** | 0.200 | -0.400 |
| **Choke-Point Subset (5 sites, 100 games)** | **0.260** | **0.400** | **+0.140 (+53.8% rel.)** |
| **All 6 Sites Mean (120 games)** | **0.317** | **0.367** | **+0.050 (+15.8% rel.)** |

![Qwen3.5-4B Vision vs Text-Only Ablation](docs/figures/vision_ablation.png)

### Continual Vision-Language GRPO (`Qwen3.5-4B-MLX-4bit`, All 4 Campaigns × 10 Sites)

Post-training `Qwen3.5-4B-MLX-4bit` via Apple Silicon **MLX Continual LoRA-GRPO** (`clausewitz/llm/vlm_grpo_cl.py` with frozen `vision_tower` feature caching, exact per-completion gradient accumulation, full-episode verifiable rewards, and Base+Prior KL anchoring) across all 4 sequential campaigns reveals a striking **Visual Grounding Drift vs. Text-Only Positive Transfer** split on the exact same model weights (`100.0%` valid JSON across all 128 completions):

| `Qwen3.5-4B-MLX-4bit` Mode | Zero-Shot 4-Campaign WR | Post-CL Final WR | Delta | BWT | Mean Forgetting | FWT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Text-Only Continual GRPO** | 31.2% | **37.5%** | **+6.3%** | **+0.167** | **0.083** | **+0.083** |
| **Vision+Text Continual GRPO** | **56.2%** | 25.0% | -31.2% | 0.000 | 0.250 | -0.333 |

**Finding:** Visual hex maps grant a massive **+25.0% zero-shot spatial advantage** across all 4 campaigns (`56.2%` vs. `31.2%`), while online language-only LoRA-GRPO boosts Text-Only with positive forward & backward transfer (`+6.3%`, `BWT +0.167`) yet induces **Visual Grounding Drift** when updating the language backbone beneath a frozen vision tower.

![Qwen3.5-4B Continual Vision-Language GRPO vs Text-Only Control](docs/figures/vlm_continual_grpo_comparison.png)

### Cross-Paradigm Round-Robin Elo Tournament (11 Commanders · 364 Games · All 10 Sites)

All 11 commanders (heuristics, 5 neural CL methods, multi-shape & cold-start self-play league PPO, `Qwen3-4B GRPO`, and zero-shot `Qwen3.5-4B Vision VLM`) competed in a balanced round-robin tournament across all 4 Clausewitzian campaigns and 10 randomized historical battle sites, rated via L2-regularized Bradley-Terry MLE (`TacticalBot = 1000 Elo`):

| Rank | Commander | Paradigm | Bradley-Terry Elo | Overall WR | Record (W-D-L) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **1** | `TacticalBot` | Heuristic Anchor | **1000.0** | 75.0% | 54-0-18 |
| **2** | **`Qwen3-4B GRPO (Base-KL)`** | **Hierarchical LLM Staff → PPO** | **968.1** | **70.0%** | **28-0-12** |
| **3** | **`Doctrine-FiLM PPO`** | **Neural Continual RL (FiLM)** | **932.2** | **66.7%** | **48-0-24** |
| 4 | `CBP / S&P PPO` | Neural Continual RL (ReDo) | 859.1 | 56.9% | 41-0-31 |
| 5 | `Doctrine-FiLM PPO (10-Sites)` | Multi-Shape Continual RL | 859.1 | 56.9% | 41-0-31 |
| 6 | `Qwen3.5-4B Vision VLM` | Zero-Shot Multimodal VLM Staff | 835.7 | 52.5% | 21-0-19 |
| 7 | `Replay PPO` | Neural Continual RL (Replay) | 828.3 | 52.8% | 38-0-34 |
| 8 | `Naive PPO` | Sequential PPO Baseline | 818.0 | 51.4% | 37-0-35 |
| 9 | `EWC + KL PPO` | Neural Continual RL (EWC) | 732.5 | 40.3% | 29-0-43 |
| 10 | `Doctrine-FiLM PPO (League)` | Cold-Start Self-Play League | 709.6 | 37.5% | 27-0-45 |
| 11 | `RandomBot` | Uniform Legal Random | -390.4 | 0.0% | 0-0-72 |

**Key takeaway:** Hierarchical **`Qwen3-4B GRPO (Base-KL)`** emerges as the **#1 learned commander overall (`968.1 Elo`, `70.0%` WR)** — outperforming its own underlying `Doctrine-FiLM PPO` Corps executor by **+36 Elo**, while `Doctrine-FiLM PPO` leads all pure neural CL baselines by **+73 to +200 Elo**. Cold-start self-play league (`709.6 Elo`) confirms that injecting weak early snapshots (`upd 15`) dilutes tactical signal relative to warm-start self-play.

![Round-Robin Bradley-Terry Elo Leaderboard](docs/figures/elo_leaderboard.png)

## Quickstart

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

Launch the **Live Interactive *Kriegsspiel* Arena** (play as Human vs. any trained RL checkpoint / `TacticalBot`, or spectate live AI vs. AI matches):

```bash
.venv/bin/python -m clausewitz.server --port 8767
# Open http://127.0.0.1:8767/arena.html  (Replay viewer: http://127.0.0.1:8767/)
```

Or export static replays (bot-vs-bot or from a trained `.pt` checkpoint):

```bash
.venv/bin/python -m clausewitz.replay --checkpoint results/checkpoints/doctrine_conditioned_ppo_seed42.pt
```

Run a single sequential 4-campaign Continual RL experiment or the full 5-method benchmark + figure suite (vectorized for Apple Silicon MPS / CUDA):

```bash
.venv/bin/python -m clausewitz.train \
  --method doctrine_conditioned_ppo \
  --updates-per-theater 60 \
  --rollout-steps 2048 \
  --num-envs 32 \
  --eval-games 20

.venv/bin/python -m clausewitz.benchmark \
  --seeds 42 \
  --updates-per-theater 60 \
  --rollout-steps 2048 \
  --num-envs 32 \
  --eval-games 20
```

Post-train an open-weight **Qwen3** General Staff (*Auftragstaktik*) with Apple Silicon **MLX + LoRA + GRPO + Continual Learning** across all 4 campaigns and 10 historical battle sites, then play against it live in the Arena:

```bash
uv pip install --python .venv/bin/python -e ".[dev,llm]"
.venv/bin/python -m clausewitz.llm.grpo_cl \
  --model mlx-community/Qwen3-1.7B-4bit \
  --method kl_anchored_grpo \
  --steps-per-theater 12 \
  --group-size 4 \
  --board-shape random

.venv/bin/python -m clausewitz.server --port 8767 \
  --llm-model mlx-community/Qwen3-1.7B-4bit \
  --llm-adapter results/llm/adapters/Qwen3-1.7B-4bit_naive_grpo_seed42
```

Run the optional **Vision-Language ablation** (`Qwen3.5-4B-MLX-4bit` via `mlx-vlm`, Text-Only vs. Rendered Fog-of-War Tactical Map + Text across river-crossing and hourglass battle sites):

```bash
uv pip install --python .venv/bin/python -e ".[dev,llm,vision]"
.venv/bin/python -m clausewitz.llm.vision \
  --model mlx-community/Qwen3.5-4B-MLX-4bit \
  --sites aspern_essling friedland berezina jena_auerstedt
```

© 2026 Tyler Malka.
