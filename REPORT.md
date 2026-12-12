# CLAUSEWITZ-RL: Technical Report

**Continual Reinforcement Learning, Open-Weight MLX LoRA-GRPO, and Vision-Language Strategy in a Digital *Kriegsspiel***

*Author: Tyler Malka · Platform: Single Apple M1 Max (32 GB) · PyTorch MPS + Apple MLX*

---

## Abstract

We present **CLAUSEWITZ-RL**, a 12×12 Fog-of-War Napoleonic operational wargame grounded in Carl von Clausewitz's *On War* (*Vom Kriege*, 1832) and Reisswitz's 1824 Prussian *Kriegsspiel*, designed as a unified testbed for **Continual Reinforcement Learning (CRL)**, **two-level *Auftragstaktik* hierarchical LLM/VLM command**, and **on-device Apple Silicon MLX LoRA-GRPO**. Across **4 shifting operational campaigns** (*Schwerpunkt → Kleinkrieg → Nebel & Vedettes → Kulminationspunkt*) and **10 point-symmetric historical battle-site topologies**, we evaluate 12 commanders spanning hand-crafted heuristics, 5 neural Continual RL algorithms (3 seeds, ~7.4M steps), two-stage AlphaGo-style RL, open-weight language models (`Qwen3-1.7B`, `Qwen3-4B`), and multimodal Vision-Language Models (`Qwen3.5-4B`).

Our five principal empirical findings are:
1. **Hierarchical *Auftragstaktik* decisively dethrones our hand-crafted heuristic (`1000 Elo` → `#3`).** In a 444-game, 12-commander Bradley-Terry Elo tournament across all 4 campaigns and 10 battle sites, **`🧠 Qwen3-4B GRPO (Base-KL)`** paired with **`🏆 Champion PPO`** dominates at **`1209.5 Elo` (`86.4%` WR, `38W–6L`)**, adding **`+229.2 Elo`** over standalone `Champion PPO` (`980.3 Elo`). **`👁 Qwen3.5-4B Vision VLM`** takes `#2` at **`1010.3 Elo` (`65.9%` WR)**.
2. **KL-safe trust-region League RL surpasses its imitation teacher by `+16.4%` WR.** Two-stage **`🏆 Champion PPO`** (`HexPolicyNet`, `d=128`, 3 Transformer layers, FiLM doctrine conditioning) distills multi-doctrine fundamentals to `46.9%` WR vs. `TacticalBot`, then improves via KL-safe PPO (`target_kl=0.015`) + WR-gated Self-Play League to **`63.3%` WR across 192 out-of-sample games**, beating `TacticalBot` on every single campaign (`70.8%` *Schwerpunkt*, `66.7%` *Kleinkrieg*, `61.5%` *Nebel*, `54.2%` *Kulminationspunkt*).
3. **Replay vs. Doctrine-FiLM trade-off in from-scratch Neural Continual RL (`n=3` seeds).** Across 15 sequential runs, **`🔁 Replay PPO`** achieves the best retention (`0.496 ± 0.075` Final WR, lowest forgetting `0.050 ± 0.071`), while **`🎛 Doctrine-FiLM PPO`** achieves the strongest immediate mastery (`0.442 ± 0.012`) and zero-shot Forward Transfer (`+0.383 ± 0.119`). Classic **`⚓ EWC + KL`** suffers negative backward transfer (`-0.050`) due to weight rigidity.
4. **Visual Fog-of-War maps deliver massive choke-point gains for VLMs.** Providing `Qwen3.5-4B` with rendered top-down hex maps improves zero-shot win rate by **`+53.8%` relative** (`26.0% → 40.0%`) across 100 choke-point games—doubling win rate on *Aspern-Essling* river bridges (`25% → 50%`) and tripling it on *Friedland* (`20% → 60%`).
5. **Zero-memory Base+Prior KL anchoring stabilizes MLX LoRA-GRPO, while frozen-vision VLMs exhibit *Visual Grounding Drift*.** On `Qwen3-1.7B`, MLX LoRA-GRPO yields a **`+20.8%`** surge with positive backward transfer; on `Qwen3.5-4B`, language-only LoRA-GRPO improves Text-Only (`31.2% → 37.5%`, `BWT +0.167`) while naive language-adapter updates under a frozen vision tower degrade visual grounding (`56.2% → 25.0%`), motivating our controlled grounded-VLM mitigation study.

---

## 1. Environment Design: Clausewitzian Operational Mechanics

`clausewitz-rl` models five Napoleonic arms (**Line Infantry `INF`**, **Heavy Cuirassiers `CAV`**, **Gribeauval Artillery `ART`**, **Hussar Vedettes `HUS`**, and **Tirailleurs `TIR`**) on a point-symmetric `12×12` hex grid (`144` spatial hexes + `HOLD` = `145` discrete actions). Each action is masked to exact legal moves, legal spotted attacks, and `HOLD` (*Le Carré* Infantry Square / morale rally).

### Four Sequential Continual Learning Campaigns

| Stage | Campaign | Core *On War* Concept | Key Parameter Shift |
| :---: | :--- | :--- | :--- |
| **C1** | **`schwerpunkt`** *(1805)* | Mass at the decisive point | Open plains (`8%` cover), low friction (`4%`), long supply (`9` hex), Heavy Cav + Artillery |
| **C2** | **`kleinkrieg`** *(Villages)* | Defense as the stronger form | `44%` cover (`0.45×` def), Cav stalls (`0.40×` atk, cost `3`), Squares (`0.35×` vs Cav) |
| **C3** | **`nebel_vedettes`** *(1806)* | Fog of War & moral forces | `-1` base vision, `1.40×` morale shock, `1.40×` flanking, `1.60×` pursuit vs Shaken |
| **C4** | **`kulminationspunkt`** *(1812)* | Culminating point & Friction | `18%` base courier friction, short culmination (`4` hex), `1.6 HP/t` out-of-supply attrition |

### Ten Historical Battle-Site Geometries

To prevent spatial overfitting to a rectangular grid, `clausewitz/maps.py` generates point-symmetric topologies spanning open plateaus (*Austerlitz*), alpine gorges (*Somosierra* `12×6`), shallow ridge fronts (*Waterloo* `8×12`), redoubts (*Borodino* `10×10`), river bridge crossings (*Aspern-Essling*, *Berezina*), river-bend bottlenecks (*Friedland*), octagonal flanks (*Leipzig*), split valleys (*Jena-Auerstedt*), and oblique plains (*Wagram*).

---

## 2. Architectures & Continual Learning Methods

### 2.1 Tactical Corps Network (`HexPolicyNet`)
Observations are rotated 180° into a canonical egocentric frame (friendly HQ always south, enemy HQ always north) with `31` spatial channels (`12×12`), `16` global scalars, and a `17`-dim normalized Clausewitzian doctrine vector:
- **Encoder:** `3×3` Conv stem + 2 Residual GroupNorm blocks → `144` hex tokens + learned 2D positional embeddings + projected globals → **optional FiLM modulation** (`tokens = tokens * (1 + γ(d)) + β(d)`, zero-initialized) → `2–3` full-board Multi-Head Self-Attention Transformer layers (`4` heads).
- **Heads:** Per-hex pointer logit head (`[B, 144]`), pooled + active-unit `HOLD` logit head (`[B, 1]`), invalid-action masking (`-1e4`), and pooled Actor-Critic Value head `V(s)`.

### 2.2 Two-Level *Auftragstaktik* General Staff (`LLM/VLM → PPO`)
Once per friendly turn, an open-weight Apple MLX model (`Qwen3-4B-4bit` or `Qwen3.5-4B-MLX-4bit`) reads a structured Fog-of-War briefing (plus a rendered `100 dpi` hex-map PNG for the VLM) and emits `<think>...</think><order>{"posture", "sector", "priority"}</order>`. A deterministic mission-bias function translates the operational directive into additive logit biases over the masked `HexPolicyNet` Corps executor, cleanly separating strategic intent from hex-level micro-tactics.

---

## 3. Experimental Results

### 3.1 Cross-Paradigm 12-Commander Round-Robin Elo Tournament (444 Games)

All 12 commanders competed in balanced side-swapped pairings cycled across all 4 campaigns and randomized across all 10 battle sites, rated via order-independent L2-regularized Bradley-Terry MLE anchored at `TacticalBot = 1000 Elo`:

| Rank | Commander | Paradigm | Elo | Overall WR | W-D-L |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **1** | **🧠 `Qwen3-4B GRPO (Base-KL)`** | Hierarchical LLM Staff → Champion PPO | **1209.5** | **86.4%** | **38-0-6** |
| **2** | **👁 `Qwen3.5-4B Vision VLM`** | Hierarchical Vision VLM → Champion PPO | **1010.3** | **65.9%** | **29-0-15** |
| **3** | 🧭 `TacticalBot` | Hand-Crafted Heuristic Anchor | **1000.0** | 67.5% | 54-0-26 |
| **4** | **🏆 `Champion PPO (FiLM+Replay+League)`** | Distill → KL-Safe League RL (10-Site) | **980.3** | **65.0%** | **52-0-28** |
| 5 | 🧬 `CBP / S&P PPO` | Neural Continual RL (ReDo) | 937.4 | 59.4% | 47-1-32 |
| 6 | 🔁 `Replay PPO` | Neural Continual RL (Replay) | 881.5 | 51.9% | 41-1-38 |
| 7 | 🌱 `Naive PPO` | Sequential PPO Baseline | 867.5 | 50.0% | 40-0-40 |
| 8 | 🎛 `Doctrine-FiLM PPO` | Neural Continual RL (FiLM) | 858.2 | 48.8% | 39-0-41 |
| 9 | 🗺 `Doctrine-FiLM PPO (10-Sites)` | Multi-Shape Continual RL | 839.3 | 46.2% | 37-0-43 |
| 10 | ⚓ `EWC + KL PPO` | Neural Continual RL (EWC) | 810.4 | 42.5% | 34-0-46 |
| 11 | 🏟 `Doctrine-FiLM PPO (League)` | Cold-Start Self-Play League | 790.5 | 40.0% | 32-0-48 |
| 12 | 🎲 `RandomBot` | Uniform Legal Random | -345.5 | 0.0% | 0-0-80 |

![Round-Robin Bradley-Terry Elo Leaderboard](docs/figures/elo_leaderboard.png)

**Key Takeaways:**
- **Super-Heuristic Pure RL Gain (`🏆 Champion PPO`):** Stage-1 multi-doctrine distillation across 32,000 expert decisions reached `99.1%` top-1 action match and `46.9%` WR vs. `TacticalBot`. Stage-2 KL-safe trust-region PPO (`target_kl=0.015`, Cosine LR, WR-gated League) surged **`+16.4%`** to **`63.3%` WR across 192 out-of-sample games** (`70.8%` *Schwerpunkt*, `66.7%` *Kleinkrieg*, `61.5%` *Nebel*, `54.2%` *Kulminationspunkt*) and defeated `TacticalBot` `5–3` head-to-head in the tournament.
- **Massive Hierarchical Synergy (`+229.2 Elo`):** Steering `Champion PPO` with `Qwen3-4B GRPO` General Staff directives swept standalone `Champion PPO` `4–0`, defeated `TacticalBot` `3–1`, and defeated `Qwen3.5-4B Vision VLM` `3–1` to reach **`1209.5 Elo`**.

---

### 3.2 3-Seed × 5-Method From-Scratch Neural Continual RL Benchmark (~7.4M Steps)

Each method trained sequentially (`C1 → C2 → C3 → C4`) from random initialization across seeds `{42, 43, 44}` (`60` updates × `2,048` steps/theater, `num_envs=32`):

| Method | Final Avg WR | Immediate WR | BWT | Forgetting | Forward Transfer | Dormant (C4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **🔁 `replay_ppo`** | **0.496 ± 0.075** | 0.412 ± 0.077 | **+0.111 ± 0.119** | **0.050 ± 0.071** | +0.317 ± 0.041 | 36.5 ± 4.9% |
| **🎛 `doctrine_conditioned_ppo`** | **0.479 ± 0.091** | **0.442 ± 0.012** | +0.050 ± 0.106 | 0.078 ± 0.069 | **+0.383 ± 0.119** | 32.7 ± 6.2% |
| 🧬 `cbp_ppo` | 0.429 ± 0.024 | 0.350 ± 0.044 | +0.105 ± 0.091 | 0.072 ± 0.051 | +0.278 ± 0.070 | 37.5 ± 1.3% |
| 🌱 `naive_ppo` | 0.396 ± 0.072 | 0.346 ± 0.056 | +0.067 ± 0.167 | 0.072 ± 0.067 | +0.300 ± 0.027 | 39.6 ± 2.9% |
| ⚓ `ewc_kl_ppo` | 0.342 ± 0.041 | 0.379 ± 0.016 | -0.050 ± 0.036 | 0.100 ± 0.024 | +0.289 ± 0.091 | **32.2 ± 1.8%** |

![Continual RL Metrics Comparison](docs/figures/cl_metrics_comparison.png)

---

### 3.3 Open-Weight Apple MLX LoRA-GRPO Scaling (`Qwen3-1.7B` → `Qwen3-4B`)

Using verifiable wargame rollout rewards (Dr. GRPO without length-bias distortion) on Apple Silicon MLX:
- **`Qwen3-1.7B-4bit` (`+20.8%` surge):** Untrained zero-shot `33.3%` → `kl_anchored_grpo` **`54.2%`** Final WR (`BWT +0.222`, forgetting `0.000`).
- **`Qwen3-4B-4bit` (Base+Prior KL Anchoring):** Strong zero-shot priors (`50–65%`) degrade under naive GRPO or prior-only KL (`37.5%`), whereas zero-memory **Base+Prior KL anchoring (`base_kl_grpo`)** preserves alignment and reaches **`50.0%`** post-CL WR while winning **`1209.5 Elo`** in full tournament play.

![Qwen3-4B GRPO Comparison](docs/figures/qwen3_4b_grpo_comparison.png)

---

### 3.4 Vision vs. Text Ablation & Continual VLM-GRPO (`Qwen3.5-4B-MLX-4bit`)

- **100-Game Choke-Point Zero-Shot Ablation (`6` sites):** Providing a rendered Fog-of-War hex map lifts win rate from `26.0%` (Text-Only) to **`40.0%`** (**`+53.8%` relative**), with the largest jumps on geometric bottlenecks: *Aspern-Essling* river bridges (`25% → 50%`) and *Friedland* hourglass (`20% → 60%`).
- **Continual VLM-GRPO & *Visual Grounding Drift*:** Across 4 sequential campaigns on randomized 10 sites, `Qwen3.5-4B` started **+25.0% ahead with Vision (`56.2%` vs. `31.2%`)**. Standard language-backbone LoRA-GRPO (`lora_layers=8`, `lr=4e-6`, `base_kl=0.10`) boosted Text-Only (`31.2% → 37.5%`, `BWT +0.167`, `0.0%` forgetting), while Vision+Text drifted down to `25.0%` as language-only updates desynchronized cross-modal attention from the frozen `vision_tower`.
- **Grounded VLM Mitigation (`grounded_vlm_grpo`):** Under identical seeds, corps checkpoint, and randomized 10-site protocol, restricting LoRA to the top 4 layers (`rank=4`, `scale=4.0`, `lr=1.5e-6`, leaving early/mid visual fusion layers frozen) with positive-outcome gating (`max_reward ≥ 0.2`), visual experience replay (`0.35`), and strong Base-KL (`0.25`) reduced gradient norms `10×` (`0.0025–0.013` vs. `0.03–0.15`), lifted per-stage **Immediate Avg WR by `+12.5%` (`25.0% → 37.5%`)**, improved Forward Transfer (`-0.333 → -0.250`), recovered to `43.8%` after C2 (*Kleinkrieg* `75%`) and `37.5%` after C3, and achieved `50%` on C4 *Kulminationspunkt* (vs. `0%` baseline)—yet still dropped to `25.0%` final WR (losing *Schwerpunkt* `75% → 0%`). This rules out noisy negative updates or deep-layer drift as the sole cause: **language-only LoRA-GRPO beneath a frozen `vision_tower` + frozen `mm_projector` inherently incurs a Visual Grounding Drift tax**, whereas keeping the zero-shot VLM frozen atop **`🏆 Champion PPO`** achieves **`1010.3 Elo` (`#2` overall, beating `TacticalBot`)**.

| `Qwen3.5-4B` Continual GRPO Condition | Zero-Shot WR | Immediate WR | Stage 2 / 3 WR | Final Post-C4 WR | BWT | FWT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Text-Only** (`outcome_base_kl_grpo`) | 31.2% | 25.0% | 31.2% / 31.2% | **37.5%** | **+0.167** | **+0.083** |
| **Vision+Text Baseline** (`outcome_base_kl_grpo`, LoRA-8) | **56.2%** | 25.0% | 37.5% / 31.2% | 25.0% | 0.000 | -0.333 |
| **Vision+Text Grounded** (`grounded_vlm_grpo`, Top-4 + Replay + Pos-Gate) | **56.2%** | **37.5%** | **43.8% / 37.5%** | 25.0% *(C4 `50%`)* | -0.167 | -0.250 |

![Qwen3.5-4B Continual VLM-GRPO](docs/figures/vlm_continual_grpo_comparison.png)

---

## 4. Interactive Command & RL Platform

Beyond offline benchmarks, `clausewitz-rl` ships a zero-overhead interactive browser workstation (`docs/arena.html`, `docs/index.html`, `docs/benchmarks.html`):
- **Split-Workspace Live Arena:** Docked Command & RL Lab open by default alongside the 1824 Prussian cartographic hex board, streaming live `HexPolicyNet` Critic Value `V(s)`, Policy Entropy `H(π)`, Top-3 action probability bars, Operational Trajectory SVG, General Staff `<think>` directives, and the 12-commander Elo leaderboard.
- **Zero-Install Browser Demo (`docs/standalone_engine.js`):** Automatically falls back to a complete client-side JS Kriegsspiel engine + `TacticalBot` on static hosts (GitHub Pages) while unlocking all local PyTorch checkpoints and MLX LLMs/VLMs when launched via `clausewitz-arena --port 8767`.

---

## 5. Reproducibility

```bash
# Install
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,llm,vision]"

# 1. Train Two-Stage Champion PPO (M1 Max MPS)
.venv/bin/python -u -m clausewitz.rl.champion --device mps --seed 42

# 2. Run 12-Commander Round-Robin Elo Tournament
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv/bin/python -u -m clausewitz.elo \
  --games-per-pair 8 --include-llm --include-vlm --llm-games-per-pair 4 --board-shape random

# 3. Run Grounded Continual VLM-GRPO Mitigation (Qwen3.5-4B MLX)
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv/bin/python -u -m clausewitz.llm.vlm_grpo_cl \
  --model mlx-community/Qwen3.5-4B-MLX-4bit --method grounded_vlm_grpo \
  --lora-rank 4 --lora-layers 4 --lora-scale 4.0 --lr 1.5e-6 --min-max-reward 0.2

# 4. Launch Interactive Live Arena
.venv/bin/clausewitz-arena --port 8767
```

---

*© 2026 Tyler Malka. All rights reserved.*
