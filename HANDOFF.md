# Clausewitz II Research Handoff · 14 December 2026 (v2 + Continual Learning Update)

**Next experiment — does Replay + KL anchoring recover Austerlitz forgetting in sequential `Waterloo → Austerlitz → Leipzig` VLM self-play?**

All three tracks launched after the Pilot v1 handoff — Pilot v1 paired evaluation, the `64×64` spatial PyTorch PPO specialist baseline, and `Independent VLM PPO v2` (Rounds 1–8 scaling, matched visual ablations, and the 3×3 sequential continual-learning matrix) — finished cleanly on Google Colab L4 GPUs using `mlx[cuda]` 0.32.5, synced locally, passed all unit tests, and are incorporated into the [interactive learning course](docs/learn.html#grand-audit) (Lessons 20–24, 52 checks).

---

## Summary of Completed Experiments

### 1. Pilot v1 Closeout (`research/independent/pilot_eval_51008.json`)
- Locked seat-swapped evaluation of `51008` vs. `load(511)` across 6 fresh Waterloo pairs (`52001–52006`, 12 games): **`0.375`** (`95% CI [0.208, 0.500]`, margin `−0.92`; `0W–0D–6L` as France, `4W–1D–1L` as Coalition).
- Forensic audit traced degradation to five fixable bugs: per-game fresh `optim.Adam(bias_correction=False)` producing `3.16×` SignSGD shocks on the BF16 vision projector (`6.4×` more projector L2 drift than the random heads despite `4.8×` smaller gradient), summed multi-order `logp` (`−61.78` vs. `−0.63` Stop) dominating gradients, unbaselined seat-confounded rewards on Waterloo, blind `nn.Linear(32, 4096)` target slots, and `~47%` random future-turn scheduling.

### 2. `64×64` Spatial PyTorch PPO Specialist Baseline (`research/grand_ppo/`)
- Built a 12-worker vectorized Node `GrandEnv` (`vec_env.py`), pure-public 30-channel spatial encoder (`obs.py`), and 1.62M-param UNet spatial pointer Actor-Critic with KataGo-style auxiliary margin and collapse heads (`model.py`, `train.py`).
- Trained **764 campaigns** (92,160 steps across Waterloo, Austerlitz, Leipzig). Held-out 36-game evaluation vs. built-in `staff` ([results.json](research/grand_ppo/results.json)):
  - **Waterloo Coalition:** doubled **`0.333 → 0.667`** (`3W–2D–1L`, margin `+1.17`, collapse **`50% → 0%`**).
  - **Collapse rates dropped across every map:** `80.6% → 36.1%` overall (Waterloo `50% → 8.3%`, Austerlitz `91.7% → 25.0%`, Leipzig `100% → 66.7%`).
  - Overall score vs. `staff`: `0.1389 → 0.1667`.

### 3. Independent VLM PPO v2 (`research/independent_v2/`)
- Replaced all five Pilot v1 bottlenecks: persistent FP32-master `MasterAdamW` (`optim.py`) with per-group bias correction + differential LRs (`heads=3e-4`, `lora=1e-4`, `projector=2e-5`) + 6-step projector warmup; `SpatialPointerDecoder` (`qwen.py`) decoding Qwen3.5’s `12×12` visual grid convolutionally onto `64×64`; full-trajectory GAE with Value + Auxiliary Margin heads; per-seat advantage centering; and per-factor clipped PPO over pure self-play (zero `staff` in training).
- **Rounds 1–4 (`round4_summary.json`, 12 games / 48 steps):** Critic `vf_loss` fell `6.2×` (`0.273 → 0.044`), paired eval vs. `init` jumped **`0.375 → 0.625`** (`+1.17` margin; Austerlitz `0.875`, `3W–1D–0L`).
- **Rounds 5–8 (`round8_summary.json`, 24 total games / 96 steps):**
  - **First autonomous win & draw vs. built-in `staff` from pure self-play:** score `0.000 → 0.125`, margin improved **`+2.58` points** (`−7.17` [`−7.83, −6.50`] → **`−4.58`** [`−6.25, −2.75`], non-overlapping 95% CIs), `0%` Waterloo collapses vs. `staff`.
  - **Matched visual ablation (seeds `[75001, 75002]`):** `Shuffled 16×16` collapsed Waterloo Coalition’s holding `stop_rate` (`86.1% → 54.2%`) and lowered Austerlitz (`0.750 → 0.625`); `Blank` dropped Austerlitz to `0.250` and overall margin to `−1.08`.
- **Sequential Cross-Map Continual Learning (`cl_summary.json`, `Waterloo → Austerlitz → Leipzig`, 18 games / 72 steps):**

| After Stage | Waterloo (Score / Margin) | Austerlitz (Score / Margin) | Leipzig (Score / Margin) |
| :--- | :---: | :---: | :---: |
| **1. Waterloo** (6g) | `0.500` (`−2.25`) | **`0.875` (`+4.25`)** *(zero-shot FWT)* | `0.500` (`−0.50`) |
| **2. Austerlitz** (+6g) | `0.500` (**`+1.75`**) *(+4.00 BWT)* | **`1.000` (`+4.75`, 4W–0L)** | `0.250` (`−2.00`) |
| **3. Leipzig** (+6g) | `0.500` (`−0.75`) | **`0.625` (`−1.75`)** *(−0.375 forgot)* | **`0.750` (`+0.50`)** |

  - Summary CL metrics: **`Immediate = 0.750`**, **`Final = 0.625` (`CI [0.50, 0.79]`)**, **`Avg Forgetting = 0.1875`**, **`BWT = −0.1875`**, **`FWT = +0.0625`**.

---

## Local Checkpoints & Reproduction

Local binary tensors stay untracked under `results/`:
- `results/grand_ppo/grand_ppo.pt`
- `results/independent_v2/init.safetensors`, `final.safetensors` (R4), `final_r8.safetensors` (R8, SHA-256 `0d57b0bf5b6f07772367df78e1cfafba8137e02f01ec0c11776bb7225d95b685`)
- `results/independent_v2_cl/stage_1_waterloo.safetensors`, `stage_2_austerlitz.safetensors`, `stage_3_leipzig.safetensors`

Run all unit & data-integrity checks locally:
```sh
.venv/bin/python -m pytest -q tests/test_independent.py tests/test_grand_ppo.py tests/test_independent_v2.py tests/test_learning.py
```

---

## Proposed Next Experiments
1. **Replay + KL-Anchored Sequential Continual Learning (`Waterloo → Austerlitz → Leipzig`):** Run a matched 18-game arm (same seeds `81001–81018`) mixing 1 replay game from prior maps per round + a KL anchor to the prior stage’s policy logits, and compare directly against `research/independent_v2/cl_summary.json` to measure how much of the `−0.375` / `−6.50` Austerlitz forgetting is recovered while preserving Leipzig’s `+0.50` gain.
2. **Scale Joint v2 to 60–100+ Games With a Frozen Opponent Pool:** Swap prior checkpoints into the single loaded model for ~1/3 of training games (zero extra VRAM) to prevent Leipzig self-play cycling and push win rate vs. built-in `staff` from `0.125` toward `0.500+`.
3. **Interactive Course & Browser Replay Polish:** Open `docs/learn.html#grand-audit` to step through Lessons 20–24 and all 52 practice checks; consider adding a `64×64` replay viewer widget embedded directly in Lesson 23/24 once v2 plays full games against `staff`.
