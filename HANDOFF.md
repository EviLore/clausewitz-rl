# Clausewitz II Research Handoff · 16 December 2026 (3-Arm CL, PFSP v2.1 & 4-Seed Update)

**Next experiment — break the self-play tempo trap (mix stronger/diverse opponents or visual/KL anchor into `v2.1` + add cosine LR & best-checkpoint tracking to `Grand PPO v2`).**

All five blocks of the autonomous Colab GPU research sprint (`Grand PPO v2`, `CL Arm A: Prior-KL`, `CL Arm B: Equal-Budget Replay + Prior-KL`, `Joint v2.1 + PFSP R9→14`, and high-power 4-seed + external `vs_staff` evaluation) finished cleanly on Colab L4 & G4 GPUs using `mlx[cuda]` 0.32.5, synced locally, stopped our VM cleanly, passed the full pytest suite, and are integrated into the [interactive learning course](docs/learn.html#forgetting-fix) (Lessons 20–25, 27 lessons / 54 checks).

---

## Summary of Completed Experiments

### 1. `64×64` Spatial PyTorch PPO v2 (`research/grand_ppo/results_v2.json`)
- Upgraded to **`max_orders=4`** (running the `64×64` UNet once per turn) + **PFSP warm-start** (`self_play_start=0.65 → 0.30`) over **2,037 campaigns** (`245,760` steps, 160 updates, 48-game locked eval vs. `staff`).
- **Peak overall vs. `staff` (`u50`, 635 eps):** **`0.2188`** (margin `-5.06`), unlocking our **first Austerlitz breakthroughs (`0.094`, both France `0.125` and Coalition `0.062`)**.
- **Peak Waterloo Coalition (`u100`):** **`0.875`** (`7/8` wins vs. `staff`; Waterloo `0.438`). **Peak Leipzig (`u125`):** **`0.219`** (`France 0.312`; overall `0.1979`).
- **Late-stage oscillation (`u160`):** Settled at `0.1458` under constant `lr=3e-4` as `staff` share rose to 70% — clear signal to add cosine LR decay + best-checkpoint saving.

### 2. Three-Arm Equal-Budget Sequential Continual Learning (`research/independent_v2/final_eval_4seed.json`)
All three arms share the **exact same Stage-1 Waterloo checkpoint** (`sha256=5a224f0e...`) and **strictly equal 18-game / 72-step budget** (`seeds 81001–81018`):

| CL Arm | 2-Seed Final `W / A / L` | 2-Seed Forgetting / BWT / FWT | **4-Seed Final `vs init`** (`24g`) | **4-Seed Austerlitz** | **External `vs staff`** (`12g`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive** (`6W→6A→6L`) | `0.50 / 0.625 / 0.75` (`0.625`) | `0.1875 / -0.1875 / +0.0625` | `0.4375` (`-1.92`) | `0.312` (`-3.88`) | **`0.2083`** (`-5.58`, `W=0.375`, `L=0.250`) |
| **Arm A: Prior-KL** (`kl=0.20`, 48 states/map, 0 replay) | `0.50 / 1.00 / 0.125` (`0.542`) | **`0.0000 / 0.0000 / +0.1250`** | `0.4167` (`-0.83`) | **`0.562` (`+1.00`)** | `0.1667` (**`-5.17` best CL margin**) |
| **Arm B: Replay + Prior-KL** (`kl=0.15`, `6W→4A2W→4L1W1A`) | `0.50 / 0.50 / 0.75` (`0.583`) | `0.1875* / 0.0000 / +0.1250` | **`0.5000` (`-0.29`)** | **`0.625` (`+1.00`)** | `0.0833` (`-6.50`) |

- **Exact stability–plasticity frontier:** `Prior-KL (kl=0.20)` eliminated 2-seed forgetting (`0.0000`) and lifted 4-seed Austerlitz by `+4.88` margin (`0.312 / -3.88 → 0.562 / +1.00`) with zero extra VRAM or rollouts, at the cost of stiff Stage-3 Leipzig learning (`0.125`). `Replay + Prior-KL (kl=0.15)` broke that rigidity (Leipzig `0.750 / +4.00` on 2-seed) and won **#1 4-seed overall CL retention (`0.5000`, Austerlitz `0.625 / +1.00`)**.
- **Curriculum tempo bonus vs. `staff`:** `CL Naive` (`~27%` stop rate, `~1.28` orders/turn) hit **`0.2083` vs. `staff`** (Waterloo Coalition `0.750`, Leipzig France `0.500`) after only 18 pure self-play games and zero `staff` exposure — matching `Grand PPO v2`'s peak (`0.2188`) with 35× fewer games!

### 3. Joint `v2.1 + PFSP` Scaling & The Self-Play Tempo Trap (`research/independent_v2/round14_summary.json`)
- Resumed from `final_r8.safetensors` for Rounds 9–14 (`42` total campaigns / `168` steps) with rollout-only PFSP over `[init, R4, R8, R10, R12]`.
- **4-Seed Locked Eval vs. `init` (`[75001–75004]`, 24 games):** **`0.7500`** (`95% CI [0.625, 0.875]`, margin **`+2.75`**, `CI [+0.88, +4.54]`) — beating `init` across every map (**Waterloo `0.625`** including first French wins/draws `0.250`, **Austerlitz `0.750`**, **Leipzig `0.875`** with Side 1 jumping `0.000 → 0.750`), holding across both seed halves (`0.875` on `75001–75002`, `0.625` on `75003–75004`).
- **Self-Play Tempo Trap (Diagnosed by Visual Ablation + `vs_staff`):** `R14` pushed `stop_rate` down to `1–7%` (`1.84–1.96` orders/turn), overwhelming passive `init` even on **`blank` (`0.750`, `+3.00`)** and **`shuffled` (`0.833`, `+3.00`)** boards while regressing to **`0.0417` (`-6.21`)** against coordinated `staff`. Internal self-play Elo diverged from out-of-distribution tactical strength — demonstrating why external benchmarks, visual ablations, and 4+ seed evaluation are all mandatory.

---

## Local Checkpoints & Reproduction

Local binary tensors stay untracked under `results/`:
- `results/grand_ppo/grand_ppo.pt` & `results/grand_ppo_v2/grand_ppo_v2.pt`
- `results/independent_v2/init.safetensors`, `final.safetensors` (R4), `final_r8.safetensors` (R8), `final_r14.safetensors` (R14)
- `results/independent_v2_cl/stage_{1,2,3}_*.safetensors` (Naive)
- `results/independent_v2_cl_pkl/stage_{2,3}_*.safetensors` & `waterloo_kl_buffer.pkl` (Prior-KL)
- `results/independent_v2_cl_rkl/stage_{2,3}_*.safetensors` (Replay + Prior-KL)

Run all unit & data-integrity checks locally:
```sh
.venv/bin/python -m pytest -q tests/test_independent.py tests/test_grand_ppo.py tests/test_independent_v2.py tests/test_learning.py tests/test_grand.py
```

---

## Proposed Next Experiments
1. **Cure the Self-Play Tempo Trap in `v2.2`:** Keep `Prior-KL` gentle (`kl_coef=0.08–0.10`) or add a stop-rate/entropy regularizer + stronger League opponents (e.g., seeding `CL Naive Stage 3` and `Grand PPO v2 u50` — or a pure-RL stronger self-play curriculum — into the PFSP pool) so high-tempo order spam gets punished instead of rewarded.
2. **Adaptive KL Annealing for Continual Learning (`kl_coef: 0.20 → 0.10` or per-factor KL):** Combine `Prior-KL`'s zero forgetting on Austerlitz with `Replay+Prior-KL`'s Stage-3 Leipzig plasticity by annealing `kl_coef` down in Stage 3 (when 2 maps compete in the buffer) or applying KL only to `target` & `mode` while keeping `kind` flexible.
3. **Stabilize `Grand PPO v2`:** Add cosine LR decay (`3e-4 → 3e-5`), best-eval checkpoint saving, and a 50/50 PFSP floor (`self_play_end=0.50`) so `Grand PPO v2` locks in and builds past its `0.2188` u50 / `0.875` Waterloo Coalition peaks.
