# Clausewitz II research handoff · 17 December 2026

## Current work

The [research roadmap](ROADMAP.md) is underway. The experiments below ran locally. The campaign engine and victory rule are unchanged. The locked panel 92001–92016 remains unused. The Python suite passed 272 tests and the Node suite passed 122.

1. **[Adaptive opponent benchmark](research/grand/adaptive.md).** The three plan rankings reversed on independent seeds. A tree using the turn-29 view alone scored 80.2% against the screened opponents and 84.9% against new timing variants, compared with 36.1% and 41.7% for the preselected fixed plan. The tree given three observations used only the earlier two and transferred poorly. The later timing study found no improvement over the fixed plan when opponents switched on turn 25 or 29. These are selections among scripts on Waterloo. See the [3,024 archived continuations](research/grand/adaptive-v1.json) and run `node research/grand/adaptive-report.cjs` to refit using only the fit split and reproduce the scores.
2. **[Grand PPO v3](research/grand_ppo/V3.md).** Four arms completed 24 training campaigns, 24 development campaigns and 24 random controls each. All lost as France at Waterloo and on both Austerlitz seats. The controls matched every requested order count in 50 of 96 games. The [pilot archive](research/grand_ppo/results_v3_pilot.json) includes per-game records and trace mismatches. The local checkpoints are under `results/grand_ppo_v3_pilot/`. Development seeds 82001–82004 have now been used for this pilot.
3. **[When to revise at Waterloo](research/grand/review.md).** Both fits improved on the frozen turn-29 rule. Learned timing scored 87.0% and 83.1% against 88.6% and 84.1% for their respective preselected review times. Both paired intervals included zero on the main and dispersed-seed panels. Both policies kept the farm against every reactive opponent. Retain the fixed-time rules. Run `node research/grand/review-report.cjs` to reproduce all comparisons from the [6,048 original](research/grand/review-v1.json) and [2,240 supplementary](research/grand/review-scatter-v1.json) continuations. All these games are now development data.
4. **[The cost of waiting at Papelotte](research/grand/window.md).** The [screen](research/grand/window-screen.json) selected one opening for [7,392 new continuations](research/grand/window-v1.json). Both fits made better late decisions with new observations on the original hidden pair. The gain failed to transfer when the opponents changed four turns later. The simple turn-38 ridge order scored 89.8% overall against 89.6% and 87.5% for learned timing. The two-date ceiling with hindsight was 94.4%. Reproduce with `node research/grand/window-screen.cjs` and `node research/grand/window-report.cjs`. All these seeds are development data.
5. **Next experiment.** Test independent destinations for I Corps and Guard with one later correction. Find hidden opponent pairs the best common early assignment cannot cover. Check the attainable gain on development games before fitting. Preserve the independent discovery arm and keep large VLM and continual-learning runs paused until the compact learner clears the [evaluation criteria](ROADMAP.md#evaluation-contract).

## Earlier audit and baseline results · 16 December 2026

Issue #1 fixes, the 384-game Phase 2 controls and the Grand PPO v2.1 run with 2,547 training campaigns and a 912-game evaluation were completed and archived on 16 December.

---

## Issue #1 Remediation Summary (All Verified in Code & Tests)

1. **Per-episode terrain identity in `PriorKLBuffer` (`research/independent_v2/continual.py`):** Fixed the bug where `shared_board = site_eps[0]["board"]` reused seed `81007`'s terrain for all Austerlitz anchor states. Now stores each episode's own `board`, `seed`, and `terrain_sha256`.
2. **Full-state `MasterAdamW` continuity & 2×2 factorial CL (`train.py`, `continual.py`):** Added `resume_optimizer` support to `V2Session` & `SequentialCLSession`, stage optimizer checkpointing, `replay_only` mode (`CL_MODES = ("naive", "prior_kl", "replay_only", "replay_kl")`), post-acquisition `avg_forgetting` (with legacy `avg_forgetting_incl_pretrain` labeled separately), and exact save/resume next-step unit testing.
3. **Seat-specific collapse & real `staff` order telemetry (`docs/grand/worker.cjs`, `clausewitz/grand.py`, `scenarios.py`, `vec_env.py`, `train.py`, `evaluate.py`):** Fixed terminal `armies` filtering (`!standing` + own-side `brokenAt`), and returned exact engine-issued plans (`issued[s]`) per side from `worker.cjs` so `vs_staff` baseline stop rates reflect actual staff orders instead of dummy zeros.
4. **Disjoint seed panels, weather encoding, pinned PFSP & isolated RNGs (`scenarios.py`, `research/grand_ppo/{obs,vec_env,train}.py`):** Enforced strictly disjoint `train` (`100001+` / `200001+` / `250001+`), `dev` (`82001–82016`), and never-consulted `locked_test` (`92001–92016`) pools; aligned weather vocabulary with `engine.js` (`Damp/Fair/Cloud/Mist/Rain`); pinned PFSP opponents per episode until reset with safe snapshot eviction; isolated per-game/per-seat Torch RNGs; and added cosine LR + `best_val.pt`.
5. **Unified controls, paired differences & exact step accounting (`research/independent_v2/train.py`, `round14_summary.json`):** Added `standing_orders`, `uniform_factors`, and `tempo_matched_random` controls + `paired_difference_summary` + per-game records; fixed R14's logged optimizer step total (`156` actual vs. `168` previously reported); labeled all Dec 15 pre-audit archives and checkpoint-conditional CIs transparently.
6. **12×12 fog-of-war, Arena visibility, benchmark filtering & per-example EWC Fisher (`clausewitz/{obs,llm/prompting,server,replay,benchmark,cl/methods,rl/models,rl/ppo}.py`, `docs/arena.html`):** Versioned strict fog (`v2_strict_fog`) so concealed enemy HP/morale cannot alter `globals[2, 4]` or staff briefings; sent per-seat `vis_units0/1` to `arena.html` and seeded Arena checkpoint `PolicyAgent` generators; enforced strict seed/config filtering in `benchmark.load_reports`; fixed `EWCAnchor` to average squared per-example gradients.

---

## Pre-Audit Historical Baseline Archives (Labeled Clearly)
- `research/grand_ppo/results_v2.json` (`u50` peak `0.2188`, `u160` `0.1458` / `0.1042` on `75001–75004` vs `0.0833` uniform legal control — pre-fix seed overlap, weather vocab, PFSP redraw, either-side collapse label).
- `research/independent_v2/round14_summary.json` (`42` games / `156` logged steps; `0.7500` 4-seed `vs init` [`17W–2D–5L`, Waterloo France `0W–2D–2L`, Coalition stop `23.4%`], `0.0417` `vs staff` — below `0.0833` uniform control).
- `research/independent_v2/cl_{summary,prior_kl_summary,replay_kl_summary}.json` & `final_eval_4seed.json` (Dec 15 exploratory 3-arm runs prior to per-episode terrain cache & full-state Stage-2 resume fixes).

---

## Phase 2 Completed: 384-Game Matched Dev-Panel Re-Evaluation (`research/independent_v2/phase2_dev_controls.json`)

Evaluated all existing checkpoints against cheap controls (`standing_orders`, `uniform_factors`, `tempo_matched_random` at `p_stop=0.05` and `0.27`) on the strictly disjoint 4-seed dev panel `[82001–82004]` (24 games per condition, real `staff` orders, seat-specific `!standing`, isolated RNGs):

1. **The `vs_init` gain was a tempo artifact:** `tempo_matched_random (p_stop=0.05)` beat passive `vlm_init` **`75.00%` (`+4.50` margin)** — statistically outperforming 42-game trained `VLM R14 intact` (`66.67%`, `+1.08`; paired diff **`−8.33%`**, 95% seed-clustered CI `[−14.6%, −2.1%]`; **`−3.42` margin**, CI `[−5.00, −1.83]`).
2. **Aligned 4-seed visual ablation was inconclusive:** `R14 intact` (`66.7%`) vs `shuffled` (`60.4%`, diff `+6.25%` `[−8.3%, +20.8%]`) and `blank` (`56.2%`, diff `+10.42%` `[0.0%, +20.8%]`, margin diff `+0.04`).
3. **External `staff` ranking:** `Grand PPO v2 u160` (`16.67%`, Waterloo `50.0%`) > `tempo_matched_random (0.05)` (`12.50%`) ≈ `Grand PPO v1` (`12.50%`, `lost_org` cut to `25%`) > `uniform_factors` (`10.42%`) > `VLM CL Naive S3` (`8.33%`, `lost_org` cut to `8%`) > `vlm_init` (`4.17%`) > `R4/R8` (`2.08%`) > `R14` (`0.00%`).
4. **Decision gate respected:** Stopped `v2-audit` (`0` active sessions from us; `865.36 CU` remaining) instead of burning 4.5h of GPU on a 2×2 CL rerun of a VLM trainer that loses to random moves at the same stop rate.

---

## Phase 3 Completed: Fixed-Code `Grand PPO v2.1` & 912-Game Unseen Holdout Audit (`research/grand_ppo/results_v21.json`)

Trained `Grand PPO v2.1` (`200` updates / `2,547` campaigns / `307,200` steps on Colab T4 High-RAM; `engine_v2` 5-state weather, seat-specific `!standing` collapse head, Ng et al. public-potential PBRS `pbrs_coef=0.25`, per-seat advantage standardization, cosine LR, per-episode pinned PFSP, disjoint `train [100001–102559]` / `val [82001–82008]` / `holdout [82009–82016]`) and ran a 912-game local holdout + head-to-head benchmark:

1. **Direct head-to-head proves real learned skill (and exposes late-training drift):** On unseen `82009–82016` (48 games each), `v2.1 best_val (u175)` crushed native 4-order uniform random (**`66.67%`**, `CI [58.3%, 74.0%]`, `+1.73` margin, `Austerlitz 75%`, `Leipzig 75%`) and beat pre-fix `v2 u160` deterministically (**`59.38%`**, `CI [52.1%, 64.6%]`, `Leipzig 78.1%`, `0.0% lost_org`), whereas `final u200` degraded head-to-head against both (`43.75%` vs random, `38.54%` vs `v2`).
2. **Unseen holdout vs. built-in `staff` (`82009–82016`, 48 games each):** `v2.1 final u200` (`15.62%`, Waterloo Coalition `87.5%`) > `v2.1 best_val det` (`14.58%`, Leipzig Coalition `37.5%`, **`lost_org 8.3%`**) > `v2 u160 det` (`13.54%`) > `v2.1 best_val stoch` (`12.50%`, **best margin `−5.17`**, `+1.25` margin over `v2` `CI [+0.42, +2.06]`) ≈ `ctrl_tempo_random_matched (0.24)` (`12.50%`, `lost_org 79.2%`) > `v1` (`11.46%`) > `v2 u160 stoch` (`10.42%`) = `ppo_uniform_random_4ord` (`10.42%`) > `uniform_factors` (`9.38%`) > `tempo_005` (`6.25%`) > `standing_orders` (`0.00%`).
3. **Validation selection regression & offensive ceiling diagnosed:** `best_val` jumped to `19.79%` on `82001–82008` (`val`), then regressed to `12.50%` stoch / `14.58%` det on unseen `82009–82016`. Across all 12 holdout policies, **Waterloo France = `0.0%`** and **Austerlitz = `0.0%`** for every trained neural policy — showing pure RL from scratch over a flat `4,096`-hex target head learns strong defense & cohesion (`lost_org: 79% → 2–8%`) but cannot discover coordinated multi-corps offensives against `staff` in ~2.5k episodes.

---

## Historical options considered before the v3 pilot
1. **Option 1 — Break the `staff` ceiling in `Grand PPO v3` (BC warm-start from `staff` + PPO OR hierarchical waypoint/objective target head):** Replace the flat `4,096`-hex target exploration bottleneck either by (a) supervised behavioral-cloning warm-start on `staff` rollouts (train seeds `100001+`) followed by KL-regularized PPO self-play/vs-`staff` fine-tuning, or (b) compressing targets into ~16–24 strategic waypoints (objectives, enemy contacts, corps flanks) so pure RL can discover offensive coordination on Waterloo France & Austerlitz.
2. **Option 2 — Fix the VLM sparse-reward & action-abstraction bottleneck before running 2×2 CL:** Give Qwen-VL the same waypoint/tactical macro-action abstraction + dense public-potential PBRS + stronger non-passive opponents (`tempo_matched_random` / `staff`) so it beats `ctrl_tempo05` on `[82001–82004]` BEFORE spending GPU time on the 2×2 continual-learning factorial (`naive`, `prior_kl`, `replay_only`, `replay_kl`).
3. **Locked Test Panel (`92001–92016`):** Remains 100% untouched for final hypothesis confirmation once a model decisively beats `staff` and all controls on `dev`.

