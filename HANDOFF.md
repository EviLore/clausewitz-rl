# Clausewitz II Research Handoff · 16 December 2026 (Issue #1 Audit Remediation + Re-Eval Plan)

**Active focus — all Issue #1 code, measurement, fog-of-war, and archive-accounting defects are now fixed and unit-tested (`259` Python + `69` JS tests); next up are zero-training matched checkpoint re-evaluations against cheap controls (`standing`, `uniform`, `tempo_matched_random`) and a clean 2×2 factorial CL rerun.**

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

## Next Steps (Decision Options)
1. **Option A — Validate fixed-code `Grand PPO v2.1` (~40 min on G4):** Run our fixed PyTorch spatial PPO (real 5-state weather, seat-specific `!standing` collapse target, disjoint `100001+` train / `82001–82008` val / `92001+` test pools, per-episode pinned PFSP, cosine LR, `best_val.pt`) to establish a strong neural baseline that decisively beats `ctrl_tempo05` and `staff` across all 3 maps.
2. **Option B — Fix VLM sparse-reward bottleneck before running 2×2 CL:** Replace passive `vlm_init` self-play with stronger/tempo-matched pool opponents (including `tempo_matched_random` so stop-rate gaming cannot win!), add dense turn-by-turn objective/readiness shaping or compressed tactical action abstraction, and require beating `ctrl_tempo05` on `[82001–82004]` BEFORE running the 2×2 continual-learning factorial (`naive`, `prior_kl`, `replay_only`, `replay_kl`).
3. **Locked Test Panel (`92001–92016`):** Remains 100% untouched for final confirmation once a candidate clears Option A or B on `dev`.

