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

## Next Steps (In Exact Audit Order)
1. **Zero-training matched re-evaluation of existing checkpoints on clean disjoint dev panel (`82001–82006`):** Compare `init`, `R4`, `R8`, `R14`, all 3 CL Stage-3 checkpoints, and `Grand PPO v1/v2` (using `legacy_weather=True` for old `.pt` files) against `staff`, `standing_orders`, `uniform_factors`, and `tempo_matched_random` (matched to R14's stop rate), plus aligned intact/shuffled/blank ablations on identical keys.
2. **Clean 2×2 Factorial Continual Learning Rerun (`Naive`, `Prior-KL(0.15)`, `Replay-only`, `Replay+Prior-KL(0.15)`):** Branch all 4 arms from one full-state `(weights + MasterAdamW)` Stage-1 cut with fixed per-episode `PriorKLBuffer`, equal `kl_coef`, and identical dev-panel evaluation at every stage.
3. **Final locked test panel (`92001–92016`):** Only consult once after model/method decisions are frozen.

