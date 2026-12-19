# Which sampled decisions cost v5 its organization?

## Protocol before the factor runs

Use the two frozen demonstration-free v5 PPO checkpoints identified by SHA-256 in [the v5 archive](results_v5.json). Both choose up to four orders each turn. For each of three decisions, either sample from the learned distribution or take its most probable valid action. The decisions are corps or STOP, order mode and waypoint. Keep the normal conditional decoder, so each choice can change all subsequent choices and the course of play. No retraining, demonstrations, simulator lookahead or edits to the engine.

* Run all eight combinations on the previously reported development seeds 82009–82016 against staff with policy seed 101. Replay the two published endpoints as positive controls. Each cell covers both seats on three maps, 48 games per checkpoint. Hold random draws fixed by site, game seed, side, turn, order and decision wherever sampling remains enabled.
* Primary diagnostic is loss of organization. For each decision compare full sampling with forcing just that decision to greedy. Select the largest average reduction across the two checkpoints, breaking ties in decoder order. Also estimate the effect averaged over all four settings of the other decisions. Report match score (1/0.5/0), margin and order frequency alongside collapse.
* Repeat only full sampling, the selected intervention and greedy decoding on 82001–82008 with policy seed 202. These games were used in checkpoint selection. This is a sensitivity check on development data, not a fresh holdout. Require a positive lower endpoint on the reduction in collapse for each checkpoint on this second panel to call it replicated. Report score effects separately. Resample paired whole simulator seeds 5,000 times, preserving all six seats. No inference across training seeds from two fits.
* Keep 92001–92016 sealed. Store per-game results without model weights or private simulator observations. Report failures and simulator cost.

## Exploratory follow-up after inspecting the screen

Both checkpoints issued zero orders as France at Waterloo whenever corps selection was greedy on the screen. Check the first order of each turn on this seat across both development panels. Replay greedy decoding, record whether a corps was legal and whether the combined probability of all legal corps exceeded STOP. Test two changes to the first order only, leaving all later decisions greedy.

* **Group** the decision into STOP versus any corps, breaking ties in favor of STOP. When continuing, take the most probable corps.
* **Require** the most probable legal corps whenever available. This tests whether increasing activity alone is sufficient.

Compare actual orders, standing, margin and match score with unmodified greedy decoding. This follow-up is exploratory, uses the same data and does not enter selection or the replication test above.

## Results

**The corps/STOP intervention failed the replication criterion.** Both fits collapsed less often on both panels. The repeat interval for fit 137 includes zero and the match-score estimate changed sign. At Waterloo, keeping the French army standing often meant issuing no orders and losing. Keep the existing v5 evaluation modes and report inactivity alongside survival.

### Screen

All four published endpoints matched the [v5 archive](results_v5.json) on every reported summary field. Each row shows the result when changing one decision to greedy while continuing to sample the other two. The marginal columns average the reduction in collapses over all four settings of the other two decisions. Positive differences favor the intervention. The screen selected corps/STOP by a pooled reduction of 25 games across 96 matched games.

| Greedy decision | Fewer collapses, fit 42 | Fit 137 | Total | Marginal, fit 42 | Fit 137 |
|---|---:|---:|---:|---:|---:|
| Corps or STOP | 11 | 14 | 25 | 28.1 pp | 16.1 pp |
| Order mode | 3 | 13 | 16 | 16.7 pp | 9.9 pp |
| Waypoint | 0 | 5 | 5 | 6.3 pp | 3.6 pp |

### Matched effects for the selected decision

Each entry for collapses and match points is a total out of 48 games. Arrows go from sampling everything to greedy corps/STOP with sampled modes and waypoints. Intervals are paired 95% bootstrap intervals in percentage points. Only the repeat was used to assess replication. The eight simulator seeds per panel give limited precision. The panels also differ in the policy random stream, so shifts between panels cannot be attributed to either source alone.

| Panel | Fit | Collapses | Reduction in pp | Match points | Score gain in pp | Margin | Orders per turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Screen | 42 | 33 → 22 | +22.9 [10.4, 35.4] | 13 → 13 | 0.0 [−15.6, 16.7] | −3.13 → −2.54 | 1.68 → 1.43 |
| Screen | 137 | 32 → 18 | +29.2 [18.8, 39.6] | 9 → 15.5 | +13.5 [2.1, 25.0] | −2.96 → −2.44 | 1.90 → 1.43 |
| Repeat | 42 | 32 → 20 | +25.0 [12.5, 37.5] | 11.5 → 12 | +1.0 [−12.5, 14.6] | −3.08 → −3.52 | 1.70 → 1.33 |
| Repeat | 137 | 28 → 22 | +12.5 [−4.2, 27.1] | 16.5 → 12 | −9.4 [−19.8, 2.1] | −2.21 → −3.17 | 2.11 → 1.51 |

For context, fully greedy decoding earned 19 and 16 points on the screen, then 14.5 and 12 on the repeat. Its collapse counts were 9 and 13, then 20 and 17, respectively. Changing a decision changes future states and choices, so the individual effects need not add up to this endpoint.

### Where the reduction came from

Across both panels and both fits, the selected intervention reduced total collapses from 125 to 82. France at Waterloo accounted for 26 of those 43 fewer collapses. Under full sampling the French policies issued orders in all 32 games, collapsed in 26 and lost all 32. Under greedy corps/STOP they issued **zero orders**, stayed organized and still lost all 32. The remaining five seats accounted for 17 fewer collapses across 160 paired games. These are descriptive counts from the same two fits.

### Waterloo follow-up

Each rule covers 16 development seeds × two checkpoints. The 32 unmodified greedy replays matched the corresponding games in the main study. A turn counts as active if the policy issues any orders.

| First decision each turn | Orders | Active / legal turns | Collapses | W–D–L | Mean margin |
|---|---:|---:|---:|---:|---:|
| Greedy | 0 | 0 / 3,456 | 0 | 0–0–32 | −9.00 |
| Group corps probability | 176 | 67 / 3,396 | 2 | 0–0–32 | −8.66 |
| Require a legal corps | 7,973 | 3,088 / 3,088 | 25 | 0–0–32 | −8.16 |

On the original greedy trajectories the combined probability of acting exceeded STOP in only 63 of 3,456 first decisions, all from fit 42. A legal corps was always available. The rarity of a majority for acting explains why regrouping the logits had little effect. The two modified rules visited different states, so their turn counts and available actions differ. Requiring an order improved the average margin slightly, but never earned a point. These runs test two decoding changes only. They leave the quality of available plans, training incentives and use of memory unresolved.

**Next experiment.** Keep both v6 memory controls and the history scramble. For each French policy, record the first turn with an order, the number of games with no orders, match points and collapse. On a separate training panel, fork the same public decision into STOP and a small set of legal opening plans, then return control to the same frozen policy. Compare terminal points and margin with matched simulator seeds and equal continuation budgets. If the candidate openings improve results, test learning that choice. If they all fail, investigate follow-through before changing the STOP penalty. Keep any search or imitation results separate from zero-search, demonstration-free evaluation.

## Cost and reproduction

The [main archive](results_v5_decode.json.gz) covers 22 cells, 1,056 full games and 126,562 turns. Two workers overlapped on the 48-game repeat cell for fit 137 with greedy corps/STOP. All 5,703 turns yielded identical per-game records, counted once in analysis. The [Waterloo archive](results_v5_waterloo.json) adds 96 games and 10,347 turns, including 32 control replays. Total simulation cost including the overlapping cell was 1,200 games and 142,612 turns. No training updates or search expansions were used.

From the repository root, regenerate the reports directly from the archives and run the checks.

```sh
.venv/bin/python -m research.grand_ppo.v5_decode_report
.venv/bin/python -m research.grand_ppo.v5_waterloo
.venv/bin/python -m pytest -q tests/test_grand_ppo_v5_decode.py
```

To rerun the simulations, use the two original local checkpoints named by `models_holdout` in `results_v5.json` under `results/grand_ppo_v5/`. The runner verifies the engine and checkpoint digests. Use a fresh output path for each new archive.

```sh
.venv/bin/python -m research.grand_ppo.v5_decode --out results/v5_decode_rerun
.venv/bin/python -m research.grand_ppo.v5_decode_report --pack results/v5_decode_rerun --archive results/v5_decode_rerun.json.gz
.venv/bin/python -m research.grand_ppo.v5_waterloo --simulate results/v5_waterloo_rerun.json
```

The sampling mask uses bits 1 for corps/STOP, 2 for mode and 4 for waypoint. A set bit means sample. Thus 7 is full sampling, 6 is the selected intervention and 0 is fully greedy. The main report includes all cell totals, the single-decision and marginal contrasts, and seat-level summaries for these three masks.
