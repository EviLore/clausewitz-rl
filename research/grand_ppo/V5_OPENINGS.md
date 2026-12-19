# Can an opening rescue the French v5 policy at Waterloo?

## Protocol fixed before simulation

The [decoder study](V5_DECODING.md) found zero orders on every greedy Waterloo France trajectory. Test whether a short intervention can produce points when control returns to the original policies. All interventions use hand-authored orders. No result here is a demonstration-free policy score.

Use training seeds 114801–114816, eight at a time, against ordinary staff in the same campaign engine. No checkpoint selection, retraining or extra search. Keep development and locked games out. Start each branch with the same simulator seed and verify equality of the public observation before orders and at handoff across continuations. Play every branch to termination.

All openings wait on turn 1. Cross two independent assignments, based on the objectives and formation choices in the earlier [cycle study](../grand/phase5.md). On turn 2 the farm group (corps numbers 0 and 5) presses La Haye Sainte if enabled. The defense group sends numbers 1 and 2 on turn 2 and 3, 4, 6 and 7 on turn 3 to march to Plancenoit if enabled. The four openings are STOP, farm alone, defense alone and both. No turn exceeds the policy budget of four orders.

From turn 4 use each of four continuations on each opening.

* Return control to the frozen greedy v5 policy fitted with seed 42 or 137, with ordinary public history from the opening.
* Issue no more orders, leaving the existing orders in force.
* Apply a fixed recovery schedule inspired by the earlier challenger. Rest the farm group from turn 10, halt the defense group from turn 12, then have the farm group press for five turns in each nine from turn 29. Apply the same schedule even if the group did not move in the opening. Skip unavailable corps and pending or unchanged orders. Defer any excess over the four-order budget.

Primary contrast is both assignments versus STOP in match points under each frozen continuation. Report paired differences with 95% bootstrap intervals over 5,000 resamples of the 16 simulator seeds. Require positive lower endpoints in both fits to claim an opening benefit. Report margin, organizational collapse, orders after handoff and the full grid. The two scripted continuations distinguish the consequences of an initial assignment from later changes. Interpret their contrasts as exploratory. Reusing the same seeds across cells does not add independent samples.

## Follow-up protocol after the opening comparison

Both policies resumed issuing orders after the combined opening and both lost all 16 games. The fixed schedule won 13. On training seeds 114821–114836, use only the combined opening and compare seven continuations from turn 4. Run each frozen policy alone, each with the script controlling only the farm group, each with the script controlling only the defense group, and a single full-script control.

The frozen policy still decodes its complete four-order sequence from the public view. Give priority to the scheduled group's orders, discard the policy's proposals for that group even when the script is silent, and fill remaining slots in proposal order. Do not resample or issue extra orders. The other group's actions can change as the trajectory changes. This measures the effect of assigning control of an entire group, including suppressed or displaced orders. It cannot identify the effect of any one order. Report all scores, paired differences against each corresponding frozen baseline and collapse counts. These are exploratory results on new training seeds, with no tuning or selection on the panel.

## What happened

**An opening by itself earned no match points under either frozen policy.** The combined opening did get both policies to issue further orders in all 32 games. Every one ended in defeat. The same opening followed by the fixed schedule won 13 of 16 games on the first panel. In the follow-up, assigning either group alone to the schedule narrowed the losing margin. Only the full schedule won games.

### Opening comparison

Each cell gives wins, collapses and mean terminal score margin for 16 games, in that order. There were no draws. The simulator records the margin even for a collapse, which can decide the outcome independently of points.

| Opening | Greedy fit 42 | Greedy fit 137 | No new orders | Fixed schedule |
|---|---:|---:|---:|---:|
| STOP | 0 / 0 / −9.00 | 0 / 0 / −9.00 | 0 / 0 / −9.00 | 0 / 0 / −8.00 |
| Farm | 0 / 7 / −6.19 | 0 / 1 / −8.06 | 0 / 0 / −8.00 | 0 / 0 / −4.38 |
| Defense | 0 / 11 / −6.75 | 0 / 14 / −7.81 | 0 / 0 / −9.00 | 0 / 0 / −2.88 |
| Both | 0 / 8 / −7.50 | 0 / 13 / −7.31 | 0 / 16 / −9.00 | 13 / 2 / +1.81 |

The primary score difference was zero for both fits. Every observed paired difference was zero, so bootstrapping cannot estimate the probability of an unseen win. The primary criterion failed. Relative to STOP, mean margin improved by 1.50 points [0.31, 3.06] for fit 42 and 1.69 [0.00, 3.38] for fit 137. With both assignments the policies issued 2,247 and 1,427 further orders respectively. Under the fixed schedule the combined opening gained 81.25 percentage points [62.5, 100] in match score over STOP, with the same difference against leaving both groups' orders in force.

### Follow-up on separate training games

Each row covers the same 16 additional seeds after the combined opening. The last column compares each partial schedule with its corresponding frozen policy. Both policies proposed their full sequences even when some orders would be filtered out. That distinction matters when interpreting partial control.

| Policy | Group assigned to schedule | W–D–L | Collapses | Later orders | Mean margin | Paired margin gain [95% interval] |
|---|---|---:|---:|---:|---:|---:|
| Fit 42 | Neither | 0–0–16 | 10 | 2,151 | −8.94 | — |
| Fit 42 | Farm | 0–0–16 | 6 | 2,601 | −5.19 | +3.75 [2.75, 4.81] |
| Fit 42 | Defense | 0–0–16 | 2 | 299 | −5.25 | +3.69 [2.19, 5.19] |
| Fit 137 | Neither | 0–0–16 | 14 | 2,126 | −8.38 | — |
| Fit 137 | Farm | 0–0–16 | 8 | 2,214 | −5.13 | +3.25 [1.25, 4.88] |
| Fit 137 | Defense | 0–0–16 | 4 | 361 | −6.00 | +2.38 [0.88, 3.88] |
| Fixed schedule | Both | 9–0–7 | 3 | 700 | −0.44 | — |

The shared full schedule gained 56.25 percentage points [31.25, 81.25] in match score over either frozen policy on the second panel. The full schedule has no neural component and was run once per seed. The game outcome was sensitive to joint control in these tested conditions. This is consistent with a credit assignment problem where a change to one group can improve terminal margin and still yield no win signal. It does not establish that a specific timing mechanism caused the result or that these particular orders are necessary. The two panels share a map and a single opponent. The intervals are exploratory and unadjusted for multiple comparisons.

## Next experiment

On separate training games, compare an equal-budget search that changes the plan for one group at a time against one that can change both groups together. Give each the same public view, opening, action set, simulator calls and candidate scoring. Track how often the search finds any winning continuation, then evaluate a distilled policy without search. Keep the scripted schedule as a reference and label any experiment that uses it for training as assisted. Test transfer against a different opponent start before considering a locked evaluation.

## Audit and reproduction

The [archive](results_v5_openings.json.gz) contains 256 campaigns (27,429 turns) for the opening comparison and 112 (12,080 turns) for the follow-up. For every seed the initial public observations matched across all branches. For every seed and opening the turn-4 public observations matched across continuations, and different openings were distinguishable. All intended orders were accepted by the engine. No model weights, private simulator snapshots, development games or locked games are included.

Run the report and tests from the repository root without any checkpoints.

```sh
.venv/bin/python -m research.grand_ppo.v5_openings_report
.venv/bin/python -m pytest -q tests/test_grand_ppo_v5_openings.py
```

To regenerate the campaigns with the two original v5 checkpoints, supply a fresh output location. The protocol uses the standard campaign engine and the four-order policy cap. The [previous cycle study](../grand/phase5.md) allowed five orders, so the two schedules can differ in the timing of deferred orders.

```sh
out=results/v5_openings_rerun
for c in v5_42 v5_137 persist cycle; do
  .venv/bin/python -m research.grand_ppo.v5_openings "$c" --out "$out" || exit 1
done
for c in v5_42 v5_137 cycle v5_42_farm v5_42_defense v5_137_farm v5_137_defense; do
  .venv/bin/python -m research.grand_ppo.v5_openings "$c" --followup --out "$out" || exit 1
done
.venv/bin/python -m research.grand_ppo.v5_openings_report --pack "$out" --archive "$out/replay.json.gz"
```
