# Learning when to change the Waterloo plan

## Protocol frozen before simulation

The [clock study](V5_CLOCK.md) showed that a memorized schedule can reproduce a strong scripted teacher. Can a learned decision based on public reports beat fixed schedules when the opponent changes midgame? Does the **order** of past reports add predictive value beyond the current report? This is an assisted test of one decision inside a scripted campaign.

Use the [pressure study](../grand/pressure.md) prefix and two endings. At turn 56, before either side issues orders, choose whether I Corps and Guard should return to La Haye Sainte or continue at Mont-Saint-Jean. Play both endings from the identical saved position and random stream. Clock-only choices at this shared decision are necessarily constant. Score both always-farm and always-ridge and choose the stronger on training games for the primary static comparison. Also play the original turn-only student from turn 1 in the same opponent conditions and streams. Its opening differs, so this whole-game control cannot isolate the value of the decision. All choices use the same four-order limit.

### Opponents and data split

From turn 33 use the previous ridge priority for Coalition staff. One opponent never imposes a farm attack. The other six form three matched pairs of sustained and temporary pressure. Starts are inclusive, returns to ridge priority begin on the stated withdrawal turn. Count realized orders before the decision and retain failed attacks in their assigned groups.

* Train two fits separately, each with 60 independent openings and one future draw. The three attacking groups have corps numbers (3,4), (4,5,6), (3,4,5,6,7). Rotate starts 41 and 43 and withdrawals 48 and 52. Each group sees every timing pair equally often.
* Evaluate both fits on the same 63 new openings with two draws per opening. The three groups are (3,6), (4,5,7), (3,4,6,7). Rotate starts 40, 42, 44 and withdrawals 50, 51, 53. Each group sees each of nine date combinations on seven openings, with both draws. Share the dates within each sustained/temporary pair.
* Generate disjoint named streams using the earlier pressure-study generator with namespace `v5-adapt-v1`, excluding prior experiment streams and every low seed below one million. Do not consult any locked games. Freeze models before generating transfer games. Use equal weights over all seven conditions, reporting the attackers alone, sustained and temporary pressure separately and the ridge case.

### Estimators and success criteria

The training label is the paired ending score difference (farm minus ridge, win 1, draw 0.5). Choose farm for a positive prediction, ridge otherwise. Inputs are the ten fields in the earlier public report, in order from turns 1 to 56. Each fit uses only its own training data to normalize accessible inputs. Never feed the opening ID, seed, opponent, intended orders, realized pressure, fingerprints or labels to a learned selector.

* Compare a 32-unit GRU reading the full history with a nonlinear current-only network (hidden sizes 60, 58), the same GRU reading only turns 47 and 56, and the same GRU reading 56 copies of the current report. Each has 4,257 parameters. Use initialization 42 on fit A and 137 on fit B, 240 Adam updates at 0.003, weight decay 0.0001, gradient-norm cap 1 and the same batches of 64 drawn with replacement for every neural model in a fit. Optimize squared error. No transfer tuning.
* Fit all linear and quadratic terms on the current report by ridge regression with five training folds grouped by opening. Also apply the earlier rule that chooses farm if the fresh contact count near it drops by at least 18 from turn 47 to 56. Permute only the first 55 reports of the fitted history model at evaluation, leaving the current report fixed, and average scores over 16 deterministic shuffles.
* Bootstrap 5,000 paired samples of entire transfer openings, keeping their two draws and all conditions together. Intervals condition on each fitted model. Require a positive lower 95% endpoint in **both fits** for current-only versus the training-selected fixed choice to claim adaptive value. For learned temporal value require the same in both fits for history versus the current-only network and current quadratic, and a positive lower endpoint for intact versus scrambled history. Report failure even when raw scores are high. Subgroup comparisons are descriptive.

## Transfer results, 19 December 2026

**The current report was enough to improve the decision in both fits. The test for an additional benefit from ordered history was inconclusive.** Each fit made 882 decisions on the same 63 new openings. The two fits have independent training data and share the evaluation games. A score of 90 means 90 match points per 100 games, including half credit for draws.

Both training panels selected ridge (319 versus 157.5 points on A, 332 versus 145.5 on B, each out of 420). Both quadratic fits chose penalty 0.01. The table gives A / B where the two fits can differ.

| Selector | All 882 | Attackers 756 | Sustained 378 | Temporary 378 | No imposed attack 126 |
|---|---:|---:|---:|---:|---:|
| Fixed ridge | 76.30 | 72.75 | 63.76 | 81.75 | 97.62 |
| Fixed farm | 34.81 | 40.61 | 64.95 | 16.27 | 0.00 |
| Turn-only student, different opening | 30.84 | 35.98 | 58.20 | 13.76 | 0.00 |
| Earlier contact-drop rule | 87.98 | 86.38 | 77.91 | 94.84 | 97.62 |
| Current quadratic | 89.12 / 88.78 | 88.36 / 87.43 | 81.22 / 80.16 | 95.50 / 94.71 | 93.65 / 96.83 |
| Current network | 88.72 / 89.63 | 88.69 / 89.22 | 82.41 / 82.94 | 94.97 / 95.50 | 88.89 / 92.06 |
| Repeated current report | 87.36 / 88.27 | 86.84 / 88.16 | 81.88 / 82.80 | 91.80 / 93.52 | 90.48 / 88.89 |
| Turns 47 and 56 | 89.57 / 89.57 | 88.23 / 88.23 | 80.82 / 80.82 | 95.63 / 95.63 | 97.62 / 97.62 |
| Full history | **90.70 / 91.33** | **89.55 / 90.28** | **84.52 / 85.45** | 94.58 / 95.11 | 97.62 / 97.62 |
| Shuffled past | 49.77 / 44.47 | 55.72 / 50.78 | 67.96 / 66.07 | 43.49 / 35.48 | 14.04 / 6.60 |
| Better ending in hindsight | 97.34 | 97.29 | 96.83 | 97.75 | 97.62 |

### How much did the reports help?

Gains are points per 100 games on the full mixture, with paired 95% intervals. Resampling keeps the two draws and all seven opponents together. The intervals cover sampling variation over openings conditional on the fitted models and these opponent schedules.

| Comparison | Fit A | Fit B |
|---|---:|---:|
| Current network over selected fixed plan | +12.41 [9.52, 15.53] | +13.32 [10.43, 16.50] |
| Current network over turn-only student | +57.88 [54.36, 61.45] | +58.79 [55.56, 62.02] |
| History over current network | +1.98 [0.11, 3.97] | +1.70 [0.00, 3.40] |
| History over current quadratic | +1.59 [−0.23, 3.34] | +2.55 [0.79, 4.31] |
| History over repeated current report | +3.34 [1.08, 5.67] | +3.06 [1.02, 5.22] |
| History over two reports | +1.13 [−0.34, 2.49] | +1.76 [0.28, 3.34] |
| History over earlier rule | +2.72 [0.91, 4.59] | +3.34 [1.76, 4.99] |
| History over shuffled past | +40.94 [38.86, 43.02] | +46.86 [44.84, 48.79] |

The fixed ridge comparison holds the opening and possible endings constant. The turn-only student also changes the opening, so the much larger difference includes the choice of script. The history criterion failed against the quadratic in A and against the current network in B. Shuffling creates sequences the model never saw in training. Its large cost shows sensitivity to order, which alone cannot establish the benefit of memory.

With no imposed attack the current network chose farm on 11 and 7 of 126 draws. The history and two-report models stayed on the ridge every time. Against attackers alone the history advantage over the current network shrank to +0.86 [−1.06, 2.84] and +1.06 [−0.79, 2.91]. On temporary attacks the difference was −0.40 in each fit.

All 756 attack draws recorded at least one designated corps with a farm press order. By the decision, at least one such corps had a subsequent ridge target in 123, 115 and 91 of 126 temporary attacks per roster. The audit records standing orders. Actual troop movements may differ. All 49 draws without a recorded return remain in the temporary group.

### Did the policy respond to a change of orders?

This diagnostic was added after looking at the results. Match each sustained attack with its temporary version on the same opening and future draw. Until the first withdrawal orders, the policy receives identical reports in the two games. In **65 of 378 pairs** the preferred ending strictly reversed. All 65 favored farm under sustained pressure and ridge under temporary pressure. A tie on either side disqualifies a pair from the reversal count.

In 50 pairs the ten current fields were identical. In 49 of those the entire report history and both recorded endings also matched. These were exactly the 49 cases without a recorded return. **All 65 reversals had different current reports.** That means the current fields could distinguish the two members of each of these pairs. It leaves open whether a player can learn which differences matter across new openings.

| Selector | Different choices in all 378 pairs, A / B | Both choices right in the 65 reversals, A / B |
|---|---:|---:|
| Earlier rule | 11 | 6 |
| Current quadratic | 32 / 33 | 15 / 12 |
| Current network | 53 / 58 | 17 / 19 |
| Repeated current report | 58 / 72 | 20 / 25 |
| Two reports | 37 / 39 | 11 / 14 |
| Full history | 50 / 49 | 25 / 24 |

For each pair, give a hypothetical player both outcomes in both games but require the same turn-56 choice in each. Take the larger of the two summed scores for that pair. On these 378 observed pairs this player earns 671 of 756 points (88.76%). On this sample, that bounds the expected score of a player committed to one of these endings before the two histories diverge. It assumes the shared opening, the two specified endings and equal weights for the two opponents.

History beat this bound by +0.79 [−1.06, 2.45] and +1.52 [0.07, 3.11] points. The gain did not replicate reliably. High average scores can coexist with missing most reversals. The [fresh replication](V5_LATE.md) tests the value of reports after withdrawal. It adds a model trained on histories cut off at turn 47, before any withdrawal. The action still occurs on turn 56.

## Reproduction

The [archive](results_v5_adapt.json.gz) contains both training panels, frozen weights and normalization, opponent designs, random streams, report histories, order audits and all three terminal records per decision. The pre-transfer SHA-256 of the frozen design and selectors was `78c24dbac19302143a11bfb3be306b04f33c6149e97b5b098f73525175769ee3`. No locked campaigns were used. The models evaluate their choices directly without simulation at decision time.

Each training fit used 420 decisions, 1,260 terminal games and 86,340 simulator steps. Transfer used 882 decisions, 2,646 terminal games and 181,314 steps. The complete run used **5,166 terminal games and 353,994 simulator steps** after shared prefixes. All selectors reuse the same two endings for a decision. The third game replays the turn-only student. The eight neural fits used 1,920 optimizer updates in total.

From the repository root, with Node 22 and the research Python environment, run the analysis or add `--refit` to check exact training parameters. Exact refitting can depend on numerical libraries and hardware. The original CPU fits used PyTorch 2.15.0.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m research.grand_ppo.v5_adapt_report --refit
```

To regenerate the data, choose an unused output directory.

```sh
out=results/v5_adapt_rerun
.venv/bin/python -m research.grand_ppo.v5_adapt_grid "$out" --workers 6
.venv/bin/python -m research.grand_ppo.v5_adapt "$out" --workers 6 --archive "$out/replay.gz"
.venv/bin/python -m research.grand_ppo.v5_adapt_report --archive "$out/replay.gz" --refit
```
