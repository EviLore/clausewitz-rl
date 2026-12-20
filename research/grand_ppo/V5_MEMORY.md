# How much history does a Waterloo decision need?

## Protocol fixed before simulation

The [earlier study](V5_ADAPT.md) and [replication](V5_LATE.md) showed that fresh information helps. A recurrent model reading every report sometimes beat a current-only model, but its edge over two reports was uncertain. Test whether a policy selected from short recent windows can match full history closely enough to use instead. This is still one assisted decision between two scripted endings at turn 56.

### New games and controls

Keep the original French opening, ten public fields, paired endings from the same saved campaign and random stream, four-order budget and match points (win 1, draw 0.5). Use new disjoint streams in namespace `v5-memory-v1`, excluding both previous panels, prior pressure experiments and all seeds below one million. Do not draw from locked games.

* Train separate fits A and B with initialization seeds 211 and 307. Each has 60 new openings, one future per opening, and all seven opponent conditions. Keep the original training rosters and timings. Use the same training games and paired farm-minus-ridge labels for every estimator in a fit.
* Freeze models before playing 216 independent transfer openings with one new future each. The Coalition can keep its ridge priority or impose farm pressure with corps (3,7), (3,5,6) or (3,4,5,7). Each formation attacks from turn 39, 45 or 46, either persistently or until turn 49, 54 or 55. Rotate starts and withdrawals so each formation sees every date combination on 24 openings. The last withdrawal allows a single step before the decision. Retain all cases including failed deliveries.
* Use the previous 4,257-parameter networks for the current report, repeated current report, two reports (47 and 56) and all 56 reports. Fit the previous grouped quadratic, retain the contact-drop rule, training-selected fixed action, and separate whole-game clock replay. Use the same batches of 64 with replacement, 240 Adam updates, learning rate 0.003, weight decay 0.0001 and gradient clipping at 1 for each final neural fit. Normalize accessible features from training data alone.
* Choose a trailing window of 4, 8 or 16 reports for the same recurrent network by three-fold cross-validation on training openings. Keep every condition of an opening in one fold. Rank by summed held-out match points over all seven conditions, breaking ties toward shorter windows. Refit the winner on the entire training set. Report the extra tuning cost.
* For an unordered comparison, apply the same two 44-unit tanh layers to each of the first 55 reports without dates, pool by the mean and concatenate the separately normalized current report. A 32-unit tanh layer and linear output give 4,257 parameters overall. Compare permutation invariance with the sensitivity of the fitted recurrent policy to 16 independent within-game shuffles. The unordered model changes the architecture, so a performance gap alone cannot isolate the effect of chronology.

### Decisions and uncertainty

The **primary comparison** uses 1,296 attacking games. Take paired mean score differences within the six attacks per opening. Use 5,000 paired bootstrap samples of 216 whole openings and two-sided percentile 95% intervals conditional on each fit. A short window is sufficient here if the lower endpoint of window minus full history is strictly above −2 points per 100 games in **both** fits. Two points is the practical tolerance chosen for this test, close to the prior estimated gain over a current report. A failure to meet the criterion is inconclusive unless a loss exceeding two points is itself supported.

Also compare full history with two reports, the current network, quadratic and unordered models on attacks. Require positive lower endpoints against all four in both fits to claim a reliable full-history advantage over these controls. Report whether each fit beats the best shared decision in hindsight per sustained/temporary pair, and whether each selector chooses correctly on both sides of a strict reversal. Report the full mixture, quiet, sustained and temporary groups separately, with delivery, report equality and reversals by withdrawal date. These comparisons are secondary. No selection on transfer games.

## Window selection

Both fits selected **turns 53–56**. The table shows the extra match points over always choosing ridge, summed across the 420 training cases held out one fold at a time. No transfer score entered selection.

| Fit | Last 4 | Last 8 | Last 16 |
|---|---:|---:|---:|
| A | 80.5 | 79.5 | 78.5 |
| B | 70.0 | 70.0 | 67.0 |

The choice was close. In A, only one fold separated four from eight. In B, those windows tied in all three folds. These data support testing the selected policy, but they give little reason to prefer four reports over eight in general. Both fits selected ridge as the fixed action. The current quadratic used a penalty of 0.01 in both fits.

## Transfer results, 19 December 2026

**The last four reports came close to full history, but the two-point test was inconclusive.** On the 1,296 attacking games the four-report policy trailed by 0.19 and 0.42 match points per 100 games. The lower endpoint for fit B was −2.006, just outside the prespecified −2.000 threshold. Neither fit established a loss greater than two points.

Both full-history models outscored the current network, current quadratic, two-report network and unordered model on attacks, with positive lower endpoints for every comparison. The four-report models also beat the current, two-report and unordered models in both fits. Recent reports carry useful information here. The size of the gain attributable to reports before turn 53 remains uncertain.

### Paired gains on attacks

Scores and differences are match points per 100 games, including half credit for draws. Brackets show 95% paired percentile intervals based on 216 opening blocks. Both fits faced the same games. The intervals condition on their training samples and the chosen opponent mixture.

| Difference | Fit A | Fit B |
|---|---:|---:|
| **Four reports minus full history** | **−0.193 [−1.582, +1.196]** | **−0.424 [−2.006, +1.119]** |
| Full history minus current | +4.44 [+2.47, +6.52] | +2.51 [+0.39, +4.71] |
| Full history minus current quadratic | +4.44 [+2.47, +6.48] | +3.16 [+0.93, +5.44] |
| Full history minus two reports | +6.37 [+4.32, +8.49] | +4.32 [+2.08, +6.64] |
| Full history minus unordered past | +4.82 [+2.93, +6.75] | +2.66 [+0.81, +4.55] |
| Four reports minus current | +4.24 [+2.39, +6.17] | +2.08 [+0.46, +3.70] |
| Four reports minus two reports | +6.17 [+4.24, +8.10] | +3.90 [+2.12, +5.71] |
| Four reports minus unordered past | +4.63 [+2.93, +6.40] | +2.24 [+0.77, +3.70] |

**Sensitivity check added after seeing the borderline result.** Each opening supplies an integer difference in half points across the six attacking games. Convolving its empirical frequency distribution 216 times counts all possible ordered bootstrap samples. The resulting percentile intervals for four reports minus full history were [−1.620, +1.235] and [−2.045, +1.157]. The exact bootstrap calculation removes simulation noise in the interval and gives the same decision. It cannot remove uncertainty from sampling openings or training models.

### Scores by opponent

Entries show fit A / fit B. The full mixture includes 216 openings with no imposed farm attack. Its inclusion dilutes differences between the four-report and full-history policies. The primary comparison excludes those games.

| Policy | Attackers | Sustained | Temporary | Quiet | Full mixture |
|---|---:|---:|---:|---:|---:|
| Fixed ridge | 74.15 | 65.59 | 82.72 | 98.61 | 77.65 |
| Fixed farm | 47.22 | 76.00 | 18.44 | 0.00 | 40.48 |
| Turn-only student, different opening | 42.01 | 67.05 | 16.98 | 0.00 | 36.01 |
| Contact-drop rule | 81.10 | 74.07 | 88.12 | 98.15 | 83.53 |
| Current report | 84.65 / 84.80 | 79.94 / 80.25 | 89.35 / 89.35 | 97.22 / 97.69 | 86.44 / 86.64 |
| Current quadratic | 84.65 / 84.14 | 79.32 / 78.78 | 89.97 / 89.51 | 97.69 / 98.15 | 86.51 / 86.14 |
| Repeated current report | 85.15 / 83.80 | 80.32 / 81.64 | 89.97 / 85.96 | 97.22 / 97.69 | 86.87 / 85.78 |
| Turns 47 and 56 | 82.72 / 82.99 | 75.62 / 78.16 | 89.81 / 87.81 | 98.61 / 98.61 | 84.99 / 85.22 |
| Unordered past and current | 84.26 / 84.65 | 78.70 / 80.25 | 89.81 / 89.04 | 98.61 / 98.61 | 86.31 / 86.64 |
| Turns 53–56 | 88.89 / 86.88 | 85.49 / 83.02 | 92.28 / 90.74 | 98.61 / 98.61 | 90.28 / 88.56 |
| Turns 1–56 | 89.08 / 87.31 | 86.19 / 86.42 | 91.98 / 88.19 | 98.61 / 98.61 | 90.44 / 88.92 |
| Shuffled past at evaluation | 60.18 / 61.86 | 76.30 / 77.31 | 44.06 / 46.40 | 12.88 / 23.58 | 53.42 / 56.39 |
| Better ending in hindsight | 98.03 | 97.99 | 98.07 | 98.61 | 98.12 |

Fit B illustrates why the mixture matters. Four reports lost 3.40 points versus full history on sustained attacks [−5.40, −1.54] and gained 2.55 on temporary attacks [+0.39, +4.71]. The corresponding differences in fit A were −0.69 and +0.31, with both intervals spanning zero. The shuffled inputs are unlike the histories seen in training. The model trained with an unordered past provides a more informative control, though it also changes the architecture.

### When a withdrawal changes the right decision

Within each of the 648 pairs, the two opponents issued identical orders until the withdrawal date. In 107 pairs the better ending strictly reversed. In 106 of those cases farm was best under sustained pressure and ridge was best under temporary pressure. A policy always choosing the same ending within each pair could earn at most 1,164.5 of 1,296 points (89.85%) on this sample, even if allowed to pick that shared ending with hindsight. Neither history model beat that bound.

Each row covers 216 pairs. A return means at least one designated attacking corps had a subsequent ridge target by the decision. It measures orders and does not guarantee movement. The final three columns count pairs where the preferred action flipped and the policy chose correctly in both games.

| Withdrawal | Recorded return | Same 56 reports | Same final report | Strict reversals | Current A / B | Four reports A / B | Full history A / B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Turn 49 | 215 | 1 | 1 | 72 | 28 / 30 | 45 / 36 | 47 / 40 |
| Turn 54 | 173 | 48 | 50 | 20 | 4 / 3 | 2 / 3 | 2 / 0 |
| Turn 55 | 162 | 65 | 65 | 15 | 2 / 6 | 0 / 1 | **0 / 0** |

Only one strict reversal had an identical final report, on turn 54. All 15 turn-55 reversals were distinguishable from the final report. In a follow-up count, full history still chose the same ending in 14 of those pairs in A and all 15 in B. A difference between reports need not be a reliable signal across openings. Also, the later dates change the sorts of positions where an action reversal occurs, so the rows alone do not establish a causal effect of warning time.

**Next experiment.** Separate lack of training coverage from a failure to react to the latest report. Train the same four-report and full-history models with and without last-minute withdrawals, holding the number of openings, game budget and optimizer steps fixed. Keep a current-only control. Evaluate on fresh formations and openings with one or two turns of warning, plus sustained and earlier attacks to measure regressions. Track both decisions in each reversal alongside match score over all games. This experiment still supplies the review date and both possible plans. Independent discovery and the cost of waiting require separate tests.

## Reproduction

The [archive](results_v5_memory.json.gz) contains the training and transfer games, report histories, fitted parameters, normalization, folds, selection scores and design. The frozen design, fitted selectors and training hashes had SHA-256 `f2745ce8e1494a6dfbe08cf1017c1109a3dea3bc2e8dc561986d247dab96b470` before transfer. No locked games were used.

Training used 2,520 terminal games (172,680 simulator steps), transfer 4,536 (310,824 steps). The 7,056 games include the separate clock replay. The other selectors share both endings for each decision. The 12 final neural models used 2,880 optimizer steps. Window selection added 18 more training runs and 4,320 steps with no extra simulations. Grouped quadratic regression uses a separate closed-form fit.

From the repository root, use Node 22 and the research Python environment. The original CPU fits used PyTorch 2.15.0. Exact refitting depends on the numerical environment.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m research.grand_ppo.v5_memory_report --refit
```

To replay all games in a fresh directory, run the following commands.

```sh
out=results/v5_memory_rerun
.venv/bin/python -m research.grand_ppo.v5_memory_grid "$out" --workers 6
.venv/bin/python -m research.grand_ppo.v5_memory "$out" --workers 6 --archive "$out/replay.gz"
.venv/bin/python -m research.grand_ppo.v5_memory_report --archive "$out/replay.gz" --refit
```
