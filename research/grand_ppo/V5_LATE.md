# Does seeing the withdrawal change the Waterloo decision?

## Protocol fixed before the new panel

The [first study](V5_ADAPT.md) found that the learned current report beat a constant action. Its comparison with memory was inconclusive. In an exploratory diagnostic, the history model exceeded a bound on players committed before withdrawal in one of two fits. Test that diagnostic on **new openings and futures**, keeping the transfer mixture, model weights and action timing fixed. This is a replication on the same opponents. The original study informed this design.

* Reuse the two original sets of training labels. Add one 32-unit GRU per fit with the identical initialization, architecture, batches, optimizer, 240 updates and training games as the history network. Give it only the first 47 reports, fitting its normalization on those frames. Both versions issue the chosen orders at turn 56. No attack ends before turn 48 in training or turn 50 in transfer. Therefore the cutoff player must give the same decision in both members of every pair.
* Freeze both early models and the identity of the original archive before drawing outcomes. Use namespace `v5-late-v1` with 63 independent openings and two futures each, disjoint from the original study. Preserve the seven conditions and their timing rotation. Use all 378 sustained/temporary pairs for the primary analysis, including failed withdrawals. Report the full mixture separately.
* For each pair compute the better sum of points achievable by assigning farm to both games or ridge to both games, after seeing both outcomes. Average over all 756 attacking games. This is an upper bound for any policy choosing between the two endings before the withdrawal becomes observable. A policy choosing separately after observing later reports can exceed this bound.
* Use the same 5,000 paired whole-opening bootstrap draws for all contrasts. Count a benefit from the extra reports against the trained cutoff only if both history fits have positive lower 95% endpoints against their cutoff counterparts. Require both history fits to exceed the shared-choice bound by the same criterion to conclude that the performance requires seeing evidence after the two histories diverge. Report the current network against the bound and history against the current network and quadratic. Keep the original memory criterion for the full seven-condition mixture, including the shuffle test. Do not pool the exploratory and replication samples.

## Results, 19 December 2026

**The extra reports helped both fits.** Against attacking opponents, a player trained with reports through turn 56 gained 15.28 and 15.74 match points per 100 games over one trained only through turn 47. The player with just the current report gained 13.62 points in both fits. All players acted on the same turn. The late observations contain a useful signal, and much of it was already present in the final report.

The stronger claim remains open. The player who could see the later reports beat the best common decision in hindsight by 1.79 and 2.25 points. The interval for fit A includes zero. The two-fit test against that bound failed.

### Primary comparison on 756 attacking games

Scores are match points per 100 games, with half credit for draws. Differences use paired 95% bootstrap intervals. The 63 openings are independent sampling units, and the two fits use the same evaluation games.

| Selector | All attacks A / B | Sustained A / B | Temporary A / B |
|---|---:|---:|---:|
| Fixed ridge | 76.06 | 68.25 | 83.86 |
| Reports through turn 47 | 75.46 / 75.46 | 74.34 / 72.75 | 76.59 / 78.17 |
| Current report | 89.09 / 89.09 | 85.45 / 84.92 | 92.72 / 93.25 |
| Current quadratic | 88.29 / 87.24 | 83.33 / 82.28 | 93.25 / 92.20 |
| Turns 47 and 56 | 89.09 / 89.09 | 84.13 / 85.19 | 94.05 / 92.99 |
| Reports through turn 56 | **90.74 / 91.20** | 87.70 / 88.36 | 93.78 / 94.05 |

| Gain on attacks | Fit A | Fit B |
|---|---:|---:|
| Full history over cutoff | +15.28 [12.37, 18.19] | +15.74 [12.96, 18.65] |
| Current report over cutoff | +13.62 [10.45, 16.67] | +13.62 [10.58, 16.67] |
| Full history over current report | +1.65 [−0.79, 4.10] | +2.12 [0.26, 4.10] |
| Full history over current quadratic | +2.45 [0.07, 4.83] | +3.97 [1.59, 6.61] |
| Full history over shared-choice bound | +1.79 [−0.07, 3.57] | +2.25 [0.26, 4.37] |
| Current report over shared-choice bound | +0.13 [−2.38, 2.65] | +0.13 [−2.25, 2.51] |

On these 378 pairs the best shared decision earned 672.5 of 756 points (88.96%). The cutoff models never chose differently within a pair. The history models did so in 63 and 58 pairs. In 62 pairs the preferred decision strictly reversed, always from farm under sustained pressure to ridge after withdrawal. Both history models got both choices right in 32 of these pairs. The current-report models did so in 27 and 25. Every strict reversal had distinguishable current reports. In all 37 temporary games without a recorded return, the reports and both ending records matched their sustained counterparts. All were scored.

### Full mixture of 882 games

The secondary comparison includes the 126 games without an imposed farm attack. Both history models stayed on the ridge in these games, scoring 98.41. The current networks scored 92.06 and 95.24. This group strengthens the overall advantage of history.

| Full mixture | Fit A | Fit B |
|---|---:|---:|
| Fixed ridge | 79.25 | 79.25 |
| Reports through turn 47 | 78.74 | 78.74 |
| Current report | 89.51 | 89.97 |
| Current quadratic | 89.29 | 88.72 |
| Turns 47 and 56 | 90.42 | 90.42 |
| Reports through turn 56 | **91.84** | **92.23** |
| Shuffled past | 49.44 | 44.38 |
| Gain over current report | +2.32 [0.06, 4.65] | +2.27 [0.68, 3.97] |
| Gain over current quadratic | +2.55 [0.51, 4.59] | +3.51 [1.47, 5.78] |
| Gain over shuffled past | +42.40 [39.84, 44.88] | +47.85 [45.52, 50.14] |
| Gain over two reports | +1.42 [−0.57, 3.34] | +1.81 [0.45, 3.29] |

The memory criterion passed on this sample after missing on the [original sample](V5_ADAPT.md). Two limitations matter. First, these are new openings against the same mixture using the same fitted models. Second, the comparison with two reports still includes zero for fit A. The evidence supports access to fresh reports more strongly than a need for the entire sequence. This assisted task supplies the opening, the alternatives and the review time. Independent discovery and the strategic cost of waiting remain open.

## Reproduction

The [replication archive](results_v5_late.json.gz) stores the new streams, two cutoff models, a digest of the original archive and the fresh outcomes. The frozen replication digest was `2220ef9ca6de17a25bedd37518fe5fb83b33aee76241f70383942c10b4e8898a`. The run added 480 optimizer steps for the cutoff models and 2,646 terminal games (181,314 simulator steps), reusing the original training simulations. Exact refitting uses the environment described in the [initial study](V5_ADAPT.md#reproduction). Locked test games remain sealed.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m research.grand_ppo.v5_adapt_late_report --refit
```

To generate the replication from the original archive, use a fresh output directory.

```sh
out=results/v5_late_rerun
.venv/bin/python -m research.grand_ppo.v5_adapt_late "$out" --workers 6 --archive "$out/replay.gz"
.venv/bin/python -m research.grand_ppo.v5_adapt_late_report --archive "$out/replay.gz" --refit
```
