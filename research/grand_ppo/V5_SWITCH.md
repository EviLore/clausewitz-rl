# Can the latest two report changes tell a player when to switch?

## Protocol fixed before simulation

The [exposure study](V5_EXPOSURE.md) improved the score by changing the usual choice. Here the two frozen mixed-curriculum, ordinary-loss history models from that study make their original turn-56 choices. A separate correction can flip that binary decision. The opening, review date and both endings remain supplied. All inputs come from the current game's French public reports.

* Use separate correction fits A and B (seeds 601 and 701), each on 288 fresh openings. Balance the three original training formations against starts 41 and 43. Each opening supplies a sustained attack paired with withdrawals on 54 and 55. Simulate quiet for validation only. Include every assignment, even when the opponent never returns. Use one future per opening. Keep all previous streams and locked tests excluded.
* Give the correction only turn 56 minus 55 and 56 minus 54 in the ten report fields. Standardize on the three distinct training conditions per opening. The frozen decision selects one of two output heads in a 20–32–16–2 tanh network. Fit the payoff of switching minus keeping that decision with squared error. Switch only on a strictly positive prediction. Use CPU FP32, 240 Adam updates at 0.003, weight decay 0.0001 and gradient norm cap 1.
* Match initialization, training pool and update count. Ordinary batches draw 32 pairs uniformly with replacement. Enriched batches share the first 16 and replace the other 16 with eight strict reversals and eight hard negatives. Require distinguishable correction inputs (deltas or base action) for both special groups. A hard negative has a strict preference for the same ending on both sides despite different deltas. Use both members of each pair. No threshold selection or tuning on transfer.
* Freeze the four corrections before generating the primary 432 new openings. Use the [same transfer design](V5_EXPOSURE.md) with three held-out formations and starts 40, 42 and 44. For each opening play quiet, sustained and withdrawals on 50, 54 and 55. Use naturally occurring reversals throughout evaluation. Independently simulate 108 additional openings on Kaggle CPU with the transfer formations and starts 39 and 45. Keep these outcomes blind until freezing. Report this timing stress test separately without pooling or selecting models.
* For each policy measure late score (half sustained, one quarter per late withdrawal) and response (late score less the score from carrying its sustained choice into both withdrawals). Only the evaluator sees both games. The primary claim requires the enriched policy to show positive response, improved response and improved late score over the frozen base in **both** fits, with sustained and turn-50 gains above −2 points per 100 games. Apply each threshold to the lower endpoint of a two-sided 95% paired percentile interval from 5,000 whole-opening resamples. Separately test whether enrichment improves response and late score over ordinary sampling, with the same retention checks. Report changes in the value of the sustained choice, strict reversals, beneficial and costly flips, quiet scores and full simulation cost.

## What the correction could learn from

Only the evaluator can compare two opponents on the same opening. A reversal requires opposite nonzero farm-minus-ridge payoffs. All 41 training reversals favored the farm on the sustained side and the ridge after withdrawal. One turn-55 reversal had identical public histories. The remaining 40 had distinguishable correction inputs. Fit B saw less than half as many such examples as A.

| Training panel | Pairs | Strict reversals on 54 / 55 | Usable reversals | Hard negatives | Terminal games per usable reversal |
|---|---:|---:|---:|---:|---:|
| A | 576 | 16 / 13 | 28 | 130 | 123.4 |
| B | 576 | 6 / 6 | 12 | 129 | 288.0 |

Each panel cost 3,456 terminal games and 245,952 simulator steps, including quiet checks and clock replays. Sharing the pools across sampling methods kept simulation cost fixed. In each enriched fit 1,920 dedicated reversal draws came from just 28 or 12 distinct pairs. The 1,920 hard-negative draws came from 130 or 129 pairs. Each enriched fit also saw 3,840 unrestricted pair draws. Ordinary training used all 7,680 draws for unrestricted sampling. Repetition changes the training distribution without adding any new information about other openings.

## Primary results, 20 December 2026

**The enriched policy learned to change its decision, but most of the measured response came from pairs where either sustained choice scored equally. It failed the overall improvement and retention tests.** Ordinary training raised the late score in both fits. Its gains came from the usual choice and it missed every turn-55 reversal.

Scores are French points per 100 games, with 1 for a win, 0.5 for a draw and 0 for a loss. Each cell gives A / B on the same 432 openings. Both fits retain their original history model. No opponent identity, decision labels or counterfactual reports enter a player's inputs.

| Condition | Frozen | Ordinary correction | Enriched correction |
|---|---:|---:|---:|
| Late pairs | 90.10 / 88.02 | 91.84 / 90.80 | 89.87 / 88.08 |
| Sustained | 87.73 / 85.65 | 89.47 / 88.43 | 87.15 / 85.42 |
| Withdrawal on 50 | 98.15 / 96.53 | 97.22 / 94.21 | 96.06 / 95.14 |
| Withdrawal on 54 | 93.75 / 90.74 | 95.60 / 93.75 | 93.52 / 91.20 |
| Withdrawal on 55 | 91.20 / 90.05 | 92.82 / 92.59 | 91.67 / 90.28 |
| Quiet | 97.92 / 97.92 | 94.44 / 97.92 | 80.09 / 96.99 |

The enriched policy's response value was +3.07 [1.79, 4.46] in A and +3.13 [1.97, 4.46] in B. Each compares the policy against carrying its **own** sustained decision into both withdrawals, which can be a weak benchmark. Relative to the unchanged base, the value of that sustained decision fell by about the same amount as the response improved.

| Enriched minus frozen | Fit A, paired 95% interval | Fit B, paired 95% interval |
|---|---:|---:|
| Late score | −0.23 [−1.50, 1.10] | +0.06 [−0.64, 0.81] |
| Sustained choice carried across games | −3.07 [−4.98, −1.27] | −3.24 [−4.80, −1.85] |
| Response value | +2.84 [1.56, 4.17] | +3.30 [2.20, 4.51] |
| Sustained score | −0.58 [−2.43, 1.27] | −0.23 [−1.39, 0.93] |
| Turn-50 score | −2.08 [−3.70, −0.69] | −1.39 [−2.55, −0.46] |

A failed both retention checks. B failed on turn 50. The quiet games reveal an additional failure outside the training distribution. Enrichment flipped 79 quiet decisions in A, hurting 77 and helping none. In B it hurt four and helped none. Quiet was excluded from both correction losses. Ordinary corrections also hurt 15 quiet games in A.

Ordinary training gained +1.74 [0.58, 3.07] and +2.78 [1.33, 4.46] on late pairs over the frozen policy, with response changes of −0.17 and −0.06. The lower endpoints on turn 50 were −2.08 and −3.70. Against ordinary sampling, enrichment raised response by +3.01 [1.79, 4.28] and +3.36 [2.26, 4.57] but **lost** 1.97 [0.69, 3.36] and 2.72 [1.22, 4.46] late points. Both the primary and sampling criteria failed. Intervals resample openings conditional on the two fits and exclude uncertainty from retraining.

### Did the decisions actually improve on reversals?

| Withdrawal | Strict reversals | Identical histories among reversals | Both correct, frozen A / B | Ordinary A / B | Enriched A / B |
|---|---:|---:|---:|---:|---:|
| Turn 50 | 104 | 0 | 65 / 56 | 72 / 65 | 68 / 58 |
| Turn 54 | 25 | 1 | 0 / 1 | 0 / 1 | 4 / 3 |
| Turn 55 | 26 | 3 | 0 / 0 | 0 / 0 | 4 / 2 |

The enriched policy changed its choice in 45 / 35 of the 432 turn-55 pairs. On strict reversals it switched backwards in 2 / 0 and kept the same action in 20 / 24. Two turn-55 pairs required the opposite direction from every training reversal.

**Exploratory accounting after the primary test.** Partition each response contribution by the signs of the two payoff gaps. Ties under withdrawal contribute zero. Preserve the original weight of one quarter for each withdrawal. On a sustained tie, changing the sustained decision can make a policy look more responsive even when it plays exactly the same withdrawal action as before. Where both games strictly prefer the same ending, a positive response means correcting a mistake made in the sustained game.

| Source of response gain over frozen | Fit A | Fit B |
|---|---:|---:|
| Sustained tie | +1.74 [0.69, 2.84] | +2.60 [1.62, 3.70] |
| Same strict preference | +0.69 [0.06, 1.39] | +0.46 [0.12, 0.93] |
| Strict reversal | +0.41 [0.00, 0.93] | +0.23 [0.00, 0.58] |

Ties accounted for 61% and 79% of the response gain. The strict-reversal contribution did not clear zero in either fit. Counts of solved pairs alone miss the cost of wrong switches elsewhere.

A second exploratory check grouped all 1,296 late decisions by their exact normalized differences and frozen action. Of 657 / 654 distinct inputs, 13 / 12 required conflicting strict decisions across games. The best possible lookup on those same inputs, allowing hindsight and weighting sustained games twice, scored 95.46 / 95.63. Perfect per-game hindsight scored 97.60 and the best common action per pair scored 94.76. The lookup is an optimistic in-sample ceiling. It says nothing about how accurately a learned rule can generalize to a new opening.

## Independent timing check

The [private Kaggle CPU run](https://www.kaggle.com/code/tylermalka/clausewitz-rl-switch-cpu-1220) crossed three held-out formations with starts 39 and 45, with 18 fresh openings per cell. Each fit faced the same 108 games per condition. The correction weights stayed fixed. The wider intervals reflect the smaller sample.

| Enriched minus frozen | Fit A, paired 95% interval | Fit B, paired 95% interval |
|---|---:|---:|
| Late score | +2.55 [−0.23, 6.02] | +0.93 [0.00, 2.31] |
| Response value | +4.40 [1.85, 7.18] | +3.47 [1.16, 6.02] |
| Sustained score | +5.56 [1.85, 10.19] | +1.85 [0.00, 4.63] |
| Turn-50 score | −0.93 [−2.78, 0.00] | −2.78 [−6.48, 0.00] |

Once again both response intervals excluded zero, but neither late-score interval did. Both fits missed the turn-50 retention criterion. Fit A again regressed on quiet openings, from 96.30 to 81.48. Of ten turn-55 reversals the enriched correction solved two in A and one in B. Both frozen and ordinary policies solved zero. These are additional openings under the same simulator and two fitted models. This check adds evidence about timing sensitivity, without testing new fits or a different game.

### Compute accounting

| Panel | Openings | Terminal games | Engine steps |
|---|---:|---:|---:|
| Both training panels | 576 | 6,912 | 491,904 |
| Primary evaluation | 432 | 6,480 | 453,168 |
| Timing check | 108 | 1,620 | 113,292 |
| Total | 1,116 | 15,012 | 1,058,364 |

Totals count unique simulated campaigns including clock controls. They exclude verification replays and the prior cost of the frozen policies. All four corrections together used 960 optimizer updates. Only the timing simulations ran remotely. Four Kaggle CPUs ran the 108 openings in 448 seconds under Node 22.24.0. The six locally replayed records (one per formation and start) matched in full. Reported remaining accelerator quotas were unchanged before and after the job. This makes independent CPU panels a practical parallel check while model fitting and primary evaluation stay local.

## Next test

Freeze a single action **before** either late withdrawal can alter the public reports. Give the correction access to that action, its confidence and the latest report changes. Train on quiet and earlier withdrawals as well as late pairs. Compare ordinary training with a conservative rule that keeps the default unless a threshold calibrated on separate training openings is exceeded. Hold the pre-withdrawal choice fixed across the pair for every policy. This removes the moving reference that inflated response on sustained ties.

Use the actual paired score gain over that common decision as the primary measure. Separately require a positive contribution on strict reversals and retention on quiet, sustained and earlier cases. Evaluate the cost of false corrections at natural frequencies. The present experiment supplies a scripted opening and two endings at a fixed review date. It does not establish a general improvement in multi-decision campaign play.

## Reproduction

The [primary archive](results_v5_switch.json.gz) contains the training games, fitted parameters, normalization, batch hashes and transfer games. The selectors were frozen under SHA-256 `0f0bc09d6a392daa103770987a0e5b74bb5d7a8ee05199f0df7ce2631f3f6fc6`. Keep the [original exposure archive](results_v5_exposure.json.gz) in place for the two frozen bases. The [separate stress archive](results_v5_switch_stress.json.gz) holds the additional timing games.

Run from the repository root with Node 22 and the research Python environment. Use the stored selectors by omitting `--refit` if the local numerical environment differs. The original run used Node 22.24.0 and PyTorch 2.15.0 on CPU with one thread.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m research.grand_ppo.v5_switch_report --refit
```

To regenerate the simulations locally in a fresh directory, run the following.

```sh
out=results/v5_switch_replay
.venv/bin/python -m research.grand_ppo.v5_switch_grid "$out" --workers 8
.venv/bin/python -m research.grand_ppo.v5_switch "$out" --workers 8 --archive "$out/primary.gz"
.venv/bin/python -m research.grand_ppo.v5_switch_stress --archive "$out/timing.gz"
.venv/bin/python -m research.grand_ppo.v5_switch_report --archive "$out/primary.gz" --stress "$out/timing.gz" --refit
```

### Optional private CPU replay on Kaggle

For the timing panel, the [packager](v5_switch_kaggle.py) writes a private CPU script with both accelerators disabled. It includes 15 simulation source files, the clock orders and the 108 schedules. It excludes model weights, training panels and credentials. The [worker](v5_switch_worker.py) uses internet access to fetch the pinned Node Linux x64 binary, checks its SHA-512 digest and runs four CPU processes. All policy fitting and scoring stay on the original host. Use an unused run suffix and check the generated metadata before uploading.

```sh
kaggle quota
.venv/bin/python -m research.grand_ppo.v5_switch_kaggle "$out/kernel" "$owner" "$run"
kaggle kernels push -p "$out/kernel" -t 2400
job="$owner/clausewitz-rl-switch-cpu-$run"
kaggle kernels status "$job"
# Once the run finishes
kaggle kernels output "$job" -p "$out/download"
.venv/bin/python -m research.grand_ppo.v5_switch_stress --import-rows "$out/download/timing.gz" --archive "$out/remote.gz"
```
