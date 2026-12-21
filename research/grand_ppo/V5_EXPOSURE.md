# Can training on late withdrawals improve the Waterloo decision?

## Protocol fixed before simulation

In the [history-length study](V5_MEMORY.md) both recurrent fits missed all 15 strict reversals after withdrawals on turn 55, although each pair had different final reports. Their training withdrawals were on turns 48 and 52. This experiment changes exposure to late withdrawals and tests whether a player learns to revise the decision without simply favoring the ridge more often.

The experiment supplies the opening, the turn-56 review and the two French endings. Give the player only the ten public report fields. Reuse the same campaign adapter, four-order budget, original clock replay and scoring (win 1, draw 0.5). At each review, simulate both endings on the same saved state and stream. Positive predicted farm-minus-ridge points select farm. The learned policies do no search during play. The study is separate from [v6](V6.md), which learns many decisions throughout a campaign.

### Paired training intervention

* Use two independent fits, A and B, with seeds 401 and 503. Each fit uses 96 new openings, each with one future draw. Exclude earlier experiment streams and all seeds below one million. Keep the locked tests sealed.
* For each fit build two training sets of 672 decisions on the **same** openings. Each opening contains a quiet opponent and three pairs of sustained and temporary attacks. The original rosters are (3,4), (4,5,6) and (3,4,5,6,7) with attack starts 41 or 43. The standard schedule ends temporary attacks on 48 or 52. The mixed schedule replaces half the temporary games with withdrawals on 54 or 55. Change nothing else. Each roster and start sees each early date equally often. Half of every such cell stays unchanged and one quarter moves to each late date. Compute shared branches once.
* Compare the current report, the last four reports and the full 56 reports. Use the [previous](V5_MEMORY.md) 4,257-parameter networks, with four fixed in advance. Normalize each model on its own accessible training frames. Within a fit hold initialization and batches constant across curricula and losses. Each update samples nine complete openings with replacement, 63 decisions including all matched pairs. Use 240 Adam updates at 0.003 with weight decay 0.0001 and gradient norm cap 1. Optimize mean squared error on the paired payoff difference.
* As a secondary factorial comparison, also train each architecture and schedule with a penalty for missing the **difference** between sustained and temporary attacks. Add half the mean squared difference between the two prediction errors in each matched pair. The quiet cases contribute only to the ordinary term. This uses the same training labels and updates. No model or hyperparameter selection.

### Transfer and decision criteria

Freeze all 24 models before generating transfer games. Use namespace `v5-exposure-v1` with 432 fresh openings, each with one future draw. Assign one new formation and attack start per opening. Cross (3,5), (4,6,7) and (3,5,6,7) with turns 40, 42 and 44, giving 48 openings per cell. Play quiet, sustained, and withdrawals on 50, 54 and 55 for the **same** opening, formation, start and future. Retain all assigned attacks including failures to return.

The primary contrast is mixed minus standard training for full history with ordinary squared error. For each opening, average the two late pair scores. This weights sustained play by one half and each of turns 54 and 55 by one quarter. This counts the cost of favoring the ridge more on sustained attacks. A shift toward the ridge can still improve the average, so also check the decisions in both games of each pair. Resample whole openings with all five conditions together, using 5,000 paired bootstrap draws and two-sided percentile 95% intervals conditional on each fitted model. Require a strictly positive lower endpoint in both independent fits. To claim improvement without material regression also require lower endpoints above −2 points per 100 games on sustained attacks and on turn-50 withdrawals separately in both fits.

Report each date separately, including order delivery, identical reports, and pairs where a strict preference reversal requires opposite decisions. Score both sides correct, unchanged and both wrong. Compare the policy to the best common action per pair selected with hindsight. Track the earlier and quiet cases and the two shorter models. For the extra paired loss compare with ordinary loss under the same schedule. Treat these analyses as secondary. Neither a high score on withdrawal games alone nor a change in the number of switches suffices to establish improvement.

## What the training data contained

A strict reversal requires the better ending to change between the sustained and temporary members of a matched pair. A tie on either side does not count. Each training fit saw 288 pairs plus 96 quiet cases.

| Withdrawal | Standard pairs per fit | Standard reversals A / B | Mixed pairs per fit | Mixed reversals A / B |
|---|---:|---:|---:|---:|
| Turn 48 | 144 | 40 / 41 | 72 | 19 / 19 |
| Turn 52 | 144 | 11 / 11 | 72 | 7 / 2 |
| Turn 54 | 0 | — | 72 | 3 / 4 |
| Turn 55 | 0 | — | 72 | 1 / 3 |
| Total | 288 | 51 / 52 | 288 | 30 / 28 |

The intervention reduced the number of pairs that actually called for different decisions. In the mixed schedule 35 and 30 of the 72 turn-55 pairs had identical public report histories in fits A and B. Across the two fits only four turn-55 pairs required a switch. All four had different report histories. This comparison measures a substitution at fixed cost. It cannot determine what additional late examples would have done with all the original examples retained.

## Transfer results, 20 December 2026

**The late-pair score improved in both fits. Earlier performance failed the retention test, and the models still missed every turn-55 reversal.** The full-history models trained on mixed dates chose the ridge more often even when the opponent kept attacking. The evidence favors a change in the models' usual choice over an improved response to withdrawal.

### Full history with ordinary squared error

Scores are French match points per 100 games. Entries show fit A / fit B. Gains use unrounded scores. Brackets give paired 95% bootstrap intervals over the 432 opening blocks. Both fits faced the same transfer games.

| Condition | Standard training | Mixed training | Gain A | Gain B |
|---|---:|---:|---:|---:|
| **Late pairs** | 85.24 / 86.46 | 87.62 / 88.19 | **+2.37 [1.10, 3.70]** | **+1.74 [0.58, 2.84]** |
| Sustained attack | 87.15 / 87.73 | 86.34 / 86.23 | −0.81 [−2.08, 0.35] | −1.50 [−2.78, −0.46] |
| Withdrawal on 50 | 96.99 / 96.53 | 97.22 / 93.06 | +0.23 [0.00, 0.70] | −3.47 [−5.09, −1.85] |
| Withdrawal on 54 | 87.04 / 87.62 | 90.51 / 90.86 | +3.47 [1.16, 5.79] | +3.24 [1.62, 5.09] |
| Withdrawal on 55 | 79.63 / 82.75 | 87.27 / 89.47 | +7.64 [4.86, 10.65] | +6.71 [3.94, 9.49] |
| Quiet | 98.61 / 98.61 | 98.61 / 98.61 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

Both sustained-attack lower endpoints fell below the −2 point tolerance. The turn-50 comparison also failed in B. These intervals leave open the size of any tradeoff. In particular, failure to clear the tolerance does not establish a loss of more than two points in both fits.

### Reversals and visible evidence

Each withdrawal was matched to the same sustained game per opening. A return records a ridge target for at least one previously pressing corps before review. Troop movement can differ from the order. All 432 assignments per date are included. The last columns count strict reversals where both decisions were correct under the primary models.

| Withdrawal | Recorded return | Identical final report | Strict reversals | Reversals with identical histories | Both right, standard A / B | Both right, mixed A / B |
|---|---:|---:|---:|---:|---:|---:|
| Turn 50 | 408 | 27 | 89 | 0 | 52 / 53 | 48 / 43 |
| Turn 54 | 322 | 136 | 28 | 1 | 0 / 3 | 1 / 1 |
| Turn 55 | 306 | 150 | 22 | 4 | 0 / 0 | 0 / 0 |

At turn 55 all 22 strict reversals favored farm under sustained pressure and ridge under temporary pressure. Four pairs had identical histories and were impossible to separate with these inputs. The other 18 had different final reports. The mixed models kept the same choice in 20 and 21 of the 22 pairs. They switched in the wrong direction in the remaining two and one. The standard models kept the same choice in 19 and 22 pairs, with three and zero backwards switches.

A generous hindsight benchmark can choose the better shared ending for each pair. It even allows a different sustained choice for each withdrawal date. The scores for turns 50, 54 and 55 were 86.57, 93.17 and 93.52. The mixed full-history models scored 91.78 / 89.64, 88.43 / 88.54 and 86.81 / 87.85 on the corresponding pairs. Only the early pair exceeded that benchmark. Across both late dates, the benchmark earned 93.34, compared with 68.00 for fixed ridge and 96.12 for choosing each game's better ending with hindsight.

### Where the gain came from

This diagnostic was added after the primary analysis. For each policy, use its decision from the sustained game for both games of the pair, scoring that choice on each game's own endings. Subtract this score from actual play to measure the contribution of changing the choice after withdrawal. The sustained report is counterfactual in the withdrawal game. Only the evaluator can perform this calculation.

| Contribution to mixed minus standard late-pair score | Fit A | Fit B |
|---|---:|---:|
| Change in score using the sustained choice in both games | +2.78 [1.33, 4.28] | +2.63 [1.19, 3.99] |
| Change in the value of reacting to withdrawal | −0.41 [−1.33, 0.41] | −0.90 [−1.74, −0.09] |

The two mean contributions add to the primary contrast before rounding. The sustained choice alone accounted for the entire gain in both fits. Farm choices on sustained attacks fell from 34.03% to 25.93% in A and from 33.10% to 24.31% in B. The results support a shift toward the ridge. They give no evidence that the mixed models used late evidence more effectively.

### Shorter models and the paired penalty

These comparisons are secondary. The first two columns use ordinary squared error. The last two show how much the penalty changed the late-pair score, holding the training schedule fixed.

| Input | Standard A / B | Mixed A / B | Penalty gain on standard A / B | Penalty gain on mixed A / B |
|---|---:|---:|---:|---:|
| Current report | 82.52 / 83.74 | 82.47 / 83.97 | +0.12 / +0.12 | +0.17 / +0.52 |
| Four reports | 87.07 / 88.02 | 89.76 / 89.70 | −0.81 / −0.81 | −1.48 / −0.81 |
| Full history | 85.24 / 86.46 | 87.62 / 88.19 | −0.95 / −2.17 | −1.16 / −1.01 |

Four reports gained 2.69 [1.56, 3.82] and 1.68 [0.58, 2.78] under mixed training. Those models also solved zero turn-55 reversals under ordinary loss. The penalty reduced the late-pair score of every recurrent comparison. The mixed current-only model with the penalty got both choices right in eight turn-55 reversals in A and none in B. This variation argues against selecting a model from one fit.

### Next experiment

Separate learning **when to switch** from learning a stronger default. Hold the base policy fixed. Give a small correction model only the latest changes in the public reports, including differences over the last one and two turns. Train against the improvement from changing the base action. In a matched training-only comparison, sample rare reversals more often and include hard examples where reports change but the same action remains best. Measure the actual campaign cost of finding those examples. Keep the natural test distribution, sustained and earlier performance checks, and the paired response calculation above. Require a positive contribution from responding to withdrawal in both fits before claiming an improvement in adaptation.

## Reproduction

The [archive](results_v5_exposure.json.gz) contains all shared and substituted training branches, frozen model parameters, normalization statistics, the design and transfer outcomes. The design, fitted weights and training hashes were frozen before evaluation with SHA-256 `b24d60dffdcca20f7ef44ca4bb6d6bfb219c4eba8ec98ad52acb336ed079f9b5`.

Each curriculum used 672 decisions per fit. Sharing 528 unchanged cases per fit reduced the physical cost to 816 unique branch evaluations per fit. Training used 4,896 terminal games and 332,448 simulator steps across fits. Transfer used 6,480 terminal games and 453,168 steps. The total of **11,376 games and 785,616 steps** includes the separate clock replay at every branch. All 24 networks together used 5,760 optimizer updates. Locked evaluation games remain sealed.

From the repository root, use Node 22 and the research Python environment. Exact CPU refitting can depend on the numerical environment. Drop `--refit` to evaluate the stored parameters.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m research.grand_ppo.v5_exposure_report --refit
```

To regenerate both panels in a fresh directory, run the following commands.

```sh
out=results/v5_exposure_rerun
.venv/bin/python -m research.grand_ppo.v5_exposure_grid "$out" --workers 8
.venv/bin/python -m research.grand_ppo.v5_exposure "$out" --workers 8 --archive "$out/replay.gz"
.venv/bin/python -m research.grand_ppo.v5_exposure_report --archive "$out/replay.gz" --refit
```
