# Can two continuations teach the correction?

**Yes, on this Waterloo opponent mixture.** Both independent fits that started with I Corps at the farm and Guard at the ridge scored **89.8%** on the original timing, using only the count of fresh contacts to decide where to concentrate. Both fits starting with the corps together also beat their fixed controls. The evidence for using new observations is stronger than the evidence for splitting the corps.

[Larger search](assignment.md) · [Protocol](#prospective-follow-up) · [Game records](pair-v1.json) · [Reproduce](pair-report.cjs)

## Results

Each fit used 48 training positions and only two endings at each. Every learned rule sent both corps to the ridge when the fresh contact count was at or below its cutoff, and to the farm otherwise. The fixed comparator for **this experiment** selected one of those two endings during training. The larger study that searched 81 fixed schedules used different games and a stronger fixed comparator.

| Start and fit | Cutoff | Fixed choice | Fixed score | Learned score | Gain in points [95% interval] | Shuffled view |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Split A | 22 | Farm | 58.1% | 89.8% | +31.8 [29.7, 33.3] | 58.9% |
| Split B | 23 | Ridge | 60.7% | 89.8% | +29.2 [23.7, 34.4] | 58.9% |
| Joint A | 23 | Ridge | 60.4% | 86.7% | +26.3 [19.8, 31.8] | 56.3% |
| Joint B | 21 | Ridge | 60.4% | 87.0% | +26.6 [19.8, 32.3] | 56.3% |

On the 192 main games, each split rule finished 172 wins, one draw and 19 losses. France lost organization ten times and its mean objective margin was +2.16 and +2.17 respectively. Joint A finished 165/3/24 and joint B 166/2/24. Both had 14 organization losses and mean margins of +1.73 and +1.74.

The advantage of the split start over the joint start was +3.1 [−2.6, +9.1] and +2.9 [−2.9, +8.6] points. On the second future draw each split rule trailed by 0.5 points. Neither passed the criterion for a split advantage.

### How much warning is useful?

The same players, game seeds and future streams were reused at each date. Each cell is the match score across ordinary staff and the two changing opponents, with draws worth half a win. Moving the date also changes the opponents' actions in the game. The shuffle control isolates the effect of matching a correction to its own observation within that mixture.

| Turns between change and decision | Split A | Split B | Joint A | Joint B | Split gain over shuffle, A / B |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 89.8% | 89.8% | 86.7% | 87.0% | +30.9 / +30.9 points |
| 5 | 90.9% | 91.4% | 86.5% | 83.9% | +30.8 / +31.3 points |
| 1 | 69.0% | 76.3% | 70.3% | 61.2% | +10.6 / +17.3 points |
| 0 | 58.6% | 58.6% | 55.2% | 55.2% | 0.0 / 0.0 points |

Both split rules sent the corps to the ridge on all 64 rear changes with nine turns of warning. With five turns of warning that count was 63 for A and 64 for B. With only one turn it was 22 and 38. At zero warning every matched trio had identical observations and choices. Shuffling the views then had exactly zero effect for all four rules.

### A narrower result to test again

With five turns of warning, the split start led by 4.4 [0.5, 8.3] points for A and 7.6 [2.3, 13.0] for B. This was one of several timing comparisons. The two fits shared evaluation games, and the original nine-turn comparison did not show a reliable advantage. Treat the five-turn finding as a lead.

After seeing the results, we replayed each joint player's chosen final destination on the paired split opening in the saved outcome matrix. Keeping that destination fixed while changing the opening improved the score by 4.9 points [1.0, 8.9] for both fits. Allowing each split player's own correction accounted for another −0.5 points for A and +2.6 for B. This diagnostic uses both histories and cannot be deployed. It suggests testing whether early positioning explains more of the gain than the information gained from splitting.

The next test should freeze these four rules, repeat the five-turn comparison on unused seeds and vary the opponent behaviors. Keep the opening and the correction separate in the analysis. A useful new policy should also survive changes outside the original opponent mixture.

## Prospective follow-up

We designed this replication **after** seeing the results of the [independent assignment study](assignment.md). With the final choice restricted to moving both corps to the ridge or both to the farm, two independently fitted trees used only the number of fresh contacts. Their cutoffs differed by a single contact. The earlier full search selected this problem. The question here is how cheaply a player can learn the correction once the choices are specified.

Freeze two starting orders at turn 29. The split start sends I Corps to the farm and Guard to the ridge. The joint start sends both to the farm. At turn 38 each player can choose only between concentrating at the farm or concentrating at the ridge. Train a single threshold on the number of fresh contacts. Fit both directions and include constant actions, using the mean terminal score on the training games. Use only the two endings following that player's own start. The matching fixed baseline is its better constant action from training. Both starts use exactly the same training budget.

Use two groups of 16 fresh opening seeds with one future each and three opponents, ordinary staff and rear and east redirects from turn 29. Evaluate both fits without modification on 32 other seeds with two futures each. Repeat the same openings and futures moving the redirect to 33, 37 and 38. The staff game is shared across dates. The last date is a negative control. All three opponent views must match at the instant of that decision. No selection uses these later dates.

On the original timing, require both fits to gain at least ten points over their own fixed baseline with positive 95% paired intervals and positive gains on both future draws. Test for an extra benefit from a split start by requiring positive intervals and positive gains on both draws for split minus joint in both fits. Compute the exact expected score when reassigning the views within each opening and draw. Use 5,000 paired bootstrap resamples of whole seeds. Report the matched timing sensitivity separately. These opponents and this map are familiar. This is a new-seed check of a menu identified by search, with the locked panel still unused.

## Cost and reproducibility

A single policy fit uses 16 seeds × three opponents × two outcomes, for 96 endings. The corresponding simulator cost is 48 × (28 opening turns + 9 turns before the correction + 2 × 71 turns after it) = **8,592 turns**. The same 48 positions with all 81 schedules cost 281,280 turns. The two-choice fit therefore needs about 3.1% as many simulated turns given the preselected action menu. This calculation excludes the original search, validation, held-out games and implementation overhead. It measures simulator work, not wall time.

The [runner](pair-run.cjs) shares the first 28 turns of each position across both initial assignments. Each position has four endings. The training collection uses 96 positions across the two training groups and the evaluation uses 576 positions. Ordinary staff is run once per opening and draw and reused for the four timing comparisons. The full [archive](pair-v1.json) contains 2,688 endings. The [analysis](pair-report.cjs) reads only the two relevant endings of each training position per starting assignment. It prefers constant actions in a tie, then the lower threshold and lower destination ID. Split and joint starts use the same opening seeds and future draws. They can lead to different observations and orders.

Reproduce from the repository root with Node 22 or later. The first command uses only the saved games.

```sh
node research/grand/pair-report.cjs
node --test research/grand/pair-report.test.cjs
out=$(mktemp -d)
node research/grand/pair-run.cjs --workers 4 --out "$out/pair.json"
cmp research/grand/pair-v1.json "$out/pair.json"
node research/grand/pair-report.cjs "$out/pair.json"
```
