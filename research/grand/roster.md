# Does one extra observation help against unfamiliar groups?

**One remembered count improved both linear players on the six new opponents.** Both already saw all ten current summary fields. Adding the number of fresh contacts near the farm nine turns earlier was worth **2.54 and 2.73 percentage points** on 768 games. The simpler [drop-of-18 rule](recall.md) remained competitive. Keep it as a benchmark for learning from a sequence of reports.

[Game records](roster-v1.json) · [Fitting and analysis](roster-report.cjs) · [Research roadmap](../../ROADMAP.md)

## Results on new openings

Each fit trained on a separate half of the previous timing study. A and B played the same 64 new openings, each with two future draws. The primary comparison covers six new opponents. The four familiar opponents share those same openings and draws. Scores give half credit for a draw. Intervals are in percentage points and condition on each trained player.

| Opponents | Fit | Current report | Add earlier count | Gain [95% interval] | Decisions changed |
| --- | --- | ---: | ---: | ---: | ---: |
| Six new | A | 88.28% | 90.82% | +2.54 [0.59, 4.49] | 54/768 |
| Six new | B | 87.24% | 89.97% | +2.73 [0.91, 4.56] | 64/768 |
| Four familiar | A | 87.11% | 92.38% | +5.27 [2.54, 8.20] | 38/512 |
| Four familiar | B | 87.11% | 91.99% | +4.88 [2.34, 7.42] | 33/512 |

The primary gain was positive on each future draw (+3.39 and +1.69 for A, +3.65 and +1.82 for B). On these opponents, always choosing the ridge scored 73.44%, always choosing the farm scored 48.57% and picking the better ending after seeing each result would score 98.63%. The frozen rule scored 90.10%. The learned players with memory differed from it by +0.72 [−0.78, 2.41] and −0.13 [−1.69, 1.63] points.

The regression predicts farm payoff minus ridge payoff. Both fits assigned a positive coefficient to the earlier count (+0.059, +0.054) and a negative one to the current count (−0.138, −0.134), in the original units. The model had access to both numbers separately. A larger decline made it favor the farm when the other fields were held fixed. The unequal magnitudes show that the current level also mattered.

### Where the benefit came from

Each pair of opponents uses the same corps until turn 52. One keeps pressing and the other switches back to the ridge. Each row has 256 games. Changes below compare the two trained players within a fit.

| Corps | Frozen rule | A gain [95% interval] | B gain [95% interval] |
| --- | ---: | ---: | ---: |
| 6, 7 | 93.75% | +1.95 [−0.78, 5.08] | +4.30 [1.17, 7.81] |
| 3, 5, 7 | 88.67% | +3.32 [−1.17, 7.81] | +3.13 [−0.78, 7.42] |
| 3, 4, 5, 6 | 87.89% | +2.34 [0.39, 4.69] | +0.78 [−0.78, 2.34] |

No individual group passed the two-fit criterion on its own. A descriptive breakdown after scoring found that temporary attacks accounted for 17 of A's 19.5 extra match points and 16 of B's 21. For corps 3, 5 and 7 both fits gained 11 points in 128 temporary attacks and lost 2.5 and 3 points in 128 persistent attacks. In the persistent case always choosing the farm scored 97.27%, compared with 82.81% and 83.20% for the learned players with memory. Opponent frequency matters.

Every designated corps held a farm attack order at some point by turn 55 on every new draw. The mean numbers subsequently holding a ridge order on the temporary branches were 1.88, 2.51 and 2.97 for the two-, three- and four-corps groups. The audit records orders. It cannot establish physical arrival.

These comparisons isolate the usefulness of one extra observation for a linear player on this opening. They leave open whether a stronger player seeing only the present could match it. The start and withdrawal dates are familiar, the French opening is scripted and training uses both simulated endings. Independent plan discovery and transfer beyond Waterloo remain open.

## Protocol fixed before simulation

The [timing replication](recall.md) found an advantage over every policy based only on the current farm count. A second current count left room to match it. Test two harder questions. Can a player learn to exploit the earlier raw count when given all ten current fields, without a hand-coded difference? Does this transfer to different groups of opposing corps?

* Reuse the previous 128 openings as development data. Split in the runner's original order into two disjoint halves of 64 openings. Train each model separately on all nine distinct branches for each of two draws, with the same 1,152 examples and two turn-56 payoffs per example. No tuning on the new games.
* Fit linear ridge regression to farm score minus ridge score. Center inputs, divide by training population standard deviation, ignore constant columns and leave the intercept unpenalized. Minimize mean squared error plus 0.01 times the sum of squared slopes. Choose the farm for a positive prediction and the ridge otherwise. Compare all ten current public summary fields against the same fields plus the turn-47 farm count. Give neither learner a difference, timing, opponent identity or hidden fields. Score the frozen drop-of-18 rule, each constant action and the better action for each game in hindsight as controls.
* Use 64 new opening seeds with two futures at the previous primary timing (pressure from 41, temporary withdrawal at 52). Keep the French opening, action menu and turn-56 decision fixed. The **primary** mixture gives equal weight to six new opponents. Each of corps groups {6,7}, {3,5,7} and {3,4,5,6} presses either persistently or temporarily. Evaluate the previous four opponents separately as a familiar control. Audit actual standing orders through turn 55. The groups specify orders requested by the opponent's policy, without assuming every order took effect.
* Score wins as 1, draws as 0.5 and losses as 0. Require positive gains from the additional input on each draw and positive lower endpoints in both 95% paired intervals on the primary mixture. Use 5,000 resamples of whole openings with opponents and draws together, conditional on each fitted model. Report separately for each group and for the familiar control. Compare with the better constant by reporting both. Treat timings, rosters and the Waterloo opening as fixed. Keep locked seeds 92001–92016 unused.

## Reproduction and cost

The [training archive](recall-v1.json) is now development data. Each of 128 fresh draws shares 37 opening turns across ten opponents. Each opponent adds 18 turns on the ridge, one 62-turn ending starting at 47 and two 53-turn endings starting at 56. The [runner](roster-run.cjs) used 128 × (37 + 10 × 186) = **242,816 simulator turns** for **3,840 endings**. Only the two turn-56 endings enter training and scoring.

Use Node 22 or later from the repository root.

```sh
node research/grand/roster-report.cjs
node --test research/grand/roster.test.cjs
out=$(mktemp -d)
node research/grand/roster-run.cjs --workers 6 --out "$out/roster.json"
cmp "$out/roster.json" research/grand/roster-v1.json
```
