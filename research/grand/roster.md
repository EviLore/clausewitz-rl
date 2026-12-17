# Does one extra observation help against unfamiliar groups?

**Remembering one count helped both linear players. A nonlinear player using only the current report matched or exceeded their scores on the six new opponents.** Those six opponents all attacked the farm. In a [follow-up comparison](#nonlinear-controls-added-during-review), the benefit of memory survived in both quadratic fits only on the original four opponents, which include one that never attacks the farm.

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

The [visibility audit](recall.md#what-the-drop-measures) explains why a large decline is informative even when the opponent keeps pressing. It coincided with fewer opposing units near the farm on both persistent and temporary branches. The rule alone cannot tell us whether the opponent changed orders.

## Nonlinear controls added during review

These are **post hoc checks** on the same evaluation games. We chose the comparisons after seeing the linear results. The [control script](roster-controls.cjs) fits every coefficient and chooses regularization using the earlier training halves alone.

First, keep the original penalty and add two terms computed entirely at turn 56, the squared farm count and the product of the farm and ridge counts. On the six new opponents these models scored **92.38% and 90.625%**, exceeding linear players with memory by 1.56 [0.26, 2.99] and 0.65 [−0.65, 2.08] points. Only the first interval excludes zero. This simple change is enough to challenge a general claim that the earlier observation is necessary.

Second, compare all linear terms, squares and pairwise products with and without the earlier count (77 versus 65 terms). Form products before standardizing within each training fold. Use four [opening-level folds](review-policy.cjs) per training half, keeping each opening's opponents and both draws together. Maximize held-out match score over penalties 1, 0.1, 0.01, 0.001 and 0.0001, breaking ties toward larger penalties. Refit on the full half. The selected penalties for current and memory were 0.01 and 0.0001 for A, and 0.001 for both B models. The intervals below resample 64 whole evaluation openings and condition on those choices.

| Opponents | Fit | Quadratic current | Quadratic with memory | Memory gain in points [95% interval] |
| --- | --- | ---: | ---: | ---: |
| Six new, all attacking | A | 91.86% | 91.15% | −0.72 [−2.08, 0.52] |
| Six new, all attacking | B | 91.34% | 91.73% | +0.39 [−0.52, 1.30] |
| Six new plus the familiar ridge control | A | 91.46% | 92.19% | +0.73 [−0.67, 2.01] |
| Six new plus the familiar ridge control | B | 91.24% | 92.69% | +1.45 [0.56, 2.46] |
| Four familiar | A | 87.89% | 92.29% | +4.39 [2.05, 6.93] |
| Four familiar | B | 89.06% | 93.16% | +4.10 [2.15, 6.25] |

A low count at turn 56 can follow either an earlier attack or a quiet approach. Adding the no-attack ridge opponent to the six new opponents raised both estimated gains, but only one interval excluded zero. The stronger result on the familiar mixture cannot be attributed to that opponent alone. The opening remains scripted and the training labels use both endings.

**Sensitivity to training weights.** A further check gave each of the four training roles equal total weight by counting each ridge example four times, each full and small example twice and each temporary example once. The two linear models with memory then scored 88.87% and 88.67% on the six new opponents. On the sustained three-corps attack they scored 82.03% and 83.20%, compared with 82.81% and 83.20% originally. Equalizing role weights did not repair the weakness on that opponent.

## Protocol fixed before simulation

The [timing replication](recall.md) found an advantage over every policy based only on the current farm count. A second current count left room to match it. Test two harder questions. Can a player learn to exploit the earlier raw count when given all ten current fields, without a hand-coded difference? Does this transfer to different groups of opposing corps?

* Reuse the previous 128 openings as development data. Split in the runner's original order into two disjoint halves of 64 openings. Train each model separately on all nine distinct branches for each of two draws, with the same 1,152 examples and two turn-56 payoffs per example. No tuning on the new games. Each distinct branch has equal weight, giving 4/9 of training examples to temporary pressure, 2/9 to full persistent pressure, 2/9 to small persistent pressure and 1/9 to the ridge opponent. The four roles therefore have unequal frequency.
* Fit linear ridge regression to farm score minus ridge score. Center inputs, divide by training population standard deviation, ignore constant columns and leave the intercept unpenalized. Minimize mean squared error plus 0.01 times the sum of squared slopes. Choose the farm for a positive prediction and the ridge otherwise. Compare all ten current public summary fields against the same fields plus the turn-47 farm count. Give neither learner a difference, timing, opponent identity or hidden fields. Score the frozen drop-of-18 rule, each constant action and the better action for each game in hindsight as controls.
* Use 64 new opening seeds with two futures at the previous primary timing (pressure from 41, temporary withdrawal at 52). Keep the French opening, action menu and turn-56 decision fixed. The **primary** mixture gives equal weight to six new opponents. Each of corps groups {6,7}, {3,5,7} and {3,4,5,6} presses either persistently or temporarily. Evaluate the previous four opponents separately as a familiar control. Audit actual standing orders through turn 55. The groups specify orders requested by the opponent's policy, without assuming every order took effect.
* Score wins as 1, draws as 0.5 and losses as 0. Require positive gains from the additional input on each draw and positive lower endpoints in both 95% paired intervals on the primary mixture. Use 5,000 resamples of whole openings with opponents and draws together, conditional on each fitted model. Report separately for each group and for the familiar control. Compare with the better constant by reporting both. Treat timings, rosters and the Waterloo opening as fixed. Keep locked seeds 92001–92016 unused.

## Reproduction and cost

The [training archive](recall-v1.json) is now development data. Each of 128 fresh draws shares 37 opening turns across ten opponents. Each opponent adds 18 turns on the ridge, one 62-turn ending starting at 47 and two 53-turn endings starting at 56. The [runner](roster-run.cjs) used 128 × (37 + 10 × 186) = **242,816 simulator turns** for **3,840 endings**. Only the two turn-56 endings enter training and scoring.

Use Node 22 or later from the repository root.

```sh
node research/grand/roster-report.cjs
node research/grand/roster-controls.cjs
node research/grand/roster-sight.cjs
node --test research/grand/roster.test.cjs
out=$(mktemp -d)
node research/grand/roster-run.cjs --workers 6 --out "$out/roster.json"
cmp "$out/roster.json" research/grand/roster-v1.json
```
