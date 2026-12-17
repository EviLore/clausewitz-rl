# When should a player wait for another observation?

**Waterloo, 17 December 2026.** Waiting for a later view helped. Learning which positions deserve the wait gave no reproducible advantage over reviewing every position at a single well-chosen time. Keep the fixed-time rule as the baseline. The strongest one scored **88.6%** on the main check. Even choosing after seeing all seven final results would have scored only **96.6%**.

[Roadmap](../../ROADMAP.md) · [Simulation](review-game.cjs) · [Learning](review-policy.cjs) · [Analysis](review-report.cjs) · [Main archive](review-v1.json) · [Supplementary archive](review-scatter-v1.json)

## Protocol

The [first benchmark](adaptive.md) found that a turn-29 rule could choose a useful destination after seeing an opponent change priorities. It struggled with changes in the last few turns before the choice. The next question is whether **choosing when to decide** beats making the same choice at one well-selected time.

These choices and evaluation criteria were specified before reading the new simulation results. This is a development experiment. It uses Waterloo, the campaign verdict, the four-order French cap and the Phase 5 challenger opening. No locked seeds are used.

### The cost of waiting

At turns 29, 38 and 47, just before a new Press phase, the player may keep the farm plan through the close, switch I Corps and Guard to the ridge or eastern objective through the close, or wait until the next review. Waiting means nine more turns of the existing farm cycle. Movement, battles, fatigue, losses and deliveries all resolve normally. Turn 47 requires a decision. The player cannot undo a commitment. There is no artificial waiting penalty.

A shared trajectory that stays on the farm provides the observations at all three opportunities. Fork it before each review for the two alternative destinations. This yields seven distinct candidate histories per position. Choosing the farm at any review has the same terminal result. No player sees an observation from after it commits. A live replay must match the corresponding archived outcome.

### Fit and evaluation

* Fit two models independently using 32 seeds each, starting at 142001 and 143001. Both panels balance ordinary staff with rear and east priorities starting on turn 13 or 29. One seed is a group of five opponents. All seven actions for a position share the original engine randomness.
* Use terminal score (win 1, draw 0.5, loss 0). Learn the value of waiting by rolling a later policy forward on positions excluded from its fit. Work backward from turn 47. All fitting, including the choice of the strongest fixed review time, groups the folds by opening seed. The decision trees use only ten public fields at the current review.
* Evaluate both fits on the **same** 64 fresh seeds starting at 144001. The main comparison is the sequential policy minus the fixed review time selected by grouped cross-validation. Report all three fixed-time results as well. Require a positive paired interval on both fits to call the timing gain replicated. Check the roadmap's ten-point criterion separately. Repeated fits share evaluation draws and cannot be counted as additional independent seeds.
* Test changed timing on 32 seeds starting at 145001, switching on turns 25 and 37. Test new reactive opponents on 32 more starting at 146001. Keep these two stress tests separate. No model or hyperparameter selection uses their results.
* Report paired 95% bootstrap intervals using whole opening seeds and all opponent variants together. Include the previous frozen turn-29 tree, the best unconditional action chosen on the fit panel and the best fixed review rule. Permute whole chosen actions across opponents within seed to preserve the exact revision rates and destinations. To test timing alone, use the same fixed-turn plan selectors at the learned review times and at permuted review times.

If comparisons disagree across fits or the fixed-time baseline wins, retain that baseline. The seven outcomes also provide a way to check whether the advantage of delayed decisions is large enough to justify a more complicated controller. A policy choosing these scripted destinations does not establish independent strategy discovery.

### Supplementary seed check

A simulator review during collection found that adjacent seeds give adjacent first priority draws on each turn. The 64 consecutive check seeds cover an arc of only 0.0244 of the unit circle for that draw. Before scoring the experiment, we added a separate check of the same five opponent variants on 64 seeds dispersed across the 32-bit range. Derive each with `continuationSeed(checkSeed, 0, "review-scatter-v1")` and use it from the start of the game. Keep both learned rules, the primary comparison and all original panels unchanged. Treat the supplementary panel separately and do not use it to select a model.

## What the player learned

Fit A and fit B used disjoint training games. Each learned three fixed-time rules and a policy that could wait. All trees could split twice along a path and required at least 10% of training examples per leaf, rounded up, with a minimum of two. They saw cohesion, fresh reports, fresh horse reports, stale reports, ownership of each objective and counts of fresh reports within six hexes of each objective.

To assign a score to waiting, we held out one of four groups of seeds, learned the remaining decisions on the other groups and used those decisions on the held-out games. At turn 29 this required refitting the entire turn-38 and turn-47 procedure inside each fold. Ties favored keeping the farm, then ridge, east and finally waiting. All three fixed-time trees were also evaluated out of fold. The highest mean score selected a single review turn, with ties going to the earlier turn.

| Training fit | Turn 29 | Turn 38 | Turn 47 | Selected review | Best unconditional action |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 68.4% | 81.6% | 88.4% | 47 | Ridge on 38 |
| B | 61.3% | 88.8% | 85.3% | 38 | Ridge on 38 |

Both fits learned exactly the same **turn-38 fixed rule**. With at least 21 fresh reports near the farm, stay there. Otherwise choose the east if there is any fresh report near it and the ridge if there is none. Their turn-47 rules differed. Fit A sometimes committed on turn 29 when cohesion was high. Fit B always waited at that point.

## Evaluation

The bold column entry in each row is the fixed-time comparator selected during training. Scores are percentages. Differences are learned timing minus the selected comparator in percentage points. Delay counts turns since the first opportunity to commit, including commitments to the farm.

| Panel | Fit | Turn 29 | Turn 38 | Turn 47 | Learned timing | Difference [95% interval] | Mean delay |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | A | 63.4 | 84.1 | **88.6** | 87.0 | −1.6 [−5.0, +1.6] | 9.3 |
| Main | B | 64.4 | **84.1** | 78.6 | 83.1 | −0.9 [−3.8, +2.0] | 14.8 |
| Dispersed seeds | A | 63.9 | 86.1 | **87.2** | 87.7 | +0.5 [−3.1, +3.9] | 9.0 |
| Dispersed seeds | B | 63.8 | **86.1** | 81.9 | 88.4 | +2.3 [−0.8, +5.6] | 14.9 |
| Changed timing | A | 65.9 | 65.6 | **81.3** | 71.3 | −10.0 [−14.4, −5.3] | 10.6 |
| Changed timing | B | 66.9 | **65.6** | 72.2 | 73.4 | +7.8 [+3.8, +11.9] | 16.2 |
| Reactive | A | 44.5 | 90.6 | **89.1** | 90.6 | +1.6 [0.0, +4.7] | 9.0 |
| Reactive | B | 49.2 | **90.6** | 90.6 | 90.6 | 0.0 [0.0, 0.0] | 18.0 |

On the main panel each rule played the same 320 games. A win counts once and a draw counts half. The margin is the mean difference in final objective scores. Organization losses count games where France was no longer standing.

| Policy | Wins | Draws | Losses | Margin | Organization losses | Decisions on 29 / 38 / 47 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, learned timing | 275 | 7 | 38 | +2.00 | 25 | 66 / 178 / 76 |
| A, fixed 47 | 278 | 11 | 31 | +2.27 | 17 | 0 / 0 / 320 |
| B, learned timing | 262 | 8 | 50 | +2.03 | 26 | 0 / 113 / 207 |
| B, fixed 38 | 264 | 10 | 46 | +1.95 | 31 | 0 / 320 / 0 |

We used 5,000 paired bootstrap samples of whole opening seeds per panel. Intervals condition on the fitted rules, opponents and seed panel. They exclude training variability and are unadjusted for multiple comparisons. The [engine](../../docs/grand/engine.js) seeds the [random generator](../../docs/grand/atlas.js) anew each turn. Its first draws from seeds 63 apart differ by `1664525 × 63 / 2³²` modulo one. The dispersed panel checks sensitivity to that structure. Neither panel establishes a timing win.

### Which comparison matters?

* **Against a fixed plan.** Ridge on 38 scored 62.0% on the main panel. The two policies gained 25.0 [20.5, 29.5] and 21.1 [16.3, 25.8] points. The previous frozen turn-29 tree scored 66.1%. Both comparisons reward choosing a destination from newer evidence.
* **Against random assignment.** Permuting whole decisions among opponents within a seed scored 53.2% and 50.9%. This preserves the number of revisions of each kind at each date. The policies cleared the roadmap's ten-point fixed-plan target on this familiar mixture and lost performance when decisions were reassigned. The model uses only the current view at each decision. This control does not establish that it uses a remembered history.
* **Against random timing.** Keep the same three fixed-time destination trees and use either the policy's actual stopping dates or a permutation of those dates among opponents. Matching the date to the position gained 6.4 [3.9, 8.9] and 2.3 [0.3, 4.3] points. Both permutation controls use exact expectations, including possible self-matches. A scheduled review still did as well as learned timing on the main panel within uncertainty.

### Where it breaks

When the Coalition switched to the rear on turn 37, fit A committed on turn 38 in 26 of 32 games. It chose the farm in 25 games and scored 21.9% overall against that switch. Its fixed turn-47 rule scored 96.9%. Fit B waited until turn 47 in all 32 games, picked the farm 20 times and scored 37.5%. Its fixed turn-38 rule scored just 6.3%. Both the decision time and the destination rule changed the outcome.

The two reactive opponents used Coalition reports from turn one. One redirected up to three nearby mobile corps to the owned flag with the most fresh reports within six hexes. The other asked Left and Horse to screen the closest fresh report within twelve hexes. These redirects applied only when a destination changed. Ordinary staff could fill free slots and retask corps whose destinations matched. Both French policies kept the farm in all 64 games. Their 90.6% score and zero permutation loss provide no evidence for adaptation to those opponents.

### How much room remains?

As a diagnostic after scoring, we looked at the best realized result available in each game. An observer who knew the outcomes of all seven continuations could score 96.6% on the main panel. At turn 47 alone, perfect destination choices scored 93.4%. At turn 38 alone they scored 92.0%. These are upper bounds for these particular games. Against A's actual 88.6% fixed rule, even perfect foresight leaves only 8.0 points. The roadmap's ten-point criterion applies to the fixed **plan** comparison. Demanding ten points for timing alone here would exceed the available gain against A.

**[Follow-up at Papelotte](window.md).** The new opening made early commitment important for scoring the ridge. On a pair of initially indistinguishable opponents, fresh reports helped at the later date. Neither fit reliably improved on a common early order. Keep the fixed-time selectors and the separate [from-scratch PPO experiment](../grand_ppo/V3.md) as controls.

## Reproduce

The [main run](review-v1.json) contains 864 positions and 6,048 outcomes. The [supplement](review-scatter-v1.json) adds 320 positions and 2,240 outcomes. Each row stores the three reviews in chronological order and results in the order farm, ridge 29, east 29, ridge 38, east 38, ridge 47, east 47. The [previous archive](adaptive-v1.json) supplies only its original fit examples to reconstruct the frozen tree. The analysis emits both policies, the controls, per-opponent results, intervals and diagnostic bounds.

Run from the repository root with Node 22 or later. The first command scores the saved games without rerunning campaigns.

```sh
node research/grand/review-report.cjs
node --test tests/grand.test.cjs research/grand/*.test.cjs
```

Rebuild the games into an empty directory and compare them byte for byte.

```sh
out=$(mktemp -d)
node research/grand/review-run.cjs --workers 6 --out "$out/main.json"
node research/grand/review-scatter.cjs --workers 5 --out "$out/scattered.json"
node research/grand/review-report.cjs "$out/main.json" "$out/scattered.json"
cmp research/grand/review-v1.json "$out/main.json"
cmp research/grand/review-scatter-v1.json "$out/scattered.json"
```
