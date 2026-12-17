# Can short public histories improve the split correction?

## Protocol fixed before scoring the new positions

Use the split opening and farm/ridge correction from [the paired study](pair.md). On the original fit and replicate panels separately, replay only the 16 openings × three opponents per panel. Use the [position simulator](position-game.cjs) to retain French observations at turns 29 through 38 inclusive. Verify both starts' late reports and all four endings against the old archive before attaching the split history. These replays recover missing observations. They add no independent training games.

Fit three nested rule sets, each limited to a single threshold or constant action. Optimize mean terminal score (win 1, draw 0.5, loss 0) using only split-start training payoffs.

1. **Current** uses the turn 38 fresh contact count. Require the original paired-study cutoffs, 22 on fit A and 23 on fit B, with ridge at or below the threshold.
2. **Contacts** adds fresh counts 1, 3, 5 and 9 turns earlier and the four changes from those counts to turn 38.
3. **Orders** also adds the numbers of French pending orders and orders due now at lags 0, 1, 3, 5 and 9, plus the ten-turn sum for each count.

Use the floored midpoint of every adjacent pair of distinct training values. Break ties in favor of a constant, then the earlier feature in the above order, lower threshold and farm for the lower side. Keep pending counts before due counts and ascending lags within each family. Prefer farm for tied constants. Report each feature's distinct training values and whether it varies at a fixed current count. As diagnostics also freeze the best nonconstant threshold within each added family alone if one exists. This tests what a history-only choice can do even if the nested winner never uses it. Report these diagnostics separately. Never choose a model using evaluation returns.

On the independent [position panel](position.md), use all 96 openings × two futures × three opponents per comparison. Score familiar and novel mixtures separately at five turns of warning, then repeat at nine turns for reference. Share the staff game across dates. Compare Contacts minus Current, Orders minus Contacts, and Orders minus Current. Compare each diagnostic rule with Current. Require a positive lower endpoint on the paired 95% interval and a positive gain on each future for both fits to call an improvement within a mixture. Draw 5,000 bootstrap samples of whole opening seeds. The intervals are pointwise and both training fits share evaluation games. Report action disagreements to separate unchanged decisions from equal average returns.

These are restricted tests of public counters. The number of candidate thresholds grows with the feature list even though every policy asks at most one question. A negative result leaves open interactions, richer histories, other starts and longer campaigns.

## Frozen fits

The 96 training replays matched both starts, all late observations and all 384 endings from the original archive. Collecting these histories cost 96 × (28 + 2 × 9 + 4 × 71) = 31,680 simulator turns. The [history archive](history-train.json) retains the split trace and job identifiers. The [original archive](pair-v1.json) supplies the rewards.

| Panel | Current rule for ridge | Best added contact rule for ridge | Current fit score | Added rule fit score | Selected by Contacts and Orders |
| --- | --- | --- | ---: | ---: | --- |
| A | At most 22 contacts | Drop of at least 8 since turn 29 | 91.67% | 91.67% | Current |
| B | At most 23 contacts | Drop of at least 7 since turn 29 | 81.25% | 82.29% | Nine-turn change |

All eight added contact features varied among training games with the same current count in each panel. The selected rule in B gained just 0.5 total match points across 48 training games. In A, the contact change tied the current count and lost the simplicity tie-break. For that reason the nested Contacts policy cannot improve in both fits. The separately frozen change rules can still test whether contact history helps on new openings.

All 96 split traces had one pending French order due at turn 30 and none pending at the other nine observations. All 12 delivery features were constant. No delivery-only threshold exists on these training games. Orders necessarily makes the same decisions as Contacts. This result cannot test the value of remembering orders when their timing varies.

## Results on new openings

**Adding history did not improve the selected policies on either opponent mixture.** With five turns of warning, fit B changed six of 576 decisions against familiar opponents and one of 576 against new opponents. Its score fell by 0.09 and 0.17 percentage points respectively. Fit A kept the same rule throughout. Orders and Contacts made identical choices in every game.

The table compares each frozen nine-turn contact change rule with its own Current rule. In A the change rule is a separate diagnostic. In B it is also the rule selected by both Contacts and Orders. Each row covers 96 openings, two futures and three opponents. Gains and intervals are in percentage points, calculated before rounding scores.

| Opponents | Warning | Fit | Current | Change rule | Changed choices | Gain [95% interval] | Gain by future |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | 5 turns | A | 87.93% | 88.11% | 8 | +0.17 [−0.35, +0.69] | +0.35, 0.00 |
| Familiar | 5 turns | B | 88.19% | 88.11% | 6 | −0.09 [−0.52, +0.35] | +0.17, −0.35 |
| New | 5 turns | A | 72.14% | 71.96% | 4 | −0.17 [−1.04, +0.52] | −0.35, 0.00 |
| New | 5 turns | B | 71.79% | 71.61% | 1 | −0.17 [−0.52, 0.00] | −0.35, 0.00 |
| Familiar | 9 turns | A | 88.72% | 88.63% | 5 | −0.09 [−0.43, +0.17] | −0.17, 0.00 |
| Familiar | 9 turns | B | 88.54% | 88.11% | 12 | −0.43 [−0.95, 0.00] | −0.69, −0.17 |
| New | 9 turns | A | 88.72% | 88.72% | 0 | 0.00 [0.00, 0.00] | 0.00, 0.00 |
| New | 9 turns | B | 88.54% | 88.54% | 0 | 0.00 [0.00, 0.00] | 0.00, 0.00 |

The intervals hold the training fits fixed and resample evaluation openings. Every comparison of identical rules has zero gain on both futures and a [0, 0] interval by construction. Even the separately tested change rules disagreed with Current on at most 12 of 576 games. The small effects therefore tell us little about a policy that can use multiple observations together.

## Reproduction

Run the [reporter](history.cjs) from the repository root on Node 22 or later. The first two commands use just the old training archives. The third scores the frozen choices on the position study. The JSON keys `contacts`, `orders` and `pastOnly` compare against Current. The key `pastOnly` restricts selection to the eight added contact features, including changes that also use the current observation.

```sh
node research/grand/history.cjs --train
node --test research/grand/history.test.cjs
node research/grand/history.cjs research/grand/position-v1.json
```

To regenerate the training histories in a fresh directory and check them against the saved file, run the following commands. The simulation uses two workers.

```sh
out=$(mktemp -d)
node research/grand/history.cjs --replay "$out/history.json"
cmp "$out/history.json" research/grand/history-train.json
```
