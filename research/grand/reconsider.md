# When should the player wait for another report?

**Keep the scheduled turn-56 review for this opening.** Both training panels chose it. Against the four main opponents, using fresh reports at that date earned 11.52 and 12.11 percentage points over choosing from older reports at the same execution time. Learning when to review added less than a point over the scheduled review in each fit. Both timing intervals included zero.

## Results on fresh openings

Each row covers 512 games. A and B used independent training panels and the same evaluation games. Gains are percentage points with paired 95% intervals over opening seeds, conditional on the fitted rules.

| Fit | Turn 47 | Turn 56 | Learned timing | Waited | Gain over 56 [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 76.95% | 89.06% | 89.65% | 271/512 | +0.59 [−0.39, +1.56] |
| B | 77.54% | 89.26% | 90.04% | 284/512 | +0.78 [−0.59, +2.15] |

On the second future draw both timing gains were exactly zero. Even choosing the better of these two fitted decisions separately for every game with hindsight would score only 92.58% and 92.38%. Restricting the trees to local counts and changes since turn 43 also failed the timing test.

Delaying the turn-47 choice until 56 changed the main scores by +0.20 and 0.00 points. A separate blind player trained specifically for turn 56 using only the turn-47 view scored 77.54% and 77.15%. The corresponding fresh-report gains were +11.52 [8.59, 14.45] and +12.11 [9.18, 15.04].

### Could the player tell a temporary attack from a sustained one?

On these 128 main pairs the French histories match at turn 47. A comparator given all the outcomes but forced to use one common schedule per pair could score at most **64.06%**. It could keep the ridge or return to the farm at 47 or 56. The scheduled turn-56 players beat that bound, their blind controls and a fair-coin swap of the two late reports on both draws.

| Fit | Pairs with different choices | Blind | Shuffled | Fresh | Gain over common schedule [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 94/128 | 59.77% | 54.88% | 83.98% | +19.92 [15.23, 24.61] |
| B | 90/128 | 58.98% | 56.45% | 85.55% | +21.48 [17.19, 25.78] |

### Transfer and short memory

| Panel | Scheduled 56, A / B | Learned timing, A / B | Gain from remembering turn 47 at 56, A / B |
| --- | ---: | ---: | ---: |
| Main | 89.06% / 89.26% | 89.65% / 90.04% | +2.54 / +1.56 |
| Strength | 86.23% / 86.13% | 84.77% / 84.77% | +2.73 / +0.78 |
| Shifted | 78.91% / 81.05% | 79.10% / 82.23% | +5.08 / +11.82 |
| Simultaneous | 78.91% / 78.32% | 74.22% / 71.68% | +0.39 / +2.15 |

Increasing the smaller attack to three corps hurt both timing policies relative to the fixed date. The full and temporary games were reused unchanged. In the shifted panel the scheduled players chose different destinations on just 6 and 17 of the 128 full/temporary pairs. They scored 65.63% and 71.88% there, below a 95.70% common-schedule ceiling. With a simultaneous withdrawal, all 128 pairs still had identical histories on 56, and shuffling had exactly zero effect. The stable and smaller opponents could still produce distinct observations. A gain over the blind player across all four opponents cannot establish that the withdrawal was detected.

The last column compares local counts alone against adding their changes since 47, holding the review at 56. **Only the shifted panel passed in both fits**, with gains of +5.08 [2.73, 7.62] and +11.82 [9.18, 14.55]. It moved the start of pressure from 43 to 41 and the withdrawal from 48 to 52. The [follow-up](recall.md) varies these dates independently on fresh openings.

## Protocol fixed before training and evaluation

The [frozen pressure test](pressure.md) found that a full and temporary attack look identical at the first review. The old trigger sent France back to the farm on 190 of 192 temporary attacks. Reusing it nine turns later fixed many of those mistakes and missed many sustained attacks. Test fresh training on different openings. Keep the Coalition policies, public observations, Phase 5 opening, split on turn 29, ridge on turn 38, order limits and match scoring from the pressure test.

Use two training panels of 48 new openings with one future each. Each opening sees all four opponents from the pressure test. On 64 different openings with two future draws each, evaluate the following balanced groups separately. All groups share the same draws and stable ridge opponent. Each label below describes a Coalition order schedule.

| Panel | Full and temporary pressure begin | Temporary reverts to ridge | Smaller persistent attack |
| --- | ---: | ---: | --- |
| Main | 43 | 48 | Corps 3 and 4 from 43 |
| Strength | 43 | 48 | Corps 3, 4 and 5 from 43 |
| Shifted | 41 | 52 | Corps 3 and 4 from 41 |
| Simultaneous | 45 | 56 | Corps 3 and 4 from 45 |

Each group has one stable opponent, one full persistent attack, one temporary attack and one smaller persistent attack. In the last group the withdrawal is still hidden at the second decision. No policy sees the opponent identity, schedule or alternate ending. Release no locked seeds (92001–92016).

1. **Primary timing test.** On turn 47, choose to act now or wait. Acting commits to the farm or ridge for the rest of the game. Waiting keeps the ridge until turn 56, then chooses once. Use the same two destination rules in scheduled and adaptive play. Fit separate greedy depth-two return trees over the ten public fields for each date. Hold out entire opening seeds in four folds and give the timing tree the realized scores of each date's held-out choice as labels. Pick the better scheduled date by these same held-out means, with ties to 47. Fit the final destination trees on all training examples. Require adaptive timing to beat both fixed dates in both training panels on the main evaluation. Report the comparison with the training-selected date as well.
2. **Fresh evidence at fixed cost.** Compare the turn-56 destination tree with a tree trained to choose the turn-56 action using only turn-47 fields. Also compare with the turn-47 choice executed late. Test the advantage of observing turn 56 over the trained early-information rule on the main mixture and on the matched full/temporary pair. Shuffle the pair's late reports with probability one half, keeping their common history. For evidence of resolving that pair require both fits to beat the blind policy, shuffle and the pairwise hindsight ceiling for any single common schedule (return at 47, return at 56, or keep the ridge). A simultaneous withdrawal must yield identical full histories and zero shuffle effect.
3. **Locations and memory.** Repeat as secondary comparisons with local counts around the farm and ridge, their difference and the change in each of those three numbers since turn 43. Isolate shorter memory at a scheduled turn-56 review by comparing a tree with the three current local fields against the same tree family with their changes since 47. Both observe only the waiting path. Check whether changes help relative to the current local fields alone. Do not select a family or threshold using evaluation outcomes.
4. **Uncertainty.** Score wins as 1, draws as 0.5 and losses as 0. Use paired differences with 5,000 resamples of whole opening seeds, preserving all opponents and draws. For each specified positive comparison require the lower endpoint of the pointwise 95% interval above zero and positive gains on both draws in both fits. Evaluate the additional panels separately as transfer checks. Report failures and distinguish training variability from uncertainty conditional on a fitted policy.

## Reproduction and cost

The [archive](reconsider-v1.json) contains 96 training draws with four opponents apiece and 128 evaluation draws with 11 distinct opponent schedules apiece. Shared games count once. Each draw shares 37 opening turns. Each opponent adds 18 turns on the ridge, a 62-turn farm ending from turn 47 and two 53-turn endings from turn 56. That gives 224 × 37 + 1,792 × 186 = **341,600 simulator turns** for **5,376 endings**.

Run from the repository root with Node 22 or later. The [reporter](reconsider-report.cjs) refits from saved games. The [runner](reconsider-run.cjs) regenerates the game records.

```sh
node research/grand/reconsider-report.cjs
node --test research/grand/pressure-policy.test.cjs research/grand/reconsider.test.cjs
out=$(mktemp -d)
node research/grand/reconsider-run.cjs --workers 6 --out "$out/reconsider.json"
cmp "$out/reconsider.json" research/grand/reconsider-v1.json
```
