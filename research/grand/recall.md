# Can a previous farm report change the best decision?

**Yes, when the current observation is limited to the number of contacts near the farm.** On the primary timing, the frozen rule using two observations scored **93.21%**. Even choosing the best action in hindsight for each distinct current farm count could earn only **85.45%**. The difference was +7.76 percentage points [5.18, 10.06] on 128 fresh openings. Giving the comparator a second current count, near the ridge, narrowed the gap to an inconclusive +1.32 [−1.66, 1.95].

## What changed the decision?

On turn 56, return to the farm if the number of fresh contacts within six hexes of it has **fallen by at least 18 since turn 47**. Otherwise stay on the ridge. This was fit B's entire decision rule from the [previous study](reconsider.md). With pressure beginning on turn 41 and temporary attacks ending on 52, it produced 950 wins, nine draws and 65 losses. The mean margin was +2.66 and France lost organization 42 times.

**Illustrative example selected after scoring.** In 64 games on this schedule, France saw exactly seven fresh farm contacts on turn 56. In 11 of them it had seen at least 25 on turn 47. The rule returned to the farm and earned all 11 points. In the other 53 games it stayed on the ridge and earned 52. That made **63 points out of 64**. Always staying on the ridge earned 52, and always returning earned 11. A rule given only the current count of seven must make the same choice in every one of these games.

### What the drop measures

The trigger fired at similar rates whether the opponent kept pressing or switched back to the ridge. On the primary panel it fired in 158 of 256 full attacks and 171 of 256 temporary attacks. In the [later roster study](roster.md), those counts were 22 versus 21 for three corps and 35 versus 38 for four corps, each out of 128. A drop therefore gives little direct evidence of a withdrawal order.

During review we [replayed the roster games](roster-sight.cjs) to distinguish a loss of visibility from a change in the number of opposing units nearby. At both dates we checked the public report against the archive, then counted all active Coalition units within six hexes of the farm, including units outside French sight. Only this diagnostic reads the private counts. Neither training nor play uses them.

| Games | Turn 47 seen / present | Turn 56 seen / present | Turn 56 hidden | Wins returning / staying |
| --- | ---: | ---: | ---: | ---: |
| Three or four corps, drop ≥ 18 (116) | 24.46 / 25.28 | 2.28 / 2.88 | 0.59 | 116 / 0 |
| Ridge throughout (128) | 15.45 / 17.30 | 7.53 / 7.53 | 0.00 | 0 / 126 |

Counts are means rounded independently. In the 116 triggered games, the average number hidden actually fell from 0.83 to 0.59. There were far fewer units in the area by turn 56. The counts alone cannot distinguish units moving away from units lost in play. Without a trigger, staying on the ridge won 102 of 107 temporary three-corps games and 85 of 90 temporary four-corps games. These are descriptive subsets selected after scoring.

Run `node research/grand/roster-sight.cjs` to reproduce the check. The replay used 128 draws, each with 37 shared turns and five 18-turn paths, for 16,256 verification turns. It reused the archived terminal outcomes.

### Holding the current count fixed

Each row covers 1,024 games, using two draws and four opponents per opening. The dates give the start of pressure and the end of the temporary attack. The ceilings use the better action in hindsight for each distinct value or pair of values. Shuffling reassigns only the earlier reports within groups with identical current farm counts.

| Start → end | Frozen rule | Farm count ceiling | Gain in points [95% interval] | Shuffled | Farm and ridge ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| 41 → 52 (primary) | 93.21% | 85.45% | +7.76 [5.18, 10.06] | 79.13% | 91.89% |
| 41 → 48 | 93.60% | 90.87% | +2.73 [0.83, 4.25] | 85.53% | 93.85% |
| 43 → 52 | 91.50% | 82.67% | +8.84 [6.45, 11.08] | 77.28% | 89.40% |
| 43 → 48 (training timing) | 92.14% | 88.13% | +4.00 [1.95, 5.57] | 83.32% | 92.43% |

The frozen rule passed both the single-count ceiling and shuffle tests on every schedule. On the primary schedule, the gains over the ceiling were +6.74 and +8.40 points on the two draws. Shuffling cost 14.08 points [11.13, 16.19]. The two-count ceiling used 272 distinct combinations there, compared with 33 farm counts. All four intervals against the richer ceiling included zero. The sample cannot establish that an earlier report is necessary when the player sees more of the current situation.

### Replication and timing

Both independently trained trees gained from adding changes since turn 47 to current local counts on every schedule. This extends the earlier result, which passed on only one mixture. The two fits share evaluation games. Gains are computed before rounding.

| Start → end | A, current → memory | A gain in points [95% interval] | B, current → memory | B gain in points [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| 41 → 52 | 77.93% → 85.25% | +7.32 [5.27, 9.47] | 80.52% → 93.21% | +12.70 [10.21, 15.28] |
| 41 → 48 | 87.84% → 91.70% | +3.86 [2.73, 5.03] | 88.23% → 93.60% | +5.37 [3.32, 7.37] |
| 43 → 52 | 76.86% → 84.18% | +7.32 [5.18, 9.67] | 80.08% → 91.50% | +11.43 [8.89, 13.96] |
| 43 → 48 | 88.33% → 91.80% | +3.47 [2.20, 4.79] | 88.38% → 92.14% | +3.76 [1.95, 5.66] |

Moving the withdrawal from 48 to 52 increased the memory gain by 3.47 and 7.32 points for A and B at a turn-41 start, and by 3.86 and 7.67 points at a turn-43 start. All four matched intervals excluded zero. Moving the start alone had no reliable effect on the gain. Both approaches scored worse with later withdrawal. The current-only controls lost more ground. Moving the withdrawal changes the game as well as the information available.

The separate single-threshold fits selected drops of at least 21 and 18 contacts. Both beat their respective current-count fits on all four mixtures, by +10.60 [8.01, 13.13] and +9.91 [7.42, 12.40] points on the primary schedule. These rules share the same training panels and scripted Waterloo opening. The [roster follow-up](roster.md) tests a learner given all ten current fields and one earlier raw count against different groups of opposing corps.

## Protocol fixed before the new panel

The [reconsideration test](reconsider.md) found that remembering the turn-47 report helped both fits on one of four opponent mixtures. That mixture changed when pressure began and when the temporary attack ended. Retest on **128 unused Waterloo openings**, each with two continuation streams, matching the start and end dates independently. The earlier result selected this question. Use only the two original 48-opening training panels for fitting. No new training or model selection on either evaluation panel.

All four mixtures contain a stable ridge opponent, full pressure until the end, a temporary attack and a two-corps attack until the end. Pressure starts on turn 41 or 43. The temporary opponent reverts to the ridge on turn 48 or 52. The primary comparison repeats 41→52. The original training schedule is 43→48. Both crossed schedules are new. Reuse any physically identical game across panels. France follows the same split opening, starts for the ridge on turn 38 and chooses farm or ridge on turn 56 after waiting. No policy gets opponent identity, labels, sibling observations or a simulator call.

* **Replication.** Freeze both local and recent trees from the previous study. Compare their turn-56 match scores on each mixture. Also compare their gains on matched openings when changing only the release, and when changing only the start. These contrasts concern whole game policies. Changing the date also changes the outcome of either French move.
* **One counter, observed twice.** The second recent tree happened to ask just whether the number of fresh reports within six hexes of the farm fell by 18 or more between turns 47 and 56. Freeze this threshold as the primary one-counter candidate. Compare it against a strong current-only control. After seeing the scores, choose the better of the two actions separately for every distinct turn-56 farm count, taking the same action whenever that count repeats. This is a finite-panel ceiling for every function of the current farm count alone. It gives no bound on a policy that can see other current fields.
* **Conditional shuffle.** Randomly reassign the earlier count only among games with identical current farm count. Compute the exact expected score including self-matches, keeping the current observation and marginal action frequency within each count. Also report the analogous ceiling for two current counts (farm and ridge) to check whether memory is still needed with a richer current input.
* **Training robustness.** Fit a single threshold on the farm count change and a separate threshold on the current count alone on each previous training panel, using both directions and constants. Compare on the same new games. Keep these results separate from the frozen comparison.

Require positive differences on each draw and positive lower endpoints in 95% paired intervals for both previous recent trees against their local controls to replicate the memory advantage. For the one-counter candidate require both tests against the one-counter ceiling and the shuffle. Require both newly fitted changes to beat their own fitted current counts to call the training result robust. Use 5,000 whole-opening resamples. Recompute each count group, maximum and shuffle expectation inside each resample and separately within each draw for sign checks. Intervals for optimized ceilings are descriptive. No claim of population optimality follows from the finite-panel bound. Score wins as 1, draws as 0.5 and losses as 0. Keep 92001–92016 unused.

## Reproduction and cost

The [archive](recall-v1.json) contains 256 draws with nine distinct opponent schedules each. The four mixtures reuse identical games. Each draw shares 37 opening turns. Each opponent adds 18 turns on the ridge, one 62-turn ending from turn 47 and two 53-turn endings from turn 56. This costs 256 × (37 + 9 × 186) = **438,016 simulator turns** for **6,912 endings**. Only the two turn-56 endings enter these comparisons.

From the repository root, use Node 22 or later. The [reporter](recall-report.cjs) reconstructs the policies from the [earlier archive](reconsider-v1.json) and scores the saved games. The [runner](recall-run.cjs) regenerates the new panel.

```sh
node research/grand/recall-report.cjs
node --test research/grand/recall.test.cjs
out=$(mktemp -d)
node research/grand/recall-run.cjs --workers 6 --out "$out/recall.json"
cmp "$out/recall.json" research/grand/recall-v1.json
```
