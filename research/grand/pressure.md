# Does the local rule survive a temporary attack?

**A turn-47 count of sightings near the farm worked on the original opponents and failed badly on temporary pressure.** On fresh openings it scored 92.84% against the original pair and 46.35% against the two new opponents. Of 190 decisions to return to the farm against the temporary attack, 173 earned less than keeping the ridge.

[Game records](pressure-v1.json) · [Analysis](pressure-report.cjs) · [Timing follow-up](reconsider.md)

## Which decisions cost games?

Each row covers the same 96 opening seeds with two draws per opening. France sends both corps to the ridge on turn 38. At turn 47 it returns to the farm on 24 or more fresh contacts within six hexes. For each decision the simulator also plays the other ending, with the same future randomness.

| Opponent | Returns to farm | Costly returns | Costly stays | Tied choices | W / D / L | Score | Always ridge | Always return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | 2 | 2 | 0 | 8 | 182 / 0 / 10 | 94.79% | 95.83% | 0.00% |
| Full | 190 | 1 | 2 | 60 | 171 / 7 / 14 | 90.89% | 25.52% | 91.93% |
| Temporary | 190 | 173 | 0 | 6 | 13 / 0 / 179 | 6.77% | 91.15% | 5.73% |
| Small | 18 | 15 | 4 | 34 | 165 / 0 / 27 | 85.94% | 93.75% | 15.63% |

The rule stayed on the ridge against 174 of 192 smaller attacks. Only four of those choices lost match points relative to returning. The two-corps attack was genuine, yet a French return to the farm seldom helped. Conversely the temporary attack drew France away from the ridge just before the Coalition resumed its ridge orders. The 173 costly returns count strict differences under the game scoring rule. Tied choices include games where either French move lost.

The original rule beat the upper bound for a common schedule by **30.86 points [26.82, 34.51]** on the original pair and fell **46.09 points [41.67, 50.26]** short on the new pair. The corresponding gains relative to shuffling the reports were +39.65 [37.37, 41.80] and −1.69 [−3.91, 0.52]. The new pair's common schedule ceiling was 92.45%, attainable by always staying on the ridge. The comparison is asymmetric in how valuable any new report could be on these two mixtures.

## When the opposing plans look identical

Until the review, Full and Temporary were the same opponent. All 192 paired public histories matched. The two turn-47 actions had opposite strict rankings in 118 pairs. Even choosing a common action for each pair with hindsight could score only 64.32%, against 94.53% for choosing separately. That gap was 30.21 points [26.43, 33.72]. Including the earlier turn-38 farm schedule raised the common ceiling to 65.49%. Perfect memory through turn 47 cannot identify the subsequent switch.

A second opportunity to observe the game changes the problem. The following diagnostic moves the **only** return decision to turn 56. The middle column executes exactly the old recommendation nine turns later. The last column uses the same trigger on a new report. Changes are in percentage points.

| Opponents | Original score | Delay only | Refresh after delay | Turn-56 score |
| --- | ---: | ---: | ---: | ---: |
| Ridge / Full | 92.84% | −0.39 | −30.47 | 61.98% |
| Temporary / Small | 46.35% | +2.08 | +44.01 | 92.45% |
| Full / Temporary | 48.83% | +0.65 | +10.16 | 59.64% |

The rule returned in just 42 of 192 sustained attacks at turn 56 and missed 122 chances to improve its score. Against temporary pressure it never returned. One more report helped differentiate the cases, but reusing the old threshold was unreliable. The [follow-up](reconsider.md) trains the turn-56 decision directly on a separate panel and tests whether it helps to choose when to act.

## Protocol fixed before collection

Freeze the [spatial rule](spatial.md). France uses the same scripted split on turn 29 and chooses the ridge on turn 38. At the start of turn 47, return to the farm if at least 24 fresh contacts are within six hexes of it. Otherwise keep the ridge. Do not refit.

Use 96 unused Waterloo opening seeds, each with two continuation draws shared across four opponents. All use staff through turn 32 and the original ridge policy from turn 33 until they change. The first two replicate the turn-43 comparison. The second two test transfer.

* **Ridge** keeps the original ridge priority throughout.
* **Full** sends all five mobile corps to press the farm from turn 43 onward.
* **Temporary** plays exactly like Full until turn 48, then reinstates the ridge priority. The full French histories must match at the turn-47 review.
* **Small** sends only corps numbers 3 and 4 to press the farm from turn 43 onward. The other mobile corps follow the ridge policy. Use the original staff interface and order limits throughout.

Compare the two matched pairs separately. To pass, the frozen rule must beat both the best common schedule chosen with hindsight for each pair and the expected score after randomly reassigning reports within the pair. Require a strictly positive lower endpoint in a 95% paired interval and positive effects on each draw. Use 5,000 whole-opening bootstrap samples. Score France 1 for a win, 0.5 for a draw, 0 for a loss. Keep 92001–92016 sealed.

For the original three schedules, France can take the farm from turn 38, keep the ridge from turn 38, or move to the farm on turn 47. The comparator chooses the same schedule against both opponents in a pair. For each opponent report switches, false returns and misses by **terminal payoff**. A false return means the farm scored strictly less than keeping the ridge. A miss means keeping the ridge scored strictly less than returning. Count ties separately. Also compare the choices with the opponents' scripted destinations, which may differ from the best French responses.

On the Full/Temporary pair, estimate the highest combined score possible for a turn-47 player forced to use the same action on identical histories, compared with hindsight choosing separately. As a diagnostic, allow a single later decision on turn 56 after staying on the ridge. Evaluate the same frozen rule then and decompose the score change into the effect of delaying the turn-47 choice and the effect of refreshing its input. Include a new common schedule that returns to the farm at turn 56 in the bound for this comparison. A player gets at most one return to the farm. No later view is available to a player who has already returned.

## Reproduction and checks

The [simulator](pressure-game.cjs) stores the SHA-256 digest of the sequence of French views from turn 38 through each review on the waiting path. All earlier turns are shared by construction. The observer sees reports before the current turn's orders. A separate audit counts corps whose standing order was observed pressing the farm and later pointing to the ridge, through turn 55 on the waiting path. The audit includes an attack order that first takes effect on the release turn after a one-turn courier delay. New attack orders stop before that turn. Standing orders do not establish physical arrival. The mean counts of pressing corps were five for Full and Temporary and two for Small. An average of 4.95 of the five temporary attackers subsequently had ridge orders. French policies receive none of those audit fields.

Each of the 192 draws used 37 common turns plus four opponents × (71 turns on the early farm branch + 18 turns on the waiting path + 62 turns for a turn-47 return + two 53-turn endings). That is **204,480 simulator turns and 3,072 endings**. The [runner](pressure-run.cjs) preserves row order across worker counts. The [report](pressure-report.cjs) includes score margins, organization losses, orders, empty turns and separate paired effects for the two draws.

Run from the repository root with Node 22 or later.

```sh
node research/grand/pressure-report.cjs
node --test research/grand/pressure.test.cjs
out=$(mktemp -d)
node research/grand/pressure-run.cjs --workers 7 --out "$out/pressure.json"
cmp research/grand/pressure-v1.json "$out/pressure.json"
```
