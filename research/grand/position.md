# Does splitting the corps help with five turns of warning?

**The five-turn advantage did not replicate.** On 96 fresh Waterloo openings, I Corps always started toward the farm. Sending Guard to the ridge (split) instead of the farm (joint) changed France's score against familiar opponents by −1.65 percentage points for fit A and +0.87 for B. Both intervals include zero. Both fits lost ground on average across the three new opponents.

The clearest limit came from the timing of the decision. **The French player could see exactly the same history and need opposite orders.** A later review could let France respond after the Coalition reveals its choice. The [second-review experiment](reversal.md) tests how much of that opportunity survives the cost of moving again. The [history study](history.md) examines what France could learn before the first decision.

## How much can a turn-38 decision achieve?

Consider just two equally likely opponents. Both move toward the ridge on turn 33. Rear continues there. Feint turns toward the farm on turn 39. For each start, all 192 matched pairs had identical French views through the turn-38 decision. Even perfect memory cannot distinguish the two games in a pair.

Give a player hindsight over the two endings in both games, but require one common destination per pair. This gives an upper bound for any turn-38 rule with that start and those two choices. Letting the player choose separately reveals the cost of the hidden reversal.

| Start | Pairs needing opposite choices | Always ridge | Common choice ceiling | Separate choices | Gap in points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint | 107/192 | 69.01% | 69.01% | 96.61% | 27.60 [23.83, 31.38] |
| Split | 112/192 | 66.41% | 66.93% | 95.96% | 29.04 [25.00, 32.94] |

The bound is tight on these games. Always choosing the ridge reaches the joint ceiling and comes within 0.52 points of the split ceiling. After a split start, choosing the farm scores 0% against rear and 93.75% against feint. The ridge scores 96.88% and 35.94% respectively. The gap measures the minimum loss against separate hindsight choices. A later decision would still need time to take effect.

## Replication and transfer

Entries are split minus joint in percentage points with pointwise 95% intervals from resampling whole openings. The last column compares those differences on matched games. Neither mixture passed the timing test.

| Opponents | Fit | Five turns | Nine turns | Five minus nine |
| --- | --- | ---: | ---: | ---: |
| Staff, rear, east | A | −1.65 [−4.69, 1.30] | −0.43 [−3.47, 2.52] | −1.22 [−3.13, 0.69] |
| Staff, rear, east | B | +0.87 [−2.26, 3.99] | −1.13 [−4.08, 1.74] | +2.00 [0.00, 3.99] |
| Press, reserve, feint | A | −2.08 [−5.73, 1.56] | −0.09 [−2.26, 2.08] | −2.00 [−6.16, 2.17] |
| Press, reserve, feint | B | −4.25 [−7.81, −0.69] | −0.26 [−2.43, 2.00] | −3.99 [−8.07, 0.17] |

At five turns, the two future draws gave −1.39 and −1.91 points for A on familiar opponents, +0.69 and +1.04 for B. Excluding staff gave −1.82 [−3.91, 0.13] and +1.95 [−0.52, 4.43]. Using a common cutoff of 22 gave −1.30 [−4.25, 1.65] on familiar opponents and −2.43 [−5.99, 1.22] on new ones. At least one Coalition priority order took effect before review on all 384 paths per changing opponent at each date.

### What did the observation contribute?

At five turns, matching each rule to its own report beat shuffled reports by **28.70 to 30.93 points** on familiar opponents. On new opponents all four gains were negative, from −2.23 to −0.78 points. Split A scored 72.14% there, compared with 90.89% for its fixed farm choice. At nine turns the feint had already reversed by review. The four rules then chose the farm in all but one of their 2,304 decisions against new opponents.

With five turns of warning against familiar opponents, the two starts produced different contact counts in 289 of 576 games. Holding the joint player's destination fixed, the split start cost 1.48 points for A and 1.30 for B. Holding the split player's destination fixed, it cost 1.13 points for each. All four intervals include zero.

Substituting the split count at the joint cutoff changed only 12 and 15 decisions, worth +0.09 and +0.17 points. Changing the cutoff then contributed −0.26 and +2.00 points. Most of B's improvement in the correction came from the cutoff.

## Protocol fixed before collection

The [two-choice study](pair.md) suggested an advantage for splitting I Corps and Guard at turn 29 when the Coalition changes course on turn 33. Repeat on 96 unused Waterloo openings, each with two future draws shared across all policies, opponents and dates. Keep 92001–92016 sealed. Use the existing scripted opening, two starts and two possible corrections on turn 38. No refitting. For joint and split respectively, fit A uses cutoffs 23 and 22, fit B uses 21 and 23. Send both corps to the ridge at or below the cutoff, otherwise to the farm.

* **Replication.** Compare split minus joint on the equally weighted mixture of ordinary staff, rear and east at turn 33. Reuse one staff game per draw across dates. For each fit require a positive lower endpoint of the 95% paired interval and positive differences on both draws. Both fits must pass. They share evaluation games.
* **Transfer.** Apply the same test independently to a mixture of three opponents absent from training. Press sends mobile corps 3–7 to the farm in press mode. Reserve holds them in reserve while the Coalition controls the farm and presses the farm otherwise. Feint mimics the rear opponent exactly for six turns and then switches to pressing the farm. Use only the Coalition's view and an elapsed turn counter. Log priority orders and whether any have taken effect before review.
* **Timing.** Repeat with changes on turn 29. Test the paired five-turn advantage minus the nine-turn advantage on the same games with the same sign and interval requirements. Also report the familiar redirects without staff. Changing the date changes play as well as information.
* **Mechanism.** On saved results, hold the joint player's correction fixed while changing starts, then change the contact count at the joint cutoff, then change the cutoff. Also hold the split player's correction fixed while changing starts. Evaluate a common cutoff of 22 for both starts and compare each policy with its fixed training control and the exact expected score under a within-draw shuffle of the three opponents' reports. These are diagnostics. A deployed rule sees only its own count.
* **Hidden reversal.** At five turns, verify the entire pre-decision trace matches between rear and feint. On this balanced pair, compare a hindsight choice of one destination for both games with a hindsight choice made separately. The gap is a lower bound on unavoidable regret against a player who knows both outcomes, even with perfect recall. These are ceilings for the specified menu, not attainable policy scores.

Score France 1 for a win, 0.5 for a draw and 0 for a loss. Keep all opponents, dates, fits and draws for an opening together in 5,000 bootstrap resamples. Report each contrast separately with pointwise intervals. Do not count the two fits or two draws as independent experiments.

## What was simulated

Each [position](position-v1.json) starts with 28 turns shared by two French assignments. Each assignment runs nine turns before branching into two 71-turn endings. That costs 330 actual simulator turns per position, or 696,960 turns for 2,112 positions and 8,448 endings. The ordinary staff position appears once per future. The score for each date and mixture uses 576 games per player, clustered into 96 openings. Each draw contributes 288 games. All panels are now development data.

The [simulator](position-game.cjs) retains the original Coalition staff behavior on familiar games. For the three new policies it uses the same staff until the switch. During a feint it follows the rear policy exactly through turn 38 for a turn-33 switch, or through turn 34 for a turn-29 switch. It then presses the farm. On press and reserve turns, staff advice for manually assigned corps is discarded after the engine caps the advice list. Some slots can go unused. These are comparisons of whole opponent policies. Changes cannot be attributed to a single order mode.

The archive stores a SHA-256 digest of every full French view from turns 29 through 38 in order, plus public counters at each turn. Turns 1–28 are identical by construction. The scorer checks the digests and counters for the matched rear and feint games. The number of priority orders issued and the number observed in effect by the review are audit fields. French policies never see these fields, hashes, sibling paths or the opponent's identity.

## Reproduction

Run from the repository root with Node 22 or later. The [analysis](position-report.cjs) reads saved games. It reports the four rules, outcomes, per-opponent contrasts, draws, intervention counts, both directions of the action transplant, timing differences, hidden reversal bounds and decision criteria. The [runner](position-run.cjs) can regenerate the entire archive. Worker count does not affect row order.

```sh
node research/grand/position-report.cjs
node --test research/grand/position.test.cjs
out=$(mktemp -d)
node research/grand/position-run.cjs --workers 8 --out "$out/position.json"
cmp "$out/position.json" research/grand/position-v1.json
```
