# Can the locations of reports reveal the reversal?

**With four turns of warning, France scored 94.40% against a 60.68% ceiling for choosing a schedule before the reversal.** The gain was **33.72 percentage points** with a 95% paired interval of **30.21 to 37.24**. Both training panels selected the same rule. It also worked with six and eight turns of warning and had no advantage when the reversal was still hidden.

[Game records](spatial-v1.json) · [Analysis](reversal-report.cjs) · [First reversal study](reversal.md) · [Protocol](#protocol-fixed-before-viewing-spatial-features-or-new-results)

## What the player learned

The scripted opening sends I Corps toward La Haye Sainte (the farm) and Guard toward Mont-Saint-Jean (the ridge) on turn 29. Both head to the ridge on turn 38. The Coalition either continues its ridge orders or switches to pressing the farm. These opponents play identically through the first choice.

On turn 47, the player counts enemy contacts reported **this turn within six hexes of the farm**. With **24 or more**, send both corps back to the farm. Otherwise keep them on the ridge. Two disjoint sets of 16 training openings selected that same question from five candidate features, with training scores of 87.50% and 90.63%. They produced one policy on a shared evaluation panel. It has no opponent label, hidden state or access to simulations during play.

On the primary turn-43 reversal, the rule kept the ridge on all 192 games against an opponent that stayed there. It returned to the farm in 180 of 192 games against the reversal. France finished with **361 wins, three draws and 20 losses**, a mean margin of +2.56 and nine losses of organization. Scores were 99.48% against the stable policy and 89.32% against the reversal. Each pair shared the same opening and future draw.

## A test that a fixed schedule cannot pass

For each matched pair, let a comparator see every final score. It may choose any of three schedules, but it must use the same schedule in both games. It can keep both corps at the farm from turn 38, send both to the ridge, or preplan a ridge move followed by a return to the farm. The best of these three **for each pair** is an upper bound for any choice among them made with the identical turn-38 history. The bound gives credit even for choosing the best schedule using future outcomes. It does not cover other actions, openings or later revisions.

| Reversal turn | Warning at review | Local count | Common schedule ceiling | Gain in points [95% interval] | Shuffled reports | Hindsight at review |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 (primary) | 4 turns | 94.40% | 60.68% | +33.72 [30.21, 37.24] | 54.23% | 97.01% |
| 41 (new timing) | 6 turns | 97.14% | 63.80% | +33.33 [29.69, 36.85] | 55.99% | 98.31% |
| 39 (training timing) | 8 turns | 95.31% | 67.58% | +27.73 [23.96, 31.25] | 57.42% | 97.66% |
| 47 (negative control) | 0 turns | 71.09% | 71.09% | 0.00 [0.00, 0.00] | 71.09% | 97.27% |

The four-turn gain was +33.59 points on the first draw and +33.85 on the second. Reassigning reports within each pair with a fair coin cost 40.17 points [37.76, 42.51]. Hindsight at review lets each opponent receive its better turn-47 action after seeing both outcomes. That final column measures remaining headroom in the late menu. All dates share the same 96 evaluation openings, two draws per opening and the same stable opponent. They are matched timing comparisons. Changing the reversal date also changes which orders are executed.

## Why location mattered

The two original rules used the total number of fresh contacts and were trained for turn 38. Reusing them on turn 47 replicated the four-turn result from the first reversal study. Their gains over the common schedule bound were +9.51 [4.95, 14.06] and +9.77 [5.21, 14.32] points. The count-only rules trained directly on turn 47 did poorly again.

| Warning | Original total A / B | Refitted total A / B | Local gain over refitted total A / B in points |
| ---: | ---: | ---: | ---: |
| 4 turns | 70.18% / 70.44% | 60.16% / 59.64% | +34.24 / +34.77 |
| 6 turns | 73.18% / 73.96% | 63.02% / 62.24% | +34.11 / +34.90 |
| 8 turns | 70.31% / 71.35% | 68.23% / 67.45% | +27.08 / +27.86 |
| 0 turns | 61.72% / 62.24% | 70.83% / 70.31% | +0.26 / +0.78 |

Both local fits passed all three comparisons at every positive warning time. The primary gains over the refitted counts had intervals [30.73, 37.76] and [31.25, 38.41]. At zero warning, full French views matched in all 192 pairs. Shuffling changed nothing for any rule.

**A diagnostic holding the cutoff fixed.** Original rule B happens to use the same cutoff and direction as the local rule. Counting only sightings near the farm instead of all sightings changed 93 of 192 decisions against the stable ridge opponent and none against the turn-43 reversal. All 93 changes kept France on the ridge. That single change in the input was worth +23.96 points [20.05, 27.86] across the balanced mixture. This comparison was added after scoring.

The result is specific to a scripted Waterloo opening, two late actions and a particular opponent family. The threshold is an absolute count that could depend on the roster. The next test should freeze it against opponents that draw sightings to the farm without committing there, then test whether a second objective or a change in contact density can distinguish those cases.

## Protocol fixed before viewing spatial features or new results

The [first reversal experiment](reversal.md) found an unexpected benefit from the two original turn-38 rules when used on turn 47 against a reversal on turn 43. On that timing both rules beat the upper bound for a common schedule. The newly fitted turn-47 rules failed. Make the turn-43 comparison primary on **96 fresh openings**, two shared futures per opening. Retain turn 39 and the simultaneous turn 47 as controls. Add a previously untested reversal on turn 41. Reuse the rear game across all dates. Do not inspect the locked panel.

1. Replicate the result for the original cutoffs of 22 and 23 with no changes. Also score the failed count-only turn-47 fits.
2. Replay the first study with the same simulator to recover public report locations. Verify all existing outcomes, counts and hashes. Use just the two original groups of 16 training openings, with the stable rear opponent and the turn-39 reversal. The two location rules each get the same 32 positions and two late actions as their count-only counterpart. Keep all earlier check games out of training.
3. Allow one threshold or a constant. In addition to the current number of fresh contacts, consider counts of fresh contacts within six hexes of the farm, ridge and east objective, then farm count minus ridge count. Use the same return-maximizing fit and tie rules, preferring earlier fields in that order. No rule sees the opponent, future, timing, labels or sibling trajectory at inference.
4. Compare with the three-schedule bound from the earlier study, with the exact expected score on shuffled reports, and with each corresponding count-only fit. Require a positive lower endpoint of the paired 95% interval and positive gains on each future for both fits on all three comparisons to claim a benefit from including location. Require the first two comparisons for the original cutoff replication. Report each date separately. Apply the same scoring and 5,000 whole-opening bootstrap resamples as before. At zero warning the two views must be identical and shuffling must have no effect.

Location is motivated by the earlier failure. The new evaluation repeats the same scripted opening and one family of reversals. A result here can establish a within-game effect of the additional information, with generalization to other opponent families, maps and independent planning still open.

## Reproduction and simulator cost

The [runner](reversal-run.cjs) first replayed every earlier reversal game to save the ten public fields and their full-view digest at each review. The replay matched every original digest, count, action outcome and score. It added 118,880 verification turns and no new training examples. The fresh [spatial archive](spatial-v1.json) uses 192 draws × (37 shared turns + 5 opponents × (9 provisional turns + 2 × 62 late turns + 71 early farm turns)) = **202,944 simulator turns** and 2,880 endings. The five opponent cases are one stable policy and four reversal dates.

The [reporter](reversal-report.cjs) fits on the first archive and evaluates on the second. It records the training rules, per-date score, win/draw/loss, margin, organization losses, contrasts and the number of changed decisions. Run from the repository root on Node 22 or later.

```sh
node research/grand/reversal-report.cjs research/grand/reversal-v1.json research/grand/spatial-v1.json
node --test research/grand/reversal.test.cjs
out=$(mktemp -d)
node research/grand/reversal-run.cjs --spatial --workers 5 --out "$out/spatial.json"
cmp "$out/spatial.json" research/grand/spatial-v1.json
```
