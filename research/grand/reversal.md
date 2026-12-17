# Can a second review recover from a hidden reversal?

**The second review helped two previously trained rules when the reversal came four turns before review.** Both new fits on the later reports failed. The [follow-up](spatial.md) repeats the four-turn result on independent openings and adds the locations of reports.

## When did the player learn enough to change course?

The player always takes the same split start and sends both corps to the ridge on turn 38. It sees the fresh contact count on turn 47 and can turn both corps back to the farm. Each row below covers 128 paired situations and 256 games. Columns A and B are independent fits sharing the same evaluation games.

| Turns from reversal to review | Different counts | Common schedule ceiling | Turn-47 fits A / B | Original rules A / B | Best late choice with hindsight |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 120/128 | 65.63% | 63.67% / 63.67% | 71.29% / 71.29% | 96.68% |
| 4 | 99/128 | 58.20% | 56.25% / 55.86% | 71.48% / 70.31% | 95.70% |
| 0 | 0/128 | 68.75% | 66.41% / 66.41% | 58.40% / 58.79% | 96.88% |

The common schedule ceiling gives a player all six outcomes in each pair, then requires the same schedule in both games. It can select the farm throughout, the ridge throughout, or a preplanned move from ridge to farm. A policy that beats this ceiling must use information revealed after turn 38. Hindsight on the late choice can instead select a different ending for each opponent. Neither ceiling limits players with different openings, review dates or actions.

| Warning | Original rule | Gain over common schedule in points [95% interval] | Gain over shuffle in points [95% interval] |
| ---: | --- | ---: | ---: |
| 8 turns | A | +5.66 [−0.59, +12.11] | +18.75 [+14.75, +22.85] |
| 8 turns | B | +5.66 [−0.59, +12.11] | +18.75 [+14.75, +22.85] |
| 4 turns | A | +13.28 [+8.01, +18.75] | +21.39 [+17.29, +25.49] |
| 4 turns | B | +12.11 [+6.84, +17.38] | +19.82 [+15.92, +23.93] |

At four turns the original rules gained on both future draws. They scored 93.75% and 90.63% against the reversal, but only 49.22% and 50.00% when the Coalition stayed at the ridge. With no warning, all four rules saw identical reports against both opponents, always chose the same action within a pair and got exactly zero benefit over shuffling. The smaller gains at eight turns reflect a different game as well as a different information window.

### Why the new fits failed

The turn-47 fits learned to return to the farm at seven or fewer contacts for A and eight or fewer for B. Both scored 68.75% in training. The selected exceptions were rare. With eight turns of warning, A chose different actions in just one pair and B in three. Both scored 1.95 points below the common schedule ceiling. The earlier rules used the opposite direction, returning to the farm above 22 or 23 contacts. They distinguished 62 and 64 pairs on that date. This suggests testing features that distinguish *where* the reports came from. It also argues for checking the stability of a chosen threshold across more training openings.

## Protocol fixed before collection

The [position experiment](position.md) found frequent conflicts between the two best turn-38 choices on exactly identical French histories. Test a second decision on fresh seeds. Keep I Corps at the farm and Guard at the ridge on turn 29. At turn 38 send both to the ridge provisionally, then choose whether to return both to the farm on turn 47. Keep the order cycle, engine, four-order limit and terminal scoring unchanged.

* The two opponents act identically through turn 38. Both play staff until turn 33, then the familiar rear policy. One stays on that policy. The other switches to pressing the farm on turn 39, eight turns before review. Use an equal mixture. Repeat with the reversal on turn 43 and as a negative control on turn 47, after the last available observation. Share the same rear game and future across comparisons. Check the hashes of full French views before both decisions.
* With independent groups of 16 openings and one future each, fit a single threshold on the number of fresh contacts at turn 47, considering constants and both directions. Use only late choices against rear and the turn-39 reversal. Also test the two original split thresholds of 22 and 23 without refitting. No player sees the opponent, date of reversal, alternative trajectory or seed.
* Score on 64 new openings with two draws per opening. The primary comparator gets hindsight on each matched pair but must pick the same schedule on both sides. It can stay at the farm from turn 38, stay at the ridge from turn 38 or go to the ridge and return to the farm at turn 47. This is an upper bound for any choice among those three schedules using only the identical turn-38 histories. Also report the original two-schedule ceiling and the expected score when swapping the two late reports with probability one half.
* Require both turn-47 fits to beat the three-schedule bound and the shuffled control with positive lower endpoints on paired 95% intervals and positive effects on each draw. Test the turn-39 and turn-43 reversals separately. A reversal on turn 47 must leave identical reports and an exact zero shuffle effect. Use 5,000 whole-opening bootstrap samples. The score is 1 for a French win, 0.5 for a draw and 0 for a loss.

These are newly authored opponent timings on Waterloo. Reaching the later review is compulsory. This tests the value of information at that date without learning the review date or discovering a plan. Keep the locked panel unused.

## Reproduction

The [archive](reversal-v1.json) uses 32 training openings and 64 evaluation openings. Each draw shares 37 turns before the first choice. Each opponent costs another nine turns plus two 62-turn endings. Evaluation adds a 71-turn farm ending per opponent. The total is 118,880 simulator turns for 1,664 endings. The [analysis](reversal-report.cjs) includes scores, wins, draws, losses, organization losses, margins, per-opponent choices and contrasts by draw. The [runner](reversal-run.cjs) also generates the separate spatial panel.

Run from the repository root with Node 22 or later.

```sh
node research/grand/reversal-report.cjs
node --test research/grand/reversal.test.cjs
out=$(mktemp -d)
node research/grand/reversal-run.cjs --workers 4 --out "$out/reversal.json"
cmp "$out/reversal.json" research/grand/reversal-v1.json
```
