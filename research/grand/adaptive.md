# When can a player tell that the opponent has changed?

**Waterloo, 17 December 2026.** A two-question decision tree chose among three French plans using only the player's turn-29 observation. Against three screened opponents it scored **80.2%** on fresh seeds. The best fixed plan selected during fitting scored **36.1%**. Against three previously unused variations of those opponents it scored **84.9%**, compared with **41.7%** for that same fixed plan.

A follow-up moved the opponent's change closer to the decision. The advantage over the fixed plan disappeared by a turn-25 change. This is evidence for conditional selection among scripts. The decision tree gets a fixed opportunity to revise one assignment. It has yet to learn when to reconsider, to generate plans or to play another map.

[Roadmap](../../ROADMAP.md) · [Campaign policies](adaptive.cjs) · [Full records](adaptive-v1.json) · [Analysis](adaptive-report.cjs) · [Separate from-scratch PPO pilot](../grand_ppo/V3.md)

## A reproducible choice between plans

France uses the [Phase 5 challenger](phase5.md) with a four-order cap. At turn 29, I Corps and Guard resume their Press/Hold cycle. They can target La Haye Sainte (farm), Mont-Saint-Jean (ridge) or Papelotte (east). All three candidates share the complete opening, corps assignments, rest schedule and rules. The changed destination can lead to different orders and events later. Coalition staff retains its usual five orders.

The first screen explored 240 continuations on seeds 130001–130003 and 270 on 130004–130006. The three opponent policies and French options were handpicked after this search. The rear variant directs five mobile Anglo-Allied corps toward the ridge. The eastern variant sends three toward Papelotte and two toward the farm. A directive is issued when the standing destination differs. Ordinary staff can use free order slots and redirect corps already at their assigned target. Consequently these opponents can oscillate. They deliberately create strategic diversity and do not establish human-like play or an unbiased estimate of strength against all opponents.

The table reports terminal match scores on the **check** panel. Win = 1, draw = 0.5, loss = 0. Each entry uses 48 opening seeds with two future draws each.

| Coalition policy | Farm | Ridge | East |
| --- | ---: | ---: | ---: |
| Ordinary staff | **67.7%** | 14.6% | 3.1% |
| Rear priority | 0.0% | **83.3%** | 0.5% |
| Eastern priority | 20.8% | 10.4% | **91.7%** |

All three pairwise reversals from the fit split recurred. For example, farm beat ridge by 53.1 percentage points against ordinary staff, while ridge beat farm by 83.3 points against rear priority. Both paired intervals excluded zero. This meets the first benchmark milestone on the screened opponent set.

## What the player learned

The learner sees the scores of all three continuations during fitting. A greedy decision tree of depth two maximizes mean final score directly. It can ask about reported contacts, ownership and own cohesion. It never sees the seed, hidden units, opponent ID, staff goals, later observations or future draws. A constant choice covers the clock-only baseline because the decision turn is fixed.

* The **history** tree had observations from turns 5, 13 and 29. It chose east when at least ten fresh reports lay within six hexes of the farm on turn 5. Otherwise it chose ridge with at most five fresh horse reports on turn 13 and farm with more. Its two splits ignored turn 29.
* The **current** tree had turn 29 alone. It chose ridge with at most five fresh horse reports. Otherwise it chose farm when French cohesion was at most 93 and east when cohesion was higher.
* The **fixed** plan was ridge, selected on the fit split. An informed diagnostic used a separate fit winner per opponent. It can read the opponent identity. Only the original opponents have such a mapping.

| Evaluation | Fixed | History | History shuffled | Current | Current shuffled | Informed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh seeds, original opponents | 36.1% | 74.7% | 32.3% | **80.2%** | 32.5% | 80.9% |
| Unseen variants | 41.7% | 49.7% | 36.4% | **84.9%** | 36.5% | — |

The new variants were staff reviewing every third turn and two opponents that quietly switched from staff to rear or eastern priority on turn 9. These are timing variations of familiar policies. On the original opponents the current tree went 230W / 2D / 56L. On the new variants it went 161W / 4D / 27L. Its paired gains over the frozen fixed plan were +44.1 points [38.9, 49.1] and +43.2 [36.7, 49.7]. History gained +38.5 [33.2, 43.9] and +8.1 [−1.0, 16.9]. The latter misses the roadmap's ten-point criterion. The current-only control was the stronger finding after inspecting the results. This comparison concerns two fitted trees. It does not show that memory generally hurts.

Each shuffled baseline averages all permutations of **that tree's** public views within the same seed across the three opponents. It preserves how often that tree chooses each plan. Within a history, all observations travel together. Compare history and current directly to measure the effect of allowing earlier inputs.

## How late can the change happen?

This follow-up used 32 fresh seeds with their natural random streams. We froze both fitted trees, kept ordinary staff as the unchanged third opponent and delayed the two priority changes. The same 32 seeds recur in all four rows. The control against unchanged staff is identical throughout. France chooses before the Coalition issues its orders for turn 29.

| Switch turn | Turns to observe | Fixed | History | Current | Current minus fixed, pp [95% interval] | Current minus own shuffle, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 20 | 45.3% | 44.3% | 83.3% | +38.0 [30.7, 45.3] | +47.0 |
| 17 | 12 | 50.5% | 42.2% | 73.4% | +22.9 [15.1, 30.7] | +26.2 |
| 25 | 4 | 58.3% | 45.8% | 57.3% | −1.0 [−9.4, 6.3] | +3.5 |
| 29 | 0 | 59.9% | 47.9% | 55.2% | −4.7 [−11.5, 2.1] | 0.0 |

At turn 29 all three opponent variants yield identical input features within each seed. The analysis checks this directly. As expected, the current tree has no advantage over its own shuffle. The history tree loses its shuffle advantage as soon as the switch occurs after its last used observation on turn 13. Changing the switch time changes both information and the value of the plans themselves. This experiment cannot isolate a universal response delay.

## Accounting and reproduction

| Split | Opening seeds | Opponents | Future draws | Candidate continuations |
| --- | --- | ---: | ---: | ---: |
| Fit | 132001–132024 | 3 | 2 | 432 |
| Check | 134001–134048 | 3 | 2 | 864 |
| New variants | 136001–136032 | 3 | 2 | 576 |
| Timing follow-up | 138001–138032 | 3 per switch time | 1 | 1,152 |

The archive contains 3,024 scored continuations on 136 distinct opening seeds. Counts include shared prefixes, paired future streams and 288 repeated unchanged-staff controls in the timing follow-up. The 1,872 outcomes from the first three splits reproduced exactly when the timing study was added. The 510 exploratory scout continuations are outside the archive. All openings use the training pool. The locked panel remains sealed.

[Paired replay](continuations.cjs) restores the saved map and hidden state for the simulation only. In the first three splits it derives a new future seed for each opening seed and draw, shared across plans and opponents. The engine can consume random draws differently after a divergence. Hindsight and selection on one draw scored on the other are full-simulator diagnostics. The deployed decision rules need neither. Scoring each rule by indexing its chosen plan in the complete matrix is possible because it acts only once. A live-play test also verifies that choosing directly from public observations reproduces a recorded outcome.

Reported intervals use 5,000 paired bootstrap resamples of whole opening seeds, preserving all associated opponents and futures. They condition on the fitted tree and fixed menu. They do not cover opponent selection, other training runs, other games or multiple comparisons.

Replay the analysis from the repository root with Node 22 or later.

```sh
node research/grand/adaptive-report.cjs
node --test tests/grand.test.cjs research/grand/*.test.cjs
```

To rebuild the full archive, use a fresh output path and allow the CPU workers to finish. Worker order does not determine selection order.

```sh
out=$(mktemp -d)
node research/grand/adaptive-run.cjs --fit 24 --check 48 --transfer 32 --timing 32 --draws 2 --workers 5 --out "$out/run.json"
node research/grand/adaptive-report.cjs "$out/run.json"
cmp research/grand/adaptive-v1.json "$out/run.json"
```

**Next test.** Give the player the option to wait for one additional observation, keep the existing plan or revise it. Charge the actual turns of delay. Compare to the best fixed decision time, the frozen current tree and a matched random revision policy. Use opponents with different behavior beyond the current timing variants. Keep the existing archive as development data.
