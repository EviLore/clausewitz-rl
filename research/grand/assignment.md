# Can a planned split substitute for a fresh decision?

**Waterloo, 17 December 2026.** Two separately trained rules used new observations to beat the strongest schedule selected from 81 fixed plans by **14.8 and 16.8 percentage points** on fresh games. That cleared the ten-point target on the original opponent mixture. Both rules struggled to improve on simpler players that could also see the new reports. The benefit of assigning independent destinations remains unproven.

[Research roadmap](../../ROADMAP.md) · [Game records](assignment-test.json) · [Analysis](assignment-report.cjs) · [Low-cost replication](pair.md)

## Results on fresh games

Both fits chose the same fixed plan. Send both corps to the ridge, then return I Corps to the farm on turn 38. Both learned players initially split their forces, sending I to the farm and Guard to the ridge. Their second assignments depended on the new observation. All comparisons in this section use the same 48 new opening seeds, two independent continuation draws and three opponents per seed, for 288 games per policy. Scores count a draw as half a win.

| What the player can do | Fit A | Fit B |
| --- | ---: | ---: |
| Keep one assignment for the whole campaign after turn 29 | 69.1% | 69.1% |
| Preselect both assignments from all 81 schedules | 71.7% | 71.7% |
| Choose the correction from turn 29 with an independently selected start | 71.7% | 70.8% |
| Choose from turn 29 with the learned player's own split start | 69.6% | 68.6% |
| Reassign the learned corrections among opponents | 60.1% | 63.2% |
| **Use the turn-38 observation for the correction** | **86.5%** | **88.5%** |
| Learn with joint destinations throughout | 85.8% | 92.5% |
| Apply the frozen joint rule from the earlier study | 89.6% | 89.6% |

The paired intervals below resample 48 openings, each including both future draws and all three opponents. Differences are in percentage points. Each entry subtracts the comparison policy from the independent player using the new observation.

| Comparison | Fit A [95% interval] | Fit B [95% interval] |
| --- | ---: | ---: |
| Preselected fixed schedule | +14.8 [9.9, 19.6] | +16.8 [10.8, 22.2] |
| Same opening with an early-view correction | +16.8 [12.5, 21.5] | +20.0 [14.6, 25.2] |
| Permuted corrections | +26.4 [23.6, 29.1] | +25.3 [22.5, 28.1] |
| Learned joint rule | +0.7 [−4.0, 5.2] | −4.0 [−8.7, 0.9] |
| Frozen joint rule | −3.1 [−7.3, 1.0] | −1.0 [−5.7, 3.8] |

Against the preselected fixed schedule the gains were +16.3 and +13.2 points on the two draws for A, and +16.7 and +17.0 for B. The ten-point criterion concerns the point estimates with positive lower limits. It does not require the lower limits themselves to exceed ten. The test uses the fixed winner chosen on training games. The evaluation did not replay all 81 schedules to select a new winner.

### Where the improvement came from

| Policy | Wins | Draws | Losses | Mean margin | French organization lost | Mean orders |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed schedule | 203 | 7 | 78 | +1.70 | 67 | 51.53 |
| Learned A | 248 | 2 | 38 | +1.68 | 31 | 51.71 |
| Learned B | 253 | 4 | 31 | +1.59 | 19 | 51.91 |
| Frozen joint | 254 | 8 | 26 | +2.11 | 9 | 51.96 |

Ordinary staff was the biggest weakness of the preselected plan. Its score there was 32.3%, rising to 63.5% for A and 75.0% for B. Both fits scored 96.9% against rear priority, versus 90.6% for the schedule. Against the eastern change, the corresponding scores were 99.0%, 93.8% and 92.2%. The learned players lost organization less often even as their mean margins on objectives fell. Loss of organization takes precedence over points in the campaign verdict.

The initial four-seed screen winner scored 72.6% on the main panel. Starting both at the farm and then sending Guard to the ridge beat sending I instead by 21.2 points [16.1, 26.4]. Against rear priority, sending I alone to the ridge scored zero. The role preference reversed against the two reactive opponents. There, sending Guard scored 60.4% against 93.8% for sending I. This is one reason to test any proposed assignment against additional behaviors.

### Transfer remained uneven

| Evaluation | Fixed | Learned A | Learned B | Joint A | Joint B | Frozen joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Change on 29, 288 games | 71.7% | 86.5% | 88.5% | 85.8% | 92.5% | 89.6% |
| Change on 33, 72 games | 76.4% | 77.1% | 86.1% | 79.9% | 91.0% | 81.3% |
| Reactive opponents, 48 games | 70.8% | 72.9% | 89.6% | 87.5% | 91.7% | 91.7% |

Neither transfer panel cleared the ten-point target on both fits. On the reactive panel B scored exactly as well with its corrections shuffled. A high absolute score there gives little evidence of identifying a changed opponent. Retain the prior joint rule as a benchmark.

### What if the split only lasts nine turns?

This secondary analysis was motivated by the two fits choosing the same opening. Give both players the same final options. They can concentrate both corps at the farm or both on the ridge. Starting split and making that two-way choice scored **89.9% and 90.1%**. Against the stronger joint opening selected by grouped validation, the differences were +4.2 [−0.2, 8.7] and −2.4 [−6.6, 1.7] points. When only Guard could change its assignment the scores were 84.9% and 84.7%. Letting only I change scored 73.3% and 68.2%.

The two-way correction trees each used one count of fresh contacts. This motivated a [separate replication using new games and just two endings per starting assignment](pair.md).

## Development protocol

The [Papelotte experiment](window.md) showed why the time of the decision matters, and how a good early order can leave little room to improve. Here France can assign I Corps and Guard different objectives. Both start a new Press cycle on turn 29 and can change destination once on turn 38. The opening before 29, other corps, four-order cap, rest schedule, campaign engine and verdict are unchanged.

The destination choices are La Haye Sainte (farm), Mont-Saint-Jean (ridge) and Papelotte (east), in that order. The first digit of each assignment in base three selects I Corps, the second selects Guard. For example, decimal 0 sends both to the farm, 1 sends I to the farm and Guard to the ridge, and 3 swaps those roles. The nine assignments at each date yield 81 schedules. Restricting both corps to the same destination leaves nine schedules.

The three equally weighted opponents use ordinary staff until the start of turn 29. One continues using staff, one redirects toward the rear and one toward the east, with the same rules as the [first study](adaptive.md). All variants share the same opening view and continuation randomness. No French decision can read the opponent name or seed. The outcome is 1 for a win, 0.5 for a draw and 0 for a loss.

### First screen and the decision to check it

The [initial screen](assignment-screen.json) used four openings with a paired continuation draw per opening. It tested all 81 schedules. Before scoring, we required at least ten percentage points of room between the best rigid schedule and the best hindsight correction using the turn-38 view, plus a positive gain from knowing the opponent identity. Both bounds use one common first assignment. The observation bound allows the best destination pair per distinct ten-field view, and the identity diagnostic allows the best pair per opponent. Both use terminal results.

The screen **missed that threshold**. Schedules 0 → 1 and 3 → 1 each won 11 of 12 games. Taking the first in numerical order gave 0 → 1. The strongest joint schedule scored 8 of 12. Both observation and identity diagnostics scored 12 of 12, leaving 8.3 percentage points. Selecting the maximum of 81 options on so few games makes an overestimate plausible. We therefore froze 0 → 1 and the tied alternative for a larger check before any fitting. The confirmation decision was added after the small screen.

### Larger check before training

Collect the full matrix for two disjoint groups of 16 new opening seeds. First report the frozen schedule and its competitors, including reversing the corps, splitting immediately and maintaining the split, keeping both on the farm, and the previous turn-38 joint rule. Recompute the two bounds pooled over the 32 openings. Run the conditional training comparison only if the larger pooled matrix clears the same ten-point and positive-identity criteria. Those 32 seeds are development data either way. No selection uses the later evaluation panels.

If training proceeds, use the groups separately for two fits. Each policy uses one fixed first assignment. For the turn-38 correction, fit a depth-two decision tree for each first assignment. Choose the first assignment by the highest mean score of its held-out corrections in four folds grouped by opening seed. Refit the correction tree on all training rows. Resolve ties by lower assignment ID. Compare the resulting rule with the best fixed schedule of 81, the best unchanging assignment, a tree using only the turn-29 view, that same early-view control constrained to the selected first assignment, and the best conditional and fixed rules with joint destinations. Include the previous joint rule learned in the [three-review study](review.md).

Evaluate on 48 separate openings with two future draws each. Check generalization separately on 24 seeds moving the change to turn 33 and 24 more facing the previous reinforce and screen opponents starting on turn 29. Preserve the best rigid schedule as the default unless both fits improve by ten points or more with positive paired 95% intervals on the main panel. Require positive intervals against the early-view control with the same first assignment and a within-draw permutation of the new observations to attribute a benefit to the new view. Require a positive interval against the learned joint rule for both fits to claim that independent assignments add value. Check direction separately on the two draws. Use 5,000 paired resamples of opening seeds with siblings intact. All panels are development evidence. The locked test seeds remain reserved.

As supplementary controls, score the four simultaneous choices to move each corps to the ridge or keep it on the farm after the same farm opening. This checks whether the identity of the redirecting corps matters. For a learned split, also restrict only the second assignment to joint targets, keeping the selected first assignment. Score the frozen screen candidates on the separate evaluation games even if the larger matrix rules out training. This lets us distinguish a useful fixed schedule from a small-sample selection effect.

The fixed benchmark from the three-review study starts both corps toward the farm. At 38 it stays at the farm with at least 21 fresh contacts nearby. Otherwise it chooses east if there is any fresh contact near Papelotte and ridge if there is none. Both reported training fits in that earlier study learned the same tree. This is a stronger baseline for the new method than a joint schedule with no observations.

## What survived the larger screen

The two strongest schedules from the small screen scored **70.3% and 71.9%** on 96 new games. Most of the trouble came against ordinary staff. Both scored just 31.3% against it. After checking all 81 schedules on these 32 openings, a different option led at 79.2%. Send both corps to the ridge on 29, then return I Corps to the farm on 38.

| Development menu | Best preplanned schedule | Best choice by opponent identity | Ceiling by public view | Room over fixed |
| --- | ---: | ---: | ---: | ---: |
| Joint throughout | 61.5% | 89.6% | 90.6% | 29.2 points |
| Independent | 79.2% | 94.8% | 97.9% | 18.8 points |

These are in-sample estimates. The observation ceiling can choose a different correction for every distinct view, using the final results of the same games. It can therefore exceed the score of a rule that only knows which opponent it faces. It bounds the specified choice of a common starting assignment and one correction on these development games. It cannot bound performance on the partial matrix saved for evaluation.

The larger screen cleared both criteria. The two fits shared that screening decision but drew on disjoint sets of games. Both chose the same rigid schedule, 4 → 1, and the same initial split, 1, for the learned policy. Both assigned 90.6% mean score to the selected split in grouped training folds. These scores helped choose the opening and are optimistic estimates of performance.

* **Fit A** sent both corps to the ridge when France had at most 21 fresh contacts. Otherwise, if French cohesion was at most 85, it sent I to the east and Guard to the farm. With higher cohesion it concentrated both at the farm.
* **Fit B** concentrated both at the farm with at least 24 fresh reports near it. Otherwise it kept I at the farm and sent Guard to the east with at most 22 fresh contacts in total, or kept Guard targeting the ridge with more.

The supplementary rules with only two final options used one decision each. They sent both corps to the ridge with at most 21 or 22 fresh contacts respectively, and to the farm otherwise.

## How to reproduce the results

| Collection | Positions | Terminal continuations | Simulator turns |
| --- | ---: | ---: | ---: |
| Initial screen | 12 | 972 | 70,320 |
| Larger matrix and fitting | 96 | 7,776 | 562,560 |
| Evaluation and controls | 408 | 5,370 | 407,382 |
| Total | 516 | 14,118 | 1,040,262 |

The counts include each unique collection once. Verification replays are separate. Each simulator turn counts a call to the game's step function. The opening is shared within each position and the middle segment is shared within a first assignment.

The [simulator](assignment-game.cjs) uses the same Waterloo engine as the game. It forks at 29 using a hashed future stream and forks again at 38 while keeping that stream. Identical random seeds do not force events to line up after the plans diverge. The player observes own cohesion, fresh and stale contact counts, fresh horse contacts, and ownership and fresh contact counts within six hexes of the three objectives. The two reactive opponents in the transfer panel respond to Coalition observations using the [earlier rules](review.md#where-it-breaks).

The [runner](assignment-run.cjs) generates independent starting and future seeds for each panel and rejects collisions. The [small screen](assignment-screen.json) and [larger matrix](assignment-train.json) store all 81 endings per position. The [evaluation](assignment-test.json) stores the fitted rules and only the endings needed to reproduce their results and controls. At every position, `branches[a].late` is the turn-38 observation reached by first assignment `a`, and `branches[a].outcomes[b]` records the final result after second assignment `b`. For the shuffle control every opponent receives each of the others' choices, including its own, with equal probability within its opening and draw. The first assignment, response frequencies and revision counts are preserved.

The [training procedure](assignment-policy.cjs) uses the same tree builder as the earlier review studies. A leaf needs 10% of training examples, rounded up to at least two. The [selection code](assignment-select.cjs) receives only the training archive, validates the openings and returns the eligible second assignments. The [report](assignment-report.cjs) reconstructs the fits before checking the archived evaluation choices. Intervals are conditional on the fits, the dates and the opponents, with no adjustment for multiple comparisons. Both fits, when run, share the evaluation games. No evidence here covers the discovery of an opening, the learned assignment of other corps, or an unfamiliar map.

The archives include source fingerprints. The report counts assignment changes separately from issued orders. An assignment change need not be delivered if the corps is unavailable.

Each full development position took 28 common opening turns, nine turns for each of nine first assignments, and 71 turns for each of 81 endings. That totals 562,560 simulated turns for the larger matrix. If the split opening and the two final options had been specified in advance, those 96 positions would have cost 96 × (28 + 9 + 2 × 71) = 17,184 turns. This is a prospective budget for a replication. The larger search was necessary to discover the candidate in this study.

Run from the repository root with Node 22 or later.

```sh
node research/grand/assignment-screen.cjs
node research/grand/assignment-report.cjs --development
node research/grand/assignment-report.cjs
node --test tests/grand.test.cjs research/grand/*.test.cjs
```

To regenerate all three archives with local CPU workers, use fresh output paths.

```sh
out=$(mktemp -d)
node research/grand/assignment-run.cjs --stage screen --workers 6 --out "$out/screen.json"
node research/grand/assignment-run.cjs --stage train --workers 7 --out "$out/train.json"
node research/grand/assignment-run.cjs --stage test --workers 6 --train "$out/train.json" --out "$out/test.json"
for stage in screen train test
do
  cmp "research/grand/assignment-$stage.json" "$out/$stage.json"
done
node research/grand/assignment-report.cjs "$out/screen.json" "$out/train.json" "$out/test.json"
```

### Supplementary test of the opening assignment

Both fitted rules selected the same split on turn 29. This prompted a secondary comparison while the evaluation was running, before reading its outcomes. To isolate what the initial split contributes, force the final decision to be between concentrating both corps at the farm and concentrating both at the ridge. Fit the same depth-two rule separately after starting at the farm (0), splitting (1), or starting at the ridge (4). On each training panel select the stronger joint start by four-fold validation. Compare that control with the split start on fresh games. This comparison keeps the final menu fixed while allowing the opposing response and observations to depend on the opening.

Also test whether either corps alone can make the correction. From the same split start, learn separate two-option rules allowing only Guard to move to the farm or only I Corps to move to the ridge. Each can also keep the split. All five comparisons use branches already required by the main study. These are secondary diagnostics motivated by the training outcomes and cannot change the primary success criteria.
