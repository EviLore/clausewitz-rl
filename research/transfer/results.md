# Qwen gained nine points on unfamiliar ground. What did it learn?

[Explore all 25 maps](https://www.tylermalka.com/clausewitz-rl/transfer.html) · [Play in the Arena](https://www.tylermalka.com/clausewitz-rl/arena.html?site=arcole) · [Protocol](protocol.md) · [Records](../data/transfer.zip)

**Qwen improved on 13 unseen layouts, tied on two and still fell short of beating Champion.** The [original visual policy](../direct/results.md) scored 36.46% against Champion. Adding goal markers, cover texture, color variation and guidance from Champion raised the score to 45.68%. The paired gain was **9.22 percentage points** with a 95% interval of **4.27 to 14.22**. Champion scored 48.18% in the same role.

The model played up to three consecutive moves on turn three. Champion played both sides before and after that window. The results measure the value of handing those decisions to Qwen. Full games are a separate test below.

## What changed with each intervention?

We trained on the same original ten layouts and reserved all 15 new ones for testing. Each new layout borrows a terrain feature from a historical battle or siege. See the [map directory with individual sources](../../README.md#play-all-25-maps). Each game uses symmetric geometry and randomized terrain. The earlier study held out seeds on familiar shapes.

| Three-move controller | Score against Champion | 95% interval | Changed first pick after color swap / 240 | Matched Champion’s top pick / 240 | Chose rival cell when available / 135 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 36.46% | 32.24–40.63% | 196 | 4 | 0 |
| Goals | 43.85% | 40.05–47.60% | 63 | 49 | 134 |
| Pattern | 43.28% | 39.38–47.24% | 61 | 45 | 124 |
| Guided | **45.68%** | 41.61–49.74% | **31** | **75** | 128 |
| Stochastic Champion | 48.18% | 44.22–52.24% | — | 207 | 59 |

**Goal markers produced the largest observed step.** Goals brackets each side’s public headquarters in its own color. The observed gain over Original was 7.40 points. Pattern adds dots on visible cover and swaps the open and cover fills on 40 of 84 training exposures. It scored 0.57 points below Goals. We changed texture and augmentation together, so we cannot assign separate effects to them.

**Teacher guidance reduced color sensitivity.** Guided and Pattern saw identical images. Guided also learned from Champion’s whole probability distribution over legal moves. It changed 30 fewer first picks under the color swap. Its game score rose by 2.40 points relative to Pattern, but the paired interval spans −1.09 to +5.99. The evidence for the entire package is stronger than the evidence for guidance alone. The swap is a diagnostic. For Original and Goals the fills themselves carry information about terrain.

**Champion remains the target.** Guided minus the matched control was −2.50 points [−6.72, +1.72]. We required the lower bounds to clear both 50% against Champion and zero gain over the matched control. Neither cleared. The count of wins ending in headquarters capture was 308 for Original, 367 for Goals, 361 for Pattern, 375 for Guided and 414 for Champion out of 960 continuations each.

On the **ten familiar layouts with fresh seeds**, Original scored 36.56%, Guided 43.75% and Champion 47.50%. Guided gained 7.19 points [−1.41, +15.78] over Original. Four of 80 starts ended before the decision and count equally for everyone. The two panels use different maps and seeds, so their difference cannot isolate the effect of familiarity.

## Did Qwen learn when to choose a rival cell?

On 135 boards a move to a rival-occupied cell was legal. Original never took one. Guided took one 128 times. Champion’s top pick was in that category just 58 times. This suggests that the policy may have exchanged one strong preference for another.

We split the starts **after seeing the results** using only the common position and Champion’s ranking. The score columns include all three decisions.

| What Champion ranked highest | Starts | Guided picked a rival cell | Guided score | Matched control |
| --- | ---: | ---: | ---: | ---: |
| Rival cell | 58 | 58 | 51.72% | 51.51% |
| Another option with a rival cell available | 77 | 70 | 36.69% | 45.13% |
| No rival cell available | 105 | 0 | 48.93% | 48.57% |

The gap concentrates in the middle row. Champion’s ranking alone cannot tell us which move was better. We therefore forced each of the two competing first picks on the 70 disagreement boards, then let Champion play from there on 16 matched, fresh random streams per choice.

**Champion’s first pick earned 48.21% to Guided’s 39.87%** over 2,240 fresh endings. Guided scored higher on 21 boards, lower on 34 and tied on 15. [Arcole](https://www.tylermalka.com/clausewitz-rl/transfer.html?seed=200000001&side=1#position) favored Champion by 11 points to 8 out of 16. [Rivoli](https://www.tylermalka.com/clausewitz-rl/transfer.html?seed=200000011&side=0#position) favored Guided by 12 to 7. These are the first two eligible examples in panel order. The selection rule singles out a particular type of disagreement, so the 8.35-point shortfall only describes this slice. It cannot be added to the three-move effect.

The next test should train on **both kinds of disagreement** from the original training pool. One approach would learn a value for each legal cell from fresh paired continuations and adapt the number of samples when the leaders are close. A held-out evaluation should measure both avoided mistakes and lost successes. The current 15 layouts have now informed this hypothesis. A fresh confirmation would need independent positions and a new locked design.

### A decision with 54 options and no useful reward difference

[Inspect the Salamanca example](https://www.tylermalka.com/clausewitz-rl/transfer.html?seed=200002030&side=1#position). Guided chose H3, Champion ranked H9 first and Original chose G1. We forced every legal first move, including hold, and ran 32 fresh paired continuations from each. **All 1,728 runs ended in a loss.** With this continuation player, every estimated move value was zero. The training objective would receive no preference from those returns even though the networks gave very different scores. Other continuations could change that conclusion. A sample of 32 losses per move cannot prove defeat is inevitable.

## Playing from the opening

**Guided won four games and lost four.** It chose all 783 friendly moves across the eight games. [Replay the first win](https://www.tylermalka.com/clausewitz-rl/transfer.html#win) to inspect each of the 141 choices on Arcole. The first three wins came from the north seat. The final win came from the south.

| Map | South seat | North seat |
| --- | --- | --- |
| Arcole | Loss · 56 decisions | Win · 141 |
| Rivoli | Loss · 88 | Win · 165 |
| Marengo | Loss · 92 | Win · 113 |
| Salamanca | Win · 74 | Loss · 54 |

The original pilot lost all eight of its full games on other maps and seeds. This demonstration shows that Guided can win autonomously against Champion. Four map pairs give little precision and do not support a head-to-head improvement estimate over the old checkpoint.

## How the comparison works

* We reused the same 64 informative positions, four fitting returns per move and 42 two-position replay updates over four campaigns. Two other draws per move stayed outside training. An early development run misread zero-based stages and skipped the first campaign. It was discarded before scoring. The corrected code checks all 11, 12, 9 and 10 updates and validates the replay pairs, image hashes and stage records against the archived direct run.
* The Qwen3.5-4B visual projector, language LoRA weights and shared cell readout learned together. Original uses the previous final replay checkpoint. The three other models started from the same initial weights. The objective maximizes expected game score with a 0.03 KL penalty toward uniform legal moves. Guided also minimizes 0.15 times the cross-entropy from frozen Champion probabilities to Qwen probabilities. At test time Qwen uses the current image, public prompt and legal set, choosing the largest logit. Champion’s probabilities are recorded separately.
* Each of 15 layouts crossed four campaigns and two terrain seeds. Both seats played each map. There were 5,916 legal choices across 240 first decisions, with a median of 24 and a range of 2 to 54. Guided scored 14,183 options across its 720 decisions. We averaged four paired endings per start, with a win worth 1 and a draw worth ½. The color test changes only two fills on the first image and recomputes the choice without playing out that branch.
* The primary intervals use 20,000 paired bootstrap draws of whole seeded maps within campaign. Seats and controllers stay together. As an exploratory check we resampled all instances of a layout together across campaigns and seeds. Guided’s gain over Original was then 6.56 to 11.82 points at 95%, and the difference from Champion was −5.78 to +0.78. Both calculations condition on a single training schedule. The fixed evaluation covered geometries absent from fitting. It does not establish generalization to unrelated games or robustness to new training seeds.

## Reproduction

To verify the saved actions, public images, simulator outcomes, schedule and analyses on CPU, install the development dependencies and use a fresh output directory. The two archives contain logs and hashes. Weights stay outside Git.

```bash
set -e
py=.venv/bin/python
out=$(mktemp -d)
unzip -q research/data/direct.zip -d "$out"
unzip -q research/data/transfer.zip -d "$out"
"$py" -m research.transfer.games verify --root "$out/transfer25" --previous "$out/direct"
"$py" -m research.transfer.salamanca verify --root "$out/transfer25"
"$py" -m research.transfer.alternatives verify --root "$out/transfer25"
cp "$out/transfer25/summary.json" "$out/saved.json"
"$py" -m research.transfer.analysis --root "$out/transfer25" --previous "$out/direct"
cmp "$out/saved.json" "$out/transfer25/summary.json"
"$py" -m research.transfer.publish --root "$out/transfer25" --dest "$out/rebuild"
```

For fresh training, first [reproduce the direct checkpoints](../direct/results.md#reproduce-the-study) on Apple Silicon. With an empty `results/transfer25` run the following commands. The two exploratory scripts use fresh streams starting at 230000000 and 240000000. The saved game starts stay fixed.

```bash
set -e
py=.venv/bin/python
"$py" -m research.transfer.learn
"$py" -m research.transfer.games controls
"$py" -m research.transfer.play score
"$py" -m research.transfer.games finish
"$py" -m research.transfer.analysis --with-teacher
"$py" -m research.transfer.salamanca run
"$py" -m research.transfer.alternatives run
"$py" -m research.transfer.publish
```

Use `research.transfer.play verify` to recompute model logits with the local weights. The CPU replay checks the recorded logits against legal sets and chosen actions. It does not regenerate those logits. Use `resimulate` in each game script to regenerate Champion’s moves with the pinned checkpoint.
