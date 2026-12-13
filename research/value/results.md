# Can Qwen improve its moves while getting worse at predicting their value?

[Explore the counterfactuals](https://www.tylermalka.com/clausewitz-rl/value.html) · [Locked design](protocol.md) · [Download the records](../data/value.zip)

**The model that scored best on isolated decisions was much worse at playing whole games.** Adding hard-example replay and a KL anchor improved the fixed one-move score from 50.78% to 58.59%. In autonomous play on the same 32 starts as its parent, the new player scored **10.94%**, down from **37.50%**. We are keeping Guided as the working baseline. Neither controller demonstrated superiority over Champion.

[![Score against Champion after 1, 3, 10 or 30 moves, and in complete games](../../docs/data/value.png)](https://www.tylermalka.com/clausewitz-rl/value.html#games)

## Learning from the positions Qwen creates

In the [previous study](../transfer/results.md) the visual policy called Guided learned to favor rival-occupied cells. When the teacher preferred a different kind of move, taking Guided’s pick often cost points. This experiment gave Qwen a way to predict the consequences of individual moves while learning continually.

We started all four runs from Guided. Each stage used eight new games. At turn three, the current checkpoint played one to three moves before we branched the game. These short sequences put each learner in positions created by its own choices. For each eligible position we tried six alternatives, including the model’s pick and Champion’s top pick. We sampled three continuations per move, then five more for the leader and two alternatives favored by their scores and uncertainty. Subsequent moves came from Champion, with a greedy rival in stage six.

Every run made **91 roll-in moves**, learned on **46 positions** covering **276 candidate actions** and used **1,518 simulated endings**. Two games per run ended before a training decision. The learner repeated other current examples to keep the budget at 36 two-position updates. Each run used the same starts. The positions reached after those starts could differ.

A shared head reads two numbers per legal cell. One is a policy score. The second, after a sigmoid, predicts the expected game score after taking this move and handing play to the continuation policy. Qwen chooses the highest policy score plus twice the difference between predicted value and 0.5. A zero-initialized value output leaves the initial ranking intact. Training updates Qwen3.5-4B’s vision-language projector, the language LoRA adapters and both output rows. The [protocol](protocol.md#fixed-implementation-details) gives the loss, sampling rule and rates.

## What did it retain?

The first four stages revisited open terrain, villages, deep fog and winter. Then we introduced eight previously held-out layouts on fresh seeds and switched the rival from sampling to greedy play. This measures continued adaptation from a model already familiar with the campaigns. We restored all six checkpoints per method and evaluated each across the same six groups of test positions. The [interactive matrix](https://www.tylermalka.com/clausewitz-rl/value.html#memory) lets you inspect every cell.

| Method | Immediate learning | Forgetting ↓ | Forward transfer | Final one-move score | Rival cell picks / 24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting Guided | — | — | — | 50.78% | 24 |
| Sequential | 0.00 | +1.25 | −1.56 | 48.44% | 8 |
| Hard replay | +2.86 | +4.06 | −5.31 | 45.83% | 9 |
| KL anchor | +3.39 | +4.38 | −5.63 | 45.83% | 10 |
| Both | **+5.99** | **−6.25** | −4.06 | **58.59%** | 10 |

The first three columns are averages in percentage points. Learning compares a stage immediately before and after training on it. Forgetting measures the score right after learning an earlier stage minus its final score. Negative forgetting means improvement. Forward transfer compares the score just before each later stage with the starting model on that same stage.

**The combined policy improved after revisiting earlier skills, but showed negative forward transfer.** Its final scores on the first five stages were 6.25 points above their respective post-training scores on average. Yet before each new stage it tended to perform worse than Guided there. The combined policy’s score across all tests jumped from 46.88% to 58.59% on the final stage. With only eight starts per test group and one seed for training, that jump needs replication. The replay arms repeatedly selected the same mistakes. In the combined run, four examples filled 17 of 20 rehearsal slots.

The probes included 48 independent starts. One ended early and counted equally for all models. For the remaining 47, the simulator evaluated every legal move, totaling 1,188 moves and 4,752 endings. Each move had four matched continuations. Combined earned more than Guided on 12 starts and less on seven. The remaining 29 tied, including the early result. The paired gain of **7.81 points** had an exploratory 95% interval of **+0.26 to +15.63** using 20,000 resamples of starts within stages. This conditions on the recorded endings and the trained weights. A different set of continuations or training seed could change it.

## A poor forecast can still change the ranking

The final combined model predicted an average value of **10.27%** across the 1,188 options. They actually earned **47.15%**. Of the forecasts, 741 were below 5% or above 95%. Mean squared error against individual continuation scores rose from 0.244 for a constant 0.5 to 0.409 for Combined, averaging moves within each position before averaging positions. The value estimates were badly calibrated.

We then [removed the explicit value term](https://www.tylermalka.com/clausewitz-rl/value.html#value) from the saved scores. This changed eight of 47 picks. The policy alone scored 57.03%. The deployed combination scored 58.59%, a difference of +1.56 points with an exploratory paired interval from −2.08 to +5.99. This check cannot isolate what value supervision contributed during training because the two outputs shared features and gradients throughout training.

## From the opening

We measured 4,437 autonomous Qwen decisions. The primary player lost 26.56 percentage points relative to Guided (paired 95% interval −40.63 to −12.50) and 32.81 relative to Champion (−46.88 to −18.71). The new checkpoint failed both criteria.

| Player against stochastic Champion | Wins | Draws | Losses | Score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined | 3 | 1 | 28 | 10.94% | 3.13–20.31% |
| Starting Guided | 12 | 0 | 20 | 37.50% | 21.88–53.13% |
| Stochastic Champion | 14 | 0 | 18 | 43.75% | 28.13–59.38% |

[Compare the first disagreement on each map](https://www.tylermalka.com/clausewitz-rl/value.html#games). Both players see identical positions up to this choice. They make all later decisions independently, so individual outcomes cannot isolate that first move's effect.

The [four test footprints](play.py) are research-only variations on Talavera, Buçaco, Badajoz and Quatre Bras, using the [documented game motifs](../../README.md#play-all-25-maps). Their playable boundaries differ from all 25 public maps. We crossed each with every campaign, ran both seats and kept the same opponent and environment seeds across controllers. Every Qwen move came from the image, public prompt and legal options. No rollouts or teacher scores were used during play.

The primary comparison used the final combined checkpoint specified before scoring. The intervals resample whole seat pairs within campaigns, retaining the same maps across players. A win earns one, a draw half. A superiority claim requires lower 95% bounds above 50% against the opponent and above zero for the difference from the matched Champion control. The sample contains 16 independent seeded map pairs, so the intervals are wide.

## How far can Qwen play before handing control back?

We designed this exploratory check after seeing weak results in the first 18 Combined games. We kept each recorded opening through 1, 3, 10 or 30 friendly moves. Champion then played both seats from four fresh matched random streams per unfinished game. We retained completed games at their actual score. This changes the distribution of positions in which the continuation player starts. It cannot attribute a loss to an individual decision.

| Friendly decisions before hand-off | Combined | Starting Guided | Champion | Combined minus Guided, points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 55.08% | 51.17% | 51.17% | +3.91 [−7.42, +16.02] |
| 3 | 53.52% | 57.81% | 51.17% | −4.30 [−14.06, +5.08] |
| 10 | 43.36% | 54.69% | 50.00% | −11.33 [−20.31, −2.73] |
| 30 | 29.69% | 44.53% | 46.09% | −14.84 [−28.91, 0.00] |

The first two comparisons are inconclusive. At ten moves the trained player trailed its parent, even though Champion took over for the rest. These intervals are descriptive and unadjusted for multiple comparisons.

## Why the signal may have failed

The training reward asks what happens if Champion takes over after a move. The autonomous test asks what happens if Qwen continues. A move that leaves a difficult follow-up can still look good under the first objective. Training on one to three of Qwen’s preceding moves did little to cover the positions it created later in the game. The same-opening hand-off results are consistent with this explanation. They do not rule out poorly calibrated values, concentrated replay or ordinary training instability.

The next experiment should keep Guided frozen as the reference, extend the learner’s own continuations, and compare those targets directly with Champion continuations on matched training positions. In parallel, train a value-only auxiliary head with a smaller update rate and no direct contribution to the action score. Use new openings for confirmation and make full-game performance the selection criterion. The 32 starts in this report have now informed that hypothesis.

## Reproduce

The [archive](../data/value.zip) contains public input hashes, training trajectories, per-candidate continuations, checkpoint hashes, the per-action scores and value predictions at every probe, and complete game records. The local model weights are excluded. We reproduced all 6,072 training continuations from the pinned Champion checkpoint in a separate checkout. CPU verification checks the saved legal choices, game transitions, scoring and summary without regenerating neural outputs.

With the development dependencies installed, run the following in the repository root.

```bash
set -e
py=.venv/bin/python
out=$(mktemp -d)
unzip -q research/data/value.zip -d "$out"
cp "$out/value/summary.json" "$out/saved.json"
"$py" -m research.value.games verify --root "$out/value"
"$py" -m research.value.handoff verify --root "$out/value"
"$py" -m research.value.analysis --root "$out/value"
cmp "$out/saved.json" "$out/value/summary.json"
"$py" -m research.value.publish --root "$out/value" --dest "$out/rebuild"
```

For fresh model training, [recreate Guided](../transfer/results.md#reproduction) on Apple Silicon first. Start with an empty `results/value`. The study pins the exact parent adapter by SHA-256. A different training environment may produce a different parent and requires a separately versioned replication.

```bash
set -e
py=.venv/bin/python
"$py" -m research.value.games run
"$py" -m research.value.play controls
"$py" -m research.value.learn
"$py" -m research.value.play all
"$py" -m research.value.handoff run
"$py" -m research.value.analysis --resimulate
"$py" -m research.value.publish
```

Use `research.value.games resimulate` to regenerate start and probe trajectories using Champion. With the local checkpoints, `research.value.play verify` recomputes the Qwen evaluation decisions. Training requires no external services once the weights are cached.
