# Can Qwen learn to beat Champion?

[Interactive course](https://www.tylermalka.com/clausewitz-rl/learn.html) · [Inspect every decision](https://www.tylermalka.com/clausewitz-rl/qwenrl.html) · [Protocol](protocol.md) · [Additional diagnostics](diagnostic.md) · [Data](../data/qwenrl.zip)

**The model changed its preferences but kept the same strategy on every eligible board.** After training Qwen3.5-4B’s projector and language LoRA on game rewards, its player scored **51.23%** against stochastic Champion (95% interval 49.45% to 52.97%). The interval includes parity. Always keeping center earned the identical score on every map.

[![Changes in Qwen’s probability of switching and held-out scores](../data/qwenrl.png)](https://www.tylermalka.com/clausewitz-rl/qwenrl.html)

## The locked test

We evaluated the last checkpoint on 800 new maps, 20 per campaign and site, playing both seats. On 1,507 eligible boards Qwen chose once on turn three. The 93 earlier endings count for every player. Each eligible position had two paired continuations per option. Each start has equal weight after averaging those two scores. Across the selected continuations and early endings there were 1,576 wins, 21 draws and 1,510 losses. Simply pooling those outcomes would underweight early endings.

| Player | Score against Champion | Trained Qwen minus player, percentage points |
| --- | ---: | ---: |
| Final Qwen | 51.23% [49.45, 52.97] | — |
| Starting Qwen | 51.23% [49.45, 52.97] | 0.00 [0.00, 0.00] |
| Always keep center | 51.23% [49.45, 52.97] | 0.00 [0.00, 0.00] |
| Always switch | 51.03% [49.20, 52.81] | +0.20 [−1.28, +1.69] |
| Earlier agreement replay learner | 51.16% [49.38, 52.89] | +0.08 [−0.83, +0.98] |
| Exchange images within campaign, site and seat | 51.23% [49.45, 52.97] | 0.00 [0.00, 0.00] |

Intervals resample whole maps 20,000 times within campaign and site, retaining both seats and all players. They condition on one training seed and order. The earlier learner uses its original forward order and seed 41. The image check averages all other eligible boards’ choices in the same group and recomputes the exchange in each resample. A constant choice cannot gain from the image, even if the underlying scores depend on it.

Every eligible board went through final Qwen. The two strategies had different mean rewards on 493 boards. We evaluated the starting model and earlier learner on those 493, and the first three checkpoints on 104, 165 and 114 of them respectively. Equal scores and early endings always count. We cannot infer an unobserved action from a score tie.

## Retention and the decision boundary

| Campaign | Score just after training | Final score | Final switches |
| --- | ---: | ---: | ---: |
| Schwerpunkt | 54.19% | 54.19% | 0 / 385 |
| Kleinkrieg | 52.13% | 52.13% | 0 / 393 |
| Nebel Vedettes | 47.06% | 47.06% | 0 / 348 |
| Kulminationspunkt | 51.56% | 51.56% | 0 / 381 |

Score changes on each earlier campaign and across all three were zero with point intervals at zero. There was no score-relevant strategy change to retain. We cannot attribute this stability to replay. A matched no-replay run would be needed for that comparison.

On the 493 positions with unequal mean rewards the median probability of switching at training temperature went from 24.90% to 33.92%. Across all final predictions the maximum reached 42.76%. The deterministic rule requires more than 50%. Changing temperature alone cannot reverse the ordering.

## Did the model learn useful distinctions?

These [exploratory checks](diagnostic.md) preserve the deterministic primary result.

* **Ranking.** Among 803 pairs from 472 boards with opposing empirical winners within the same campaign, site and seat, Qwen ranked the better switching opportunity higher 52.43% of the time [45.21, 59.58], up from 51.12%. The paired change was +1.31 points [−9.08, +11.51]. Two draws per strategy give noisy evidence of which is better.
* **Sampling.** At training temperature, expected game score was 51.20% [49.55, 52.82]. The change from starting Qwen was +0.023 points [−0.119, +0.166]. The gain over exchanging switch probabilities across matching boards was +0.033 points [−0.017, +0.080]. Neither comparison establishes an advantage.
* **Component resets.** On the 104 distinct training positions we restored one component at a time to its starting values. The mean absolute shift in the keep margin was 1.325 with both changes, 1.317 keeping just the projector change and 0.034 keeping just the LoRA change. The projector accounted for most of the observed shift in this removal check. These are not independently trained alternatives. All versions kept center, scoring 53.00% on training outcomes and 53.85% on reserved draws for the same boards.

The projector had 8,278,893 numerically different values at the end (30.36%). All 497,920 LoRA values differed. These counts compare stored values and cannot distinguish rounding from zero gradients or updates that later canceled.

**Next experiment.** Before increasing the training budget, separate the global preference for keeping center from how Qwen ranks individual boards. Estimate an action offset on training data alone, compare with the identical offset on frozen Qwen and retain the image exchange and constant controls on new maps. A change in switch frequency alone would still be insufficient evidence of useful visual learning.

The clean checkout reproduced all 800 maps from the actors. Direct uncached Qwen play on the first map in each of the 40 campaign and site combinations reproduced the recorded prefixes, choices and selected continuations for both seats, including 76 eligible decisions and 156 endings.

## What learns, and what stays frozen?

The [earlier learner](../priority/results.md) stored Qwen’s visual embeddings and fit a separate 32-unit network. This experiment trains Qwen’s own A/B responses from pixels. It starts with the same crossing-trained projector and the 4-bit Qwen3.5-4B checkpoint. There is no separate decision head.

* The vision encoder stays frozen. It converts the 288 × 288 public board into visual features. Hidden terrain and hidden rivals are masked.
* The visual projector translates those features into 81 language-model inputs. Its two dense layers and normalization contain 27,271,680 trainable parameters stored in bfloat16.
* Language layers 30 and 31 have rank-4 LoRA adapters on 15 transformations with 497,920 trainable parameters in float32. For input X, each adapted layer adds 8 × (X A) B to its frozen output. The four intermediate channels constrain how connections can change together. A starts random and B starts at zero, so the initial correction is zero.
* Qwen scores the tokens A and B. The public prompt includes the campaign, turn and seat. We ask twice with the choices reversed and take half the difference between the two A-minus-B logit gaps. A positive margin favors keeping center. This cancels any fixed preference for the letter A.

This is a full-feedback contextual bandit with one intervention per game. Both players use the same checkpoint of Champion PPO. The opponent always samples unguided moves. Our player samples with the default center order, which biases movement toward the center columns and the opposing headquarters. On turn three Qwen can drop that guidance and take the highest-scoring legal action for the rest of the game. The switch bundles two changes. We cannot attribute its effect to guidance or sampling alone.

### Where the gradient comes from

The simulator supplies the rewards. For each eligible training position we try both options from the identical prefix with four paired continuations. Their starting random streams are matched within each pair. A win earns 1, a draw ½ and a loss 0. Training sees the mean observed return for each strategy. No gradient passes through the simulator.

Let m be the margin for keeping center, p = sigmoid(−m/3) the switch probability, and p₀ its value at initialization. The two mean returns are K for keeping center and S for switching. We maximize

```text
J = (1 − p) K + p S − 0.08 KL(Bernoulli(p) || Bernoulli(p₀))
```

For example, the first position in update one scored 0.25 for keeping center and 0.50 for switching. The starting A-minus-B gaps were 6.125 and −0.5. That gives a margin of 3.3125 and a switch probability of about 24.9%. At initialization the penalty has zero slope. Each additional percentage point of switch probability raises expected reward by 0.0025 on this board alone.

To trace the change backward, multiply the reward slope by the probability slope and then by the sensitivity of the score difference to each weight. Contributions through shared paths add together. The same weight can receive opposite gradients on two boards because their activations differ. This local calculation does not explain the concept represented by a neuron. [Try this with one shared weight](https://www.tylermalka.com/clausewitz-rl/qwenrl.html#demo).

We average the two position gradients, clip their combined norm to 1, then minimize −J with Adam at 0.000003. Both model and optimizer carry across the four campaigns. Each stage has 16 steps. From 400 training maps we sample positions with unequal returns, 32 in the first stage and 24 new plus eight rehearsed positions in each later stage. That gives 104 distinct positions and 128 exposures. Only previously trained seats on remembered maps can reappear. The 48-map reservoir favors maps with consistent advantages across two halves of the training games. Starting margins were computed in advance using the unchanged starting model. Future positions do not enter earlier updates or memory.

The training pass took 635 seconds including 77 seconds for the starting margins, excluding model loading, game collection and test inference. MLX reported a peak of 11.2 GB. Each update ran four prompt passes through the model with gradients. No saved vision embeddings entered training. At evaluation only, the two prompts for a board share that board’s image embedding within the same checkpoint. We checked the resulting logits against separate uncached calls.

## Reproduction

Install the repository’s development dependencies. These commands replay the simulator logs and rebuild the statistics and interactive report on CPU using three public archives. The archives contain matched trajectories, training references, per-update measurements, checkpoint hashes and recorded predictions. The new archive omits the large model weights. CPU checks of the parameter counts use the recorded per-tensor changes and stage norms. Recomputing them from weights requires the MLX run.

```bash
set -e
work=$(mktemp -d)
py=.venv/bin/python
for study in midgame priority qwenrl; do
    unzip -q "research/data/$study.zip" -d "$work"
done
"$py" -m research.qwenrl.games --root "$work/qwenrl" --mode verify --workers 3
for task in analysis ranking; do
    "$py" -m "research.qwenrl.$task" --root "$work/qwenrl" --previous "$work/midgame" --verify
done
"$py" -m research.qwenrl.diagnose --verify --root "$work/qwenrl" --audit "$work/priority"
"$py" -m research.qwenrl.publish --root "$work/qwenrl" --previous "$work/midgame" --audit "$work/priority" --output "$work/page.html"
"$py" -m research.qwenrl.plot --root "$work/qwenrl" --output "$work/plot.png"
cmp docs/qwenrl.html "$work/page.html"
```

For fresh training, use Apple Silicon with the [Qwen and Champion setup](../intervention/results.md#reproduction), the [detector](../relearn/results.md#reproduce-or-use-the-controller) and the matching starting projector. Use the original midgame and priority archives in `results/` and an empty `results/qwenrl` directory. The archived configuration records the exact model revision, seeds and library versions. Different hardware or kernels can affect numerical results. The final checkpoint contains just the projector and LoRA tensors. The [live player](play.py) restores them into the same base model and leaves Arena defaults unchanged.

```bash
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
"$py" -m research.qwenrl.learn
"$py" -m research.qwenrl.games --workers 4
"$py" -m research.qwenrl.score
"$py" -m research.qwenrl.analysis
"$py" -m research.qwenrl.ranking
"$py" -m research.qwenrl.diagnose
"$py" -m research.qwenrl.play --verify
"$py" -m research.qwenrl.play --stage 4 --seed 120000000
"$py" -m pytest -q tests/test_qwenrl.py
```
