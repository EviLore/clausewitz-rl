# Which games should a player remember?

[Explore the replay buffer](https://www.tylermalka.com/clausewitz-rl/priority.html) · [Protocol](protocol.md) · [New evaluation and memory audit](../data/priority.zip) · [Original training archive](../data/midgame.zip)

**Agreement weighting selected more repeatable decisions. We found no improvement in retained score on new maps.** On remembered positions, the option that looked best during training led by 6.94 points on fresh draws with agreement weighting, compared with 1.60 points with uniform replay. On 800 unseen maps, the estimated difference in retained score was −0.025 percentage points (95% interval −0.226 to +0.180).

[![Effects of replay selection on familiar positions and on new maps](../data/priority.png)](https://www.tylermalka.com/clausewitz-rl/priority.html)

## What changed?

The [previous experiment](../midgame/results.md) found that a 48-map memory and a KL penalty stabilized choices without establishing a reliable gain in retained score. We changed which maps entered that memory. Everything else stays fixed, including the original 400 training maps and four paired draws per eligible position.

Each player starts with center guidance for stochastic Champion. On turn three, it may switch to unguided greedy Champion for the rest of the game. The opponent is the frozen stochastic Champion PPO. Each training draw tries both options from the same position with common initial random streams. The learner predicts the average score difference, greedy minus center. A predicted advantage above 2.5 percentage points triggers the switch. Wins score one and draws half.

Let A be the mean advantage on the first two draws and B the mean on the other two. The map takes the larger weight of its two seats. A seat that never reaches the decision receives no boost.

| Rule | Weight | Reason |
| --- | --- | --- |
| Uniform | 1 | Give each map an equal chance |
| Magnitude | 1 + 8 × abs((A+B)/2) | Favor large observed gaps |
| Agreement | 1 + 8 × √max(0, A × B) | Require both halves to favor the same option before adding weight |

Each map gets one uniform random number U, shared across methods for the same learner seed. Keep the 48 smallest keys −log(1−U)/weight among the previous reservoir and the incoming campaign. Every map retains a chance. An old map keeps its original key. Discarded examples cannot return. Within the retained maps we still draw eligible examples uniformly. We intentionally bias replay toward the selected maps without correcting the loss for sampling probability.

All methods compute the same weights, score the same incoming block for teacher predictions, and take the same 128 Adam updates per campaign with 48 slots per batch. From campaign two, 16 slots use stored examples. We reuse the [original KL penalty](../midgame/protocol.md). The 48-map budget refers to the learner’s rehearsal memory. The separate audit logs and checkpoint files are for analysis only.

## Do the choices hold up on familiar boards?

We gave the original 757 eligible training positions two extra independent paired draws each. These 3,028 additional endings were unavailable to the learners. We used the sign of each seat’s four-draw training advantage to evaluate the same preferred choice on the new draws. A training tie or early ending contributes zero. We average both seats for each retained map, then all 48 slots before campaigns 2, 3 and 4, all 24 campaign orders and five seeds.

| Rule | Training winner’s apparent edge | Same choice on independent draws |
| --- | ---: | ---: |
| Uniform | +12.63 points | +1.60 points |
| Magnitude | +19.53 points | +4.73 points |
| Agreement | +19.35 points | +6.94 points |

Magnitude and agreement had similar apparent advantages. Agreement kept more of that edge on fresh draws. This is a descriptive check on a fixed training set. The numbers measure the quality of the retained reward signal. They do not score the policy. Different memories reuse maps and outcomes, so treating slots as independent trials would overstate the evidence.

## Do they help on fresh maps?

We trained five learners under each rule in all 24 campaign orders, for 360 runs and 1,440 checkpoints. The 800 fresh maps span four campaigns and ten sites. Of 1,600 games in both seats, 1,507 reached the decision and 93 ended earlier. Each eligible game supplied two draws per option. Each early result counts once for every policy. We replayed all 6,121 evaluation endings in the simulator. On the first map of each campaign and site, the live forward-order agreement learner (seed 41) reproduced 72 decisions and all 152 sampled endings, including eight early games.

| Replay rule | Final game score | Score at acquisition | Earlier campaigns at end | Retention, points | Choices changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 51.52% (49.72–53.34%) | 51.557% | 51.552% | −0.005 | 37.98% |
| Magnitude | 51.58% (49.77–53.42%) | 51.561% | 51.557% | −0.004 | 35.33% |
| Agreement | 51.59% (49.78–53.42%) | 51.573% | 51.543% | −0.030 | 35.32% |

Acquisition and retention concern the first three campaigns in each order. Retention is final minus first-learned score. We average eligible choice changes equally across those three campaigns. The final game score includes all four campaigns. Scores average individual policies, not a vote. Agreement changed the replay sample by 11.45 of 48 maps on average versus uniform and changed 18.01% of eligible final decisions for the same seed and order. Those differences largely canceled out in average score.

| Agreement minus comparator, percentage points | Estimate | Paired 95% interval |
| --- | ---: | ---: |
| **Retention versus uniform (primary)** | **−0.025** | **−0.226 to +0.180** |
| Retention versus magnitude | −0.026 | −0.161 to +0.109 |
| Final score versus uniform | +0.071 | −0.098 to +0.245 |
| Final score versus magnitude | +0.005 | −0.127 to +0.139 |
| Final score versus always keeping center | −0.366 | −1.207 to +0.488 |
| Final score versus always switching | +0.041 | −0.966 to +1.027 |

Always keeping center scored 51.95%, and always switching scored 51.55%. The agreement learner’s interval against stochastic Champion includes 50%. For the original forward order alone, agreement scored 51.38%, uniform 51.35% and magnitude 51.33%. Agreement’s forward retention advantage over uniform was +0.163 points (−0.321 to +0.658).

We resampled whole maps 20,000 times within each campaign and site, averaging orders and training seeds within maps first. The intervals condition on this training sample and these learners. The orders are repeated evaluations on shared maps. Only the primary contrast was used to decide whether value-aware replay improved retention. This experiment examines one decision on turn three against one checkpoint. It does not establish whether adapting the visual encoder would help.

## Why training takes seconds

The [Qwen3.5-4B encoder](../relearn/readout.py) runs its frozen vision tower and projector once per eligible board. The language decoder does not generate text. The [feature cache](../selector/features.py) contains 432 spatial features and two detector scores per board. Seven context inputs give a width of 441. The trainable decision model has (441 + 1) × 32 + (32 + 1) × 1 = **14,177 parameters**. No Qwen or Champion parameters receive updates.

| Work measured locally | Elapsed time |
| --- | ---: |
| One warm four-campaign pass, uniform / magnitude / agreement | 0.127 / 0.128 / 0.131 s |
| 360 passes with three workers, including checkpoint saves | 28.9 s |
| Generating independent audit outcomes with six workers | 127.8 s |
| Generating the new evaluation games with six workers | 287.9 s |
| Loading Qwen and its frozen projector | 5.3 s |
| Active feature extraction for 1,507 eligible test boards | 120.1 s |

The [training microbenchmark](timing.py) reports the median of ten passes after one warm-up per rule on one CPU thread, excluding input loading, evaluation and checkpoint writes. Each pass uses 512 optimizer steps. In the first isolated timing of the original anchored learner, the first pass took 0.74 s and the warm median was 0.118 s. Feature extraction includes image preprocessing, the Metal forward pass, conversion to CPU arrays and compression. It ran concurrently with game generation, so those times overlap. The training boards were already encoded by the earlier experiment. These are timings for this machine and workload.

## Reproduction

Unpack both archives beside each other. Use the repository’s development dependencies. The new archive includes the forward-order weights, all 24 orders’ decision and memory records, visual features, game traces, audit draws and results. The original archive supplies the unchanged training data. The following reproduces the analysis, simulator replay, figure and viewer without loading a large model.

```bash
set -e
work=$(mktemp -d)
py=.venv/bin/python
unzip -q research/data/midgame.zip -d "$work"
unzip -q research/data/priority.zip -d "$work"
for task in test audit; do
    "$py" -m research.priority.games "$task" --mode verify --root "$work/priority" --previous "$work/midgame"
done
"$py" -m research.priority.analysis --root "$work/priority" --previous "$work/midgame" --verify
"$py" -m research.priority.plot --root "$work/priority" --output "$work/plot.png"
"$py" -m research.priority.publish --root "$work/priority" --previous "$work/midgame" --output "$work/page.html"
cmp docs/priority.html "$work/page.html"
"$py" -m research.priority.timing --previous "$work/midgame"
```

To regenerate all 1,440 checkpoints from the cached training inputs, train into a fresh directory, then use those weights to check the archived decisions. The reference CPU run used NumPy 2.5.5 and PyTorch 2.15.0. Numerical differences across platforms can affect the weights.

```bash
"$py" -m research.priority.learn --root "$work/refit" --previous "$work/midgame" --workers 3
cp "$work"/priority/{test.json,test.npy,predictions.npz,summary.json} "$work/refit/"
cp -R "$work/priority/test" "$work/priority/audit" "$work/refit/"
"$py" -m research.priority.analysis --root "$work/refit" --previous "$work/midgame" --verify --rebuild
```

Fresh simulation requires the [previous model and checkpoint setup](../midgame/results.md#reproduction). With the original data in `results/midgame`, an empty `results/priority` directory, and the models cached on Apple Silicon, run the following from the repository root. The two additional draws on familiar positions never enter the optimizer.

```bash
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
"$py" -m research.priority.learn --workers 3
"$py" -m research.priority.games audit
"$py" -m research.priority.games test
"$py" -m research.priority.games features
"$py" -m research.priority.analysis
"$py" -m research.priority.play
"$py" -m pytest -q tests/test_priority.py tests/test_midgame.py
```
