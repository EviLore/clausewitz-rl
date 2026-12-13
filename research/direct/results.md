# What happens when Qwen chooses the moves?

[Inspect a real decision](https://www.tylermalka.com/clausewitz-rl/learn.html#spatial) · [Replay the full games](https://www.tylermalka.com/clausewitz-rl/learn.html#autonomy) · [Protocol](protocol.md) · [Game and training records](../data/direct.zip)

**Giving Qwen three moves cost 18.125 percentage points compared with letting Champion keep control.** In the [previous experiment](../switch/results.md) Qwen decided once between two strategies. This time it scored every legal action, picked a cell, saw the next board and chose again. It made 225 decisions among 4,423 legal options on the held-out maps. It chose a different first action from Champion on every eligible board.

[![Matched game scores and a visual intervention on the same position](../data/direct.png)](https://www.tylermalka.com/clausewitz-rl/learn.html#spatial)

## The cost of taking control

The primary player trained the Qwen3.5-4B visual projector, language LoRA and a shared scoring layer with replay. It scored **38.44%** against stochastic Champion, with a 95% interval from 31.41% to 45.94%. The same starts with stochastic Champion controlling both sides gave 56.56%. That control can differ from 50% in a finite sample. We use matched starts to estimate the effect of replacing Champion’s decisions.

| Controller on turn three | Score against Champion, 95% interval | Primary minus controller, percentage points | First moves differing from Champion / 75 |
| --- | ---: | ---: | ---: |
| Joint with replay | 38.44% [31.41%, 45.94%] | — | 75 |
| Joint without replay | 39.06% [32.19%, 45.94%] | −0.625 [−6.562, +5.156] | 75 |
| Readout only | 36.09% [29.38%, 42.97%] | +2.344 [−3.125, +7.812] | 74 |
| One Qwen move | 51.25% [42.66%, 59.84%] | −12.812 [−20.938, −5.000] | 75 |
| Legal cells only | 34.84% [27.50%, 42.50%] | +3.594 [−5.156, +12.500] | 72 |
| Stochastic Champion | 56.56% [48.75%, 64.38%] | −18.125 [−28.438, −7.812] | 0 |
| Greedy Champion | 55.47% [48.12%, 62.81%] | −17.031 [−25.781, −7.812] | 8 |

One Qwen move scored **51.25%**. Giving Qwen the next two moves as well changed score by **−12.812 [−20.938, −5.000] points**. Those later decisions are made in positions reached through the model’s own choices. This comparison mixes decision depth, which pieces are active and which positions are reached. It cannot isolate a single cause.

The median probability assigned to the winning logit was 90.77% with replay, 99.65% without replay and 98.99% for readout-only training. The replay model gave its top choice over 99% of the probability on 47 decisions. These values measure how sharply the policy prefers an action. They cannot tell us its chance of winning.

## What did the model see?

The primary model selected the pale terrain fill on 220 of 225 decisions. That fill represented 2,954 of 4,423 legal choices across those decisions. This pooled availability is descriptive. Different boards offer different numbers of legal actions.

| First action on identical positions | Pale fill / 75 | Occupied rival cell / 50 opportunities |
| --- | ---: | ---: |
| Stochastic Champion | 31 | 17 |
| Joint with replay | 74 | 0 |
| Joint without replay | 75 | 0 |
| Readout only | 63 | 0 |
| Legal cells only | 54 | 2 |

The legal-only control changed 63 first moves relative to the same model with the full picture. The table describes the original board underneath the mask. The mask omits both background and rival pieces.

**Exploratory palette check.** After seeing the concentration on pale cells we exchanged just the pale and green terrain fills. We kept the prompt, game state, active marker, player weights, legal moves and all other pixels fixed. The first choice changed on 58 of 75 boards. Of the 59 boards offering both fills, the model chose pale on 58 before and 40 after the exchange. It followed the pale fill onto a previously green cell on 39 boards. This tests sensitivity to appearance. A changed color can also signal different terrain to the model, and this observation alone cannot explain the score deficit.

## Did the model learn the action values?

On 77 positions we simulated all 1,515 legal actions, 6,060 fitting games and 3,030 reserved games. An oracle that chose uniformly among moves tied for highest fitting score gained +26.640 points over uniform play on those same games and +10.051 on fresh draws. This is a check of the labels on familiar positions, using the same Champion continuation policy. It is unavailable to the model at test time.

We also took the highest-scoring move of each checkpoint on the 64 positions used for updates. Below are mean gains in points over choosing uniformly among legal moves on each position. The initial model uses the same random readout before learning. This post hoc comparison uses the reserved games for diagnosis only.

| Model | Training draws | Fresh draws, same positions |
| --- | ---: | ---: |
| Initialization | −7.012 | −4.419 |
| Joint with replay | +5.098 | +3.785 |
| Joint without replay | +7.832 | +1.441 |
| Readout only | +6.074 | +6.519 |

## What did replay preserve?

| Earlier campaign | With replay, immediate → final | Without replay, immediate → final |
| --- | ---: | ---: |
| Schwerpunkt | 47.50% → 44.38% | 47.50% → 35.00% |
| Kleinkrieg | 35.00% → 34.38% | 43.12% → 46.25% |
| Nebel Vedettes | 33.75% → 31.25% | 31.25% → 33.75% |

Across the three earlier campaigns, scores changed by −2.083 [−9.375, +5.000] points with replay and −2.292 [−8.125, +2.917] without. The difference in changes was **+0.208 [−6.458, +6.667] points**. This run cannot distinguish the retention effect from zero. The much larger shortfall against Champion was present in both conditions.

## From the opening to the last move

The primary model made **334 decisions** over 4,637 legal options in eight games. It recorded **0 wins, 0 draws and 8 losses**. [Step through each observation](https://www.tylermalka.com/clausewitz-rl/learn.html#autonomy). Champion played only the opponent in these games. All eight losses ended with the capture of Qwen’s headquarters. The public image represents a visible headquarters with the same fill as any other depot. It does not identify that objective explicitly. Champion’s structured input includes dedicated headquarters channels. This difference and the distribution shift from training are both plausible contributors. Neither explanation has been isolated here.

| Campaign | First seat, score / moves | Second seat, score / moves |
| --- | ---: | ---: |
| Schwerpunkt | 0.0 / 41 | 0.0 / 36 |
| Kleinkrieg | 0.0 / 36 | 0.0 / 38 |
| Nebel Vedettes | 0.0 / 44 | 0.0 / 28 |
| Kulminationspunkt | 0.0 / 56 | 0.0 / 55 |

## Next experiment

The one-move learner practiced on boards reached by Champion. Its simulated rewards assumed Champion would play afterward. The three-move test breaks that assumption twice. First compare the original image with a version that explicitly marks the public goal cells. Hold the training boards, update budget and opponent fixed. A separate test should collect positions reached by Qwen itself and estimate returns under both continuation policies. Measure how often the preferred action changes. Use fresh maps for both tests.

## Validation

The archive records the logits, legal sets, public input hashes, selected moves and complete continuations. We checked saved trajectories against the engine. Repeating the simulator runs with the original Champion checkpoint in a clean checkout reproduced the training games and paired evaluation. We also checked the mapping between pixels and token indices by changing individual cells on both seats. Each cell changed the expected block of four preprocessor patches. We ran fresh inference from the final weights for both seats on one held-out map per campaign for each of the three trained players.

## What Qwen sees

We rotate the view of the second seat by 180 degrees so both players see their own side at the bottom. The 384 × 384 map shows playable space, visible terrain, friendly pieces, visible opponents and the active piece. Green frames show the legal actions returned by the game. We use the same public observation renderer as the earlier study, with added frames and a change of orientation and size. The environment’s legal set can itself convey information under fog of war. There is no separate input with Champion scores, private game state or map seed. The image omits many details that Champion’s structured input includes, such as health, morale and unit types.

Qwen3.5-4B processes the campaign and turn text followed by the image. Each cell covers four 16 × 16 patches, merged into one visual token. The decoder produces a 2,560-dimensional vector at each token. Because the decoder is causal, the earlier image tokens have less preceding context than the later ones. The vision encoder can mix information across the board before that step.

For each legal action we take the corresponding cell vector, divide by its root mean square with a small stabilizer, and apply the same trainable linear readout. The active piece’s cell represents holding. Its current location cannot also be a legal move target. Masking restricts the softmax to the complete legal set and the largest logit wins at test time. This is a new spatial output layer on Qwen. It uses neither a text parser nor a Champion shortlist.

## Training and continual learning

We generated one map for every campaign and site using a fresh seed, playing each seat separately. Unguided stochastic Champion plays both sides until the controlled side’s third turn. Rotating the intervention across the next three positions gives examples for each decision index. On each eligible position we forced every legal action, followed by stochastic Champion for both sides. We matched initial random streams across actions. Four trials per move supply the reward, with two additional streams reserved for an independent audit. Win, draw and loss earn 1, ½ and 0.

For legal actions i with probabilities pᵢ and fitting returns Qᵢ, maximize

```text
V = sumᵢ pᵢ Qᵢ
J = V − 0.03 × KL(p || uniform over legal actions)
∂V/∂logitᵢ = pᵢ (Qᵢ − V)
```

The reward derivative uses a relative advantage for each move. The optimizer also differentiates the KL term. No gradients pass through the simulator. This is a full-feedback policy gradient for one move under a fixed continuation policy. Later in the test, Qwen can make several moves in sequence. It has never optimized the joint return of those decisions as a sequence.

The visual encoder and original language weights stay frozen. We start from the earlier crossing projector and rank-4 LoRA in the last two language layers. Adam retains its state across campaigns. We clip each parameter group to norm 1 separately and keep float32 master copies. The projector and LoRA use a learning rate of 0.000003 and the shared readout uses 0.001. The frozen-backbone control uses the same initial readout and trains only those 2,560 values.

Of 80 fitting starts, 77 reached the designated decision. Of these, 64 had some variation in fitting returns, with 17, 18, 13 and 16 in campaign order. Each learner uses 42 updates with two positions each. Extra slots revisit earlier positions uniformly or repeat current examples in the no-replay comparison. Replay revisits 13 earlier positions counting repeats. The two joint runs produced an identical first-stage checkpoint before any earlier campaign was available.

## How we score the players

The [protocol](protocol.md) fixes a 40-map test with both seats and one new map in each campaign and site combination. Every condition starts from the same recorded Champion prefix. Five starts ended before turn three and count once for each condition. For the other 75, policies may act for up to three consecutive friendly decisions, observing the new board after each action. If a game ends during the intervention it counts once. Otherwise we average four stochastic continuations after handing both sides back to Champion. We align the game randomness by decision index during the intervention and by trial afterward. Players can reach different boards even when their random streams start identically.

The one-move condition uses the primary choice followed by Champion during the remaining window. Greedy Champion takes its own highest-scoring legal action throughout the window. The image check removes the terrain, board shape and all pieces except the active marker, retaining the legal frames. A score change under this intervention can reflect unfamiliar inputs as well as lost information.

We use paired percentile intervals with 20,000 draws of whole maps within campaign, keeping both seats together. Intervals reflect variation across the sampled maps conditional on one training seed and order. They cannot capture how other training runs would vary. The fixed per-site panel has little replication. We require both an interval above 50% against the opponent and a positive paired lower bound versus letting Champion control all moves before claiming an edge over Champion. Other comparisons are exploratory.

For retention, score each of the first three campaigns immediately after learning it and again with the final weights. Compare the two changes on the same maps. The last campaign has no subsequent updates. The separate eight-game exhibition gives Qwen all friendly decisions, with no fallback, on four different maps. It demonstrates autonomous play and gives only a small descriptive sample of performance.

## Reproduce the study

The [archive](../data/direct.zip) includes the action sets, trajectories, training schedule and metrics, per-action logits and checkpoint hashes. The local model weights stay outside Git. The development dependencies suffice to verify the archived decisions, replay the games, rebuild the summary, and regenerate the course data. CPU verification checks what follows from the recorded logits. Recomputing them requires the model and checkpoints.

```bash
set -e
work=$(mktemp -d)
py=.venv/bin/python
unzip -q research/data/direct.zip -d "$work"
"$py" -m research.direct.games --root "$work/direct" --mode verify
"$py" -m research.direct.arena all --root "$work/direct" --mode verify
"$py" -m research.direct.analysis --root "$work/direct" --verify
"$py" -m research.direct.plot --root "$work/direct" --output "$work/direct.png"
"$py" -m research.direct.publish --root "$work/direct" --output "$work/learn.html"
cmp docs/learn.html "$work/learn.html"
```

For a fresh experiment use the [Champion checkpoint and Qwen setup](../qwenrl/results.md#reproduction) on Apple Silicon, starting with an empty results directory. Reusing the fitting and game logs with `--mode resimulate` rechecks the CPU actors from scratch. After training, `play verify` checks the saved model predictions and autonomous exhibition directly.

```bash
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
"$py" -m research.direct.games
"$py" -m research.direct.arena controls
"$py" -m research.direct.learn
"$py" -m research.direct.play score
"$py" -m research.direct.arena players
"$py" -m research.direct.play probe
"$py" -m research.direct.diagnose
"$py" -m research.direct.analysis
"$py" -m research.direct.play play --campaign schwerpunkt --site austerlitz --seed 190000000 --side 0
"$py" -m pytest -q tests/test_direct.py tests/test_learning.py
```

The last game command plays a new full match against stochastic Champion. Choose `--arm sequential` or `--arm readout` for either comparison. No deployed Arena player was replaced.
