# One word exposed seven mistakes in a vision model

**Changing one word exposed a loss of skill that our progress checks missed.** After we taught Qwen3.5-4B to find a ring, it made seven errors on 128 fresh crossing questions. Each time, swapping “right” for “left” in the choices restored the correct answer. Rehearsing four old examples preserved all 128 answers while the model learned the new task. The estimated game-score advantage over sequential training was only +0.38 percentage points (95% interval −0.01 to +0.79).

![Each checkpoint’s performance across the matched prompts and a board where the answer changed](../data/forgetting.png)

[Try the same questions](https://www.tylermalka.com/clausewitz-rl/intervention.html#questions) · [Jump to projector training](#4-does-learning-a-new-visual-skill-erase-an-old-one) · [Protocol and amendments](protocol.md) · [Reproducible data](../data/intervention.zip) · [Previous study](../decisions/results.md)

The study began with a different question. Could a player learn when to change an order simply by looking at a board? That experiment exposed two problems with evaluating continual learning from game outcomes alone. Simulations can reward the luck of the draw, and a policy can appear to remember everything because it always makes the same choice.

**A five-point advantage almost disappeared when we changed the random seeds.** On each board we chose an action using eight simulator draws. Scoring that action on the same draws suggested a gain of 5.18 percentage points over a fixed choice. Repeating it on an independent eight gave +0.44 points (95% interval −1.46 to +2.44). This is a diagnostic of action selection with noisy rewards. The trained vision policy itself gained exactly zero because it made the same choice on every test board.

## 1. How much can one intervention change?

The previous agent read every marked crossing correctly but struggled to convert those decisions into wins. We moved the choice to the first friendly move on turn four. Champion, a frozen PPO policy, played until that point following the earlier center order. We then cloned the game state. Every continuation either released Champion from guidance, kept the current order, or switched to the default order. The last two use different game rules for biasing Champion's action probabilities. Both specify the center. The decision persisted to game end.

We collected 128 training and 64 test positions across four campaigns, four map sites and both seats. Every option on a board received the same initial simulator, player and opponent random streams for that draw. Different actions can cause later randomness to diverge. All opponents were TacticalBot with noise 0.10. The 6,144 continuations consist of 128 × 8 × 3 training branches and 64 × 16 × 3 test branches. For each policy on a test board we averaged 16 win scores, counting draws as half. The model has no access to test rewards when it chooses.

| At least two of three branches differed in… | Training draws | Test draws |
| --- | ---: | ---: |
| Next individual move | 13.96% | 9.86% |
| Sequence of moves during this friendly turn | 54.98% | 59.96% |
| Final score | 18.65% | 21.09% |

An order often changed play later in the turn. On 23 of 64 held-out boards all three branches produced identical scores on every paired draw. One changed outcome is also insufficient to show that a choice is better in expectation.

**Survival matters.** The study is conditional on reaching turn four. We discarded no eligible positions for their reward or difficulty. We replaced 81 earlier endings in the training stream and 40 in the test stream, including 65 and 31 respectively at Waterloo. We kept the excluded seeds. These results do not estimate start-to-finish win rates across the full map generator.

## 2. How large is the bias from using the same draws twice?

For each test board, take the highest scoring action on the first eight draws, breaking ties in the order defer, keep, switch. Evaluate it on those eight and the other eight. Reverse the halves and average within each board. The fixed comparator was selected once by averaging the training scores. This analysis deliberately gives the selector access to simulation outcomes. It asks how informative they are about future outcomes on the **same position**.

| Scoring procedure | Mean score | Difference from fixed | Paired 95% interval for difference |
| --- | ---: | ---: | ---: |
| Fixed switch | 41.16% | — | — |
| Reuse the selection draws | 46.34% | +5.18 pp | +3.42 to +7.13 |
| Score the other half | 41.60% | +0.44 pp | −1.46 to +2.44 |

The estimated inflation was **4.74 points** (+2.93 to +6.64). The two halves selected the same action on 41/64 boards, including ties. The comparison says how much this selector overestimated its performance. It puts no ceiling on what a stronger policy could do.

In an exploratory sensitivity check, we enumerated every subset of one to eight draws out of 16 and used the complement for evaluation. We split credit equally among tied actions. The apparent gain fell from +9.81 to +5.42 points. The independent estimate ranged from −0.19 to +0.10. The [interactive curve](https://www.tylermalka.com/clausewitz-rl/intervention.html#budget) shows the intermediate budgets. Overlapping selections were averaged within each board, never counted as independent samples.

## 3. Learning a decision from the board

Qwen3.5-4B sees a 12×12 schematic showing public obstacles, visible terrain, its own pieces and visible rivals. A ring marks the active piece. We subtract its response to a gray image with identical text from the last-token hidden state, apply a signed square root and normalize the vector. The 2,560 visual features join the public campaign, site and seat indicators plus an intercept. This residual can still contain interactions between text and vision. We keep the visual projector from the [opening study](../roadmap/results.md) fixed during this experiment.

The learner is a three-action linear softmax head. It maximizes the exact expected score under the **sampled** action values plus an entropy bonus of 0.02. It can use full feedback because we simulated all three options. This is a one-decision contextual bandit with a learned policy on a frozen vision-language model. It does not train Qwen to generate free-form orders. The default training sequence uses four 64-update blocks. Replay replaces two of eight examples per minibatch with uniform draws from four stored boards per completed campaign, at most twelve earlier boards used at once. All controls use equal update counts. The mixed reference has access to all training data from the start.

**Primary result.** The replay policy switched on every board for all five training seeds. Its score equaled the fixed rule's 41.16% (33.06 to 49.12). Swapping the images within campaign, site and seat changed none of its decisions. The two comparisons specified in the [local protocol](protocol.md) both yielded differences of zero, so neither criterion passed. These degenerate differences reflect identical decisions on this panel. They do not establish population equivalence.

| Rule | Test score | Score change on earlier campaigns |
| --- | ---: | ---: |
| Unguided Champion from turn four | 40.92% | — |
| Keep current guidance | 40.63% | — |
| Switch to default | 41.16% | — |
| Sequential, no replay | 41.16% | +0.42 pp |
| Bounded replay | 41.16% | +0.10 pp |
| All earlier boards available | 41.16% | 0.00 pp |
| Mixed from start | 41.16% | — |
| Bounded replay on original Qwen features | 41.16% | +0.10 pp |
| Bounded replay on public context only | 41.16% | +0.05 pp |

Earlier-campaign change compares the final score on each of the first three campaigns with its score immediately after learning it. With reversed training order, replay scored 41.12% (seed range 40.97–41.16%) and earlier-campaign change averaged −0.18 points. Removing image features at evaluation gave 41.08% in forward order. Near-zero forgetting is easy to obtain from a constant decision. The archive contains stage matrices and individual seed results.

The fixed order scored 57.57% in training and 41.16% in testing. Much of this shift was shared by all actions. For example, in Kleinkrieg the training and test scores for switching were 67.77% and 29.88%. With few positions per campaign, direct comparisons use paired differences on the same test boards. We averaged seeds first and bootstrapped the eight matched site-and-seat groups within each campaign 20,000 times. The intervals describe uncertainty over test positions for these fitted policies. They omit variability from drawing an entirely new training stream.

### Could a more responsive policy do better?

After seeing the constant decisions, we fitted ridge regressions for the three reward differences from each board's mean. Four-fold validation on the training boards chose the strongest regularization tested for all feature sets. The resulting projector policy scored 40.97% and never changed choice when images were swapped. At the weakest penalty, 0.001, swapping images changed 46.88% of decisions. The matched score exceeded fixed by 0.15 points (−1.51 to +1.95) and was 0.54 points below the swapped score. The complete grid is in the archive. This reused-panel comparison is exploratory.

## 4. Does learning a new visual skill erase an old one?

The midgame policy could repeat one answer indefinitely. To force the model to read the image, we took boards with a friendly piece in each half. We rendered each board twice, moving only the gold ring from one piece to another. We checked the two changed cells in every image pair. The correct answer flips. A policy that ignores the ring can score 50% by guessing the same half twice, but it can never get both members of a pair right. The marker is synthetic and has no effect on game play.

We started from the same trained Qwen3.5-4B projector in all three runs. We updated the six BF16 tensors that merge visual tokens into the language model. We froze the rest of the network. Each step used one image pair, a reward of one for the correct choice, and a penalty of 0.10 times the exact two-option KL divergence to the starting projector on those same inputs. We used Adam at 0.00001 and clipped the global gradient norm at one. Every image was scored with both answer orders. We subtract the two A-versus-B log odds and divide by two before computing the choice and its probability.

The old task uses the 32 crossing pairs from the previous study. Half have controlled layouts and half use ordinary map generation. The new task uses eight held-out ring pairs per campaign. Each row scores 64 images per task. “Both” counts pairs with two correct answers. Probability is the mean probability given to the correct option.

| Training | Ring correct | Both | Probability | Crossing correct | Both | Probability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting projector | 51/64 | 19/32 | 80.47% | 64/64 | 32/32 | >99.99% |
| 16 new pairs | 57/64 | 25/32 | 88.67% | 57/64 | 26/32 | 87.49% |
| 12 new + 4 replay | 56/64 | 24/32 | 88.07% | 64/64 | 32/32 | 99.83% |
| 12 new pairs | 60/64 | 28/32 | 93.64% | 57/64 | 25/32 | 84.64% |

Replay used the first three new pairs per campaign and one earlier crossing pair per campaign, taken from the original training stream. The shorter run saw those same twelve new pairs in the same order. This separates reducing exposure to the new task from adding rehearsal steps. It still leaves the number of optimizer updates different between replay and the shorter run.

**Rehearsal preserved all 64 crossing answers and gained five ring answers.** Its crossing advantage over 16 new pairs was +10.94 points (+3.13 to +18.75). Its advantage over the shorter run was also +10.94 (+4.69 to +18.75). Simply omitting four new examples failed to preserve the old skill in this run. The two runs without rehearsal missed five of the same questions.

The shorter run had the highest ring accuracy on this panel. Replay scored −1.56 points relative to the full run (−7.81 to +4.69) and −6.25 relative to the shorter one (−14.06 to 0.00). Ring accuracy improved by +7.81 points (+3.13 to +14.06) over the starting projector with replay. The gain in fully correct ring pairs, from 19 to 24, shows that the model could respond to both placements on more boards.

All these intervals use whole pairs within campaign for rings and within campaign and generator for crossings. Each training condition ran once. The five optimizer seeds used for the frozen policy heads do **not** apply to the projector. These intervals describe the evaluated checkpoints and say nothing about variation across training orders.

### What the intermediate probe missed

The sequential model got every intermediate crossing probe right. It finished with seven wrong answers on the full panel. The reason is in the ordering of the evaluation file. Taking every fourth pair picked **only bottom starts with the left flank offered**. All seven errors were in the bottom-start, right-flank group. A perfect probe score was compatible with getting just 9/16 right in one group. The saved stage data do not show when those seven errors first appeared.

## 5. Does the same failure recur when we change only the question?

We identified that grouping after looking at the first sequential run. We then specified a separate check using 16 new world families. Every family contributes a center layout and a split layout, each viewed from both starting sides. On the same pixels, we ask about the center versus the left third, then the center versus the right third. Either flank is valid on a split layout. Only the center is valid on a center layout. The correct option index stays fixed. Starting side changes both pixels and text, so the start-side effect alone cannot be ascribed to language.

| Training | Bottom / left | Bottom / right | Top / left | Top / right | Crossings | Extra rings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting projector | 32 | 32 | 32 | 32 | 128/128 | 44/48 |
| 16 new pairs | 32 | 26 | 32 | 31 | 121/128 | 45/48 |
| 12 new + 4 replay | 32 | 32 | 32 | 32 | 128/128 | 46/48 |
| 12 new pairs | 32 | 20 | 32 | 32 | 116/128 | 46/48 |

**The predicted concentration of errors repeated.** After 16 new pairs, bottom/right accuracy fell 18.75 points versus 1.04 elsewhere. The difference was +17.71 points (95% interval +6.25 to +30.21), meeting the criterion specified in the [follow-up protocol](https://github.com/EviLore/clausewitz-rl/blob/96538cb8dea68d4db982882f30f83f71590dd44a/research/intervention/protocol.md). We resampled the four families within each campaign, keeping all eight answers from each family together. Replay gained 5.47 points (+3.13 to +8.59) over the full run on crossings and 9.38 (+7.03 to +11.72) over the shorter run. There are only 16 independent world families and a single curriculum.

Every sequential error here came on a center opening with the right option offered. For example, on world 131000 from the bottom, the probability assigned to the correct answer changed from 99.9% with “left” to 9.0% with “right”. These numbers describe the model’s two-option probability. We have no calibration guarantee. The effect is conditional on the prompt. The correct left-prompt answer shows the model could still identify the opening on that image. These data cannot identify the internal mechanism.

The extra ring check used both marker placements on 24 other boards. The baseline was already strong there. The difference between replay and 16 new pairs was one answer (+2.08 points, −4.17 to +8.33). Replay and the shorter control tied. We cannot reliably rank new-skill acquisition from these data.

### A check on cheap monitoring

How likely was an eight-pair check to flag the problem? We picked one pair from each campaign and generator combination, giving 16 answers per check. On the fresh 128-answer panel the first pair in each group caught zero of the seven sequential errors. A rotation that covered all four prompt groups also caught zero. Choosing the pair with the weakest correct log odds at baseline caught one. The last approach requires scoring the entire starting panel. It also biases the sample toward potentially difficult cases.

With uniform random sampling in each group the expected number caught was 0.875, with a **38.47% chance of missing every error**. We computed that probability exactly by multiplying the fractions of unaffected pairs in the eight groups. The same three monitors caught 0, 1 and 1 of the 12 errors in the shorter run. These examples show why a small spot check can miss a narrow failure even when it covers the right prompts. A practical fix is to test both versions of each question on the same image and keep complete end-of-stage checks.

## 6. Do forgotten answers cost games?

On these same new crossing worlds we held the [previous decision rule](../decisions/results.md) fixed. A center prediction invokes the default order and a flank prediction invokes the named flank. Champion receives the selected order throughout the game. We simulated the default, left and right orders on 32 paired streams for each of 16 families × two layouts × two sides. The two questions share the default branch. These 6,144 games are separate from the 6,144 midgame continuations. This comparison tests one way of using the projector. Another executor, opponent or rule could value the same decisions differently.

| Rule | Overall score | Bottom / right |
| --- | ---: | ---: |
| Always use default | 65.45% | 65.72% |
| Starting projector | 65.04% | 65.58% |
| 16 new pairs | 64.66% | 63.96% |
| 12 new + 4 replay | 65.04% | 65.58% |
| 12 new pairs | 64.62% | 63.92% |

The overall replay advantage over 16 new pairs was **+0.38 points (−0.01 to +0.79)**. The narrower bottom/right comparison favored replay by +1.61 points (+0.10 to +3.27). That is a secondary comparison. Across the full panel, replay’s advantages over the shorter run and fixed default were +0.42 (−0.37 to +1.15) and −0.42 (−2.14 to +1.22) respectively. The starting and replay checkpoints produced identical choices, hence identical game scores. All intervals use the same family bootstrap as the crossing scores. A measurable benefit for perception has yet to establish stronger overall play.

## Interpretation and next steps

First, repeat the three projector conditions on independently sampled training streams in several campaign orders. Compare uniform rehearsal with memory balanced across starting sides and prompt variants. Keep the number of examples, optimizer steps and KL coefficient matched. Measure the worst prompt group as well as the average on fresh worlds. The existing four stored examples all use bottom starts, so this study cannot isolate the effect of memory composition.

For gameplay, require an action choice that repeatedly changes expected return on independent simulations before investing in larger policies. Train on one set of games, estimate the action advantage on a second set, and reserve new worlds and opponents for the final comparison. The strongest evidence here concerns conditional forgetting and the limits of inexpensive evaluations.

The distinction between deciding and deferring draws on [Mozannar and Sontag’s work on learning to defer](https://proceedings.mlr.press/v119/mozannar20b.html). The simulator supplies all three potential outcomes here. The split-draw check explores the maximization bias discussed in [Double Q-learning](https://proceedings.neurips.cc/paper_files/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html) in a single decision with terminal rewards. The frozen readout and small rehearsal buffer are related to [RanPAC](https://proceedings.neurips.cc/paper_files/paper/2023/hash/2793dc35e14003dd367684d93d236847-Abstract-Conference.html) and [continual learning with tiny episodic memories](https://arxiv.org/abs/1902.10486). We used a linear head with no random projection and updated the visual merger separately. This experiment makes no claim of introducing a new algorithm.

## Reproduction

From the repository root with development dependencies installed, verify the [portable archive](../data/intervention.zip) in a temporary directory. These checks fit the heads again from Qwen hidden states, regenerate the pixels and prompts, check recorded decisions against their option margins, and recompute the intervals, monitoring comparisons and game tables. The final commands rebuild the standalone page and figure. PNG compression can differ between Pillow versions.

```bash
set -e
py=.venv/bin/python
work=$(mktemp -d)
unzip -q research/data/intervention.zip -d "$work"
for module in analysis diagnostics retention confirm monitor transfer; do
    "$py" -m research.intervention."$module" --root "$work/intervention" --verify
done
"$py" -m research.intervention.publish --root "$work/intervention" --output "$work/article.html"
cmp "$work/article.html" docs/intervention.html
"$py" -m research.intervention.plot --root "$work/intervention" --output "$work/forgetting.png"
cmp "$work/forgetting.png" research/data/forgetting.png
```

The archive contains 262 JSON files and four NPZ files of visual and gray-image features. It includes recorded model outputs and no model weights. Neural inference requires the original weights. For a deterministic CPU replay of every simulator branch with the original Champion checkpoint at `results/checkpoints/champion_ppo_seed42.pt`, also run the following in that shell.

```bash
for module in games transfer; do
    "$py" -m research.intervention."$module" --root "$work/intervention" --replay --workers 2
done
```

For a fresh study use an empty output directory. The [opening study](../roadmap/results.md#reproduction) provides the starting projector at `results/roadmap/arms/merger/stage4.safetensors`. Use the [pinned local Qwen revision](../roadmap/matches.py) with the vision extras and run the MLX steps serially on Apple Silicon. Model and projector identities, software versions, training indices, per-stage scores, and final checkpoint hashes are in the archive. The separate confirmation and monitoring steps reproduce follow-ups originally motivated by the sequential run. Keep their timing in mind when interpreting the results.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
"$py" -m research.intervention.games --workers 2
"$py" -m research.intervention.vision --split train
"$py" -m research.intervention.learn
"$py" -m research.intervention.vision --split test
"$py" -m research.intervention.analysis
"$py" -m research.intervention.diagnostics
"$py" -m research.intervention.skills
"$py" -m research.intervention.retention
"$py" -m research.intervention.transfer --collect
"$py" -m research.intervention.confirm
"$py" -m research.intervention.monitor
"$py" -m research.intervention.transfer
"$py" -m pytest -q
```
