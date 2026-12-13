# Does replay preserve mid-game decisions?

[Inspect the decisions](https://www.tylermalka.com/clausewitz-rl/midgame.html) · [Protocol](protocol.md) · [Data, policy weights and game logs](../data/midgame.zip)

**Remembering 48 maps made decisions more stable. The gain in retained score remains uncertain.** Across four campaigns, a visual player trained without memory changed 48.59% of its earlier choices. Replaying rewards and anchoring the learner’s predictions with a KL penalty brought that down to 37.42%. The estimated advantage in retained score was +0.32 percentage points (95% interval −0.41 to +1.05).

The replay + KL player scored **51.88% against stochastic Champion** (49.85% to 53.88%). A player given only campaign and seat scored 52.71%. This test found no reliable gameplay advantage for the visual player over Champion, either fixed choice or the no-image control.

[![Game score, retention and decision changes across four campaigns](../data/midgame.png)](https://www.tylermalka.com/clausewitz-rl/midgame.html)

## What the player learns

In the [opening study](../selector/results.md), giving stochastic Champion PPO the same center order throughout each game beat the image-only selector on a fresh panel. Here we let a player start with that order and reconsider after two turns. The only alternative is to remove guidance and choose Champion’s highest-probability legal move at each step. The opponent plays stochastic Champion throughout. This is one learned decision per game. The executor, Qwen3.5-4B and the earlier visual detector stay frozen.

For every eligible position, we play both choices to the end under four independent training draws or two test draws. Each pair shares the exact prefix and initial random streams. Different moves can change subsequent draws. A win earns 1, a draw ½ and a loss 0. The model predicts the average paired advantage of switching to greedy play. A predicted gain above 2.5 percentage points triggers a switch. A game ending before the decision contributes its actual score once to every policy. It supplies no training target or image.

The visual learners use the [opening study’s features](../selector/features.py), including compressed spatial Qwen embeddings, marker scores, campaign and seat. A 32-unit tanh network learns the advantage by squared error. We run 128 Adam updates per campaign, carrying the weights and resetting the optimizer. Each stage has the same number of updates across the sequential methods. The joint reference gets 128 steps per campaign seen so far.

* **No memory** continues learning on 48 current examples per update.
* **Reward replay** keeps up to 48 maps, both seats together, using the smallest independent random priorities seen so far. From the second campaign on, 16 of each batch’s 48 examples come from this fixed budget.
* **Replay + KL** adds a penalty when the current prediction on a remembered example departs from the prediction stored when that map entered memory. Both predictions become Bernoulli probabilities via a sigmoid with temperature 0.1. The loss adds 0.02 times the mean KL divergence from stored to current probabilities on replay slots. We never update the teacher value of a surviving entry. This penalty operates on the decision model.
* **Replay + KL without images** has the same memory rule and only gets campaign, seat and a constant.
* **Joint reference** refits from scratch on all campaigns so far. It requires access to all earlier examples.

## Retention and play

The primary retention comparison did not clear zero. The player with memory also started 0.42 points lower on the earlier campaigns at acquisition. Its smaller changes in behavior did not yield higher final scores than sequential training in forward order.

The clearest difference was in the actions. Replay + KL reduced the fraction of earlier decisions that changed by 11.18 points versus no memory and by 1.90 points versus replay alone. In a descriptive breakdown after scoring, 1,700 of the forward learner’s earlier decisions changed across the five training seeds. **1,174 changes left the two-draw average unchanged**, 272 improved it and 254 made it worse. These counts share positions across seeds. Equal observed averages do not prove that the actions have the same underlying value.

Keeping center guidance scored 51.60% (49.53% to 53.67%). Always switching on turn three scored 51.97% (49.88% to 54.08%). The image-free comparison narrowly beat the full player by 0.83 points (0.01 to 1.67) in forward order. Matching the right image to its own game yielded a small, uncertain advantage over within-site swaps. This combination is consistent with a model fitting visual detail that has little predictive value for the decision.

We report five independently trained policies per method using seeds 41–45. Each is scored separately before averaging. The four methods with images share the same first checkpoint within each order and seed. Acquisition is the average score when first learning each of the first three campaigns in that order. Retention is the average score change on those campaigns between acquisition and the end. Decision changes count the share of eligible positions where the same learner picked a different option at the end. The switch rate covers all eligible campaigns at the final checkpoint.

The forward order is Schwerpunkt, Kleinkrieg, Nebel Vedettes and Kulminationspunkt. Reversing the order also changes which three campaigns enter retention. Negative values under “Choices changed” in the contrasts mean more stable choices. Positive retention and game-score differences favor replay + KL.

### Forward order

| Method | Final game score | Acquisition | Retention, points | Choices changed | Switched at final stage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replay + KL | 51.88% (49.85% to 53.88%) | 50.72% | +0.22 (−0.63 to +1.05) | 37.42% (35.45% to 39.39%) | 43.48% |
| Reward replay | 51.69% (49.66% to 53.71%) | 50.79% | −0.02 (−0.88 to +0.83) | 39.31% (37.29% to 41.35%) | 39.17% |
| No memory | 51.95% (49.95% to 53.95%) | 51.14% | −0.10 (−1.23 to +1.04) | 48.59% (46.21% to 51.01%) | 49.83% |
| Replay + KL without images | 52.71% (50.70% to 54.74%) | 52.34% | −0.04 (−0.28 to +0.21) | 6.84% (6.75% to 6.94%) | 30.87% |
| Joint reference | 51.70% (49.66% to 53.73%) | 50.81% | +0.25 (−0.52 to +1.00) | 27.13% (25.11% to 29.10%) | 45.86% |

| Replay + KL minus comparator, points | Retention | Choices changed | Final game score |
| --- | ---: | ---: | ---: |
| Reward replay | +0.24 (−0.07 to +0.54) | −1.90 (−2.81 to −1.01) | +0.19 (−0.04 to +0.41) |
| No memory | +0.32 (−0.41 to +1.05) | −11.18 (−13.15 to −9.19) | −0.07 (−0.60 to +0.46) |
| Replay + KL without images | +0.26 (−0.65 to +1.16) | +30.57 (+28.62 to +32.54) | −0.83 (−1.67 to −0.01) |
| Joint reference | −0.03 (−0.78 to +0.69) | +10.29 (+8.28 to +12.30) | +0.18 (−0.38 to +0.73) |
| Keep center | — | — | +0.28 (−0.70 to +1.24) |
| Always switch | — | — | −0.09 (−1.19 to +1.02) |
| Other boards from the same cell | — | — | +0.17 (−0.43 to +0.77) |

### Reverse order

| Method | Final game score | Acquisition | Retention, points | Choices changed | Switched at final stage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replay + KL | 51.34% (49.32% to 53.36%) | 52.06% | −1.06 (−1.83 to −0.32) | 34.73% (32.80% to 36.64%) | 42.99% |
| Reward replay | 51.43% (49.41% to 53.44%) | 52.14% | −1.12 (−1.92 to −0.34) | 36.36% (34.45% to 38.26%) | 41.17% |
| No memory | 51.34% (49.27% to 53.39%) | 52.27% | −1.56 (−2.72 to −0.41) | 47.37% (44.70% to 50.02%) | 43.38% |
| Replay + KL without images | 52.41% (50.40% to 54.44%) | 52.45% | −0.07 (−1.12 to +0.98) | 43.45% (43.34% to 43.57%) | 31.83% |
| Joint reference | 51.58% (49.53% to 53.61%) | 52.01% | −0.75 (−1.49 to −0.02) | 29.82% (27.91% to 31.72%) | 46.68% |

| Replay + KL minus comparator, points | Retention | Choices changed | Final game score |
| --- | ---: | ---: | ---: |
| Reward replay | +0.06 (−0.16 to +0.30) | −1.63 (−2.43 to −0.85) | −0.09 (−0.24 to +0.07) |
| No memory | +0.50 (−0.35 to +1.37) | −12.64 (−15.04 to −10.29) | +0.01 (−0.55 to +0.57) |
| Replay + KL without images | −0.99 (−2.18 to +0.18) | −8.72 (−10.65 to −6.82) | −1.07 (−1.86 to −0.30) |
| Joint reference | −0.31 (−0.91 to +0.29) | +4.91 (+3.10 to +6.68) | −0.24 (−0.71 to +0.25) |
| Keep center | — | — | −0.26 (−1.23 to +0.69) |
| Always switch | — | — | −0.63 (−1.79 to +0.54) |
| Other boards from the same cell | — | — | −0.71 (−1.25 to −0.11) |


## Does campaign order explain the result?

After examining forward and reverse results, we [retrained the three visual methods](orders.py) with unchanged settings in every possible order. The [24-order results](orders.json) reproduce the original two orders. Each comparison below uses the same order for both learners and weights each curriculum equally.

| Replay + KL minus comparator | Orders with fewer flips | Mean change in flip rate | Orders with better retention | Mean retention difference | Mean final score difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| No memory | 24/24 | −11.34 points | 19/24 | +0.33 points | +0.20 points |
| Reward replay | 24/24 | −1.51 points | 13/24 | +0.02 points | +0.01 points |

In every order, replay + KL changed fewer earlier choices than either comparator. The reduction relative to no memory ranged from 6.82 to 15.49 points. The added KL penalty gave little average score advantage over reward replay. All orders reuse the same maps and seeds. They show sensitivity to curriculum order and cannot be counted as 24 independent replications. In the [viewer](https://www.tylermalka.com/clausewitz-rl/midgame.html#orders), choose which campaign comes last and inspect all six ways to arrange the others.

## How noisy is the reward?

On the 757 eligible training positions, switching whenever the first two draws favored it appeared to gain 8.49 points over center. On the other two draws this shrank to 0.96 points. On the 1,212 eligible test positions the corresponding gain fell from 9.65 to 0.54 points. Only 102 test positions had a strict winner on both draws. The preferred action reversed on 44 of those 102.

This diagnostic lets the first half of the draws choose which option to take, breaking ties in favor of center guidance, and scores the choice again on the second half. The policy itself never sees these evaluation outcomes. For the image control we keep campaign, site and seat fixed, average over all other eligible images and keep the original choice if no alternative exists. Early endings stay fixed.

## Evidence and limits

All 400 training and 640 test maps entered the experiment in both seats. We counted 43 early training endings and 68 early test endings. We verified all 11,015 recorded endings through the simulator, including 10,904 continuations and 111 early games. The live Qwen player matched the saved prefix, choice and selected continuations on the first map in each campaign and site, both seats. The 80 sampled games included 76 decisions and four early endings, for 156 ending checks.

The primary comparison is forward retention for replay + KL versus no memory. Intervals use 20,000 percentile bootstrap draws within each campaign and site, grouping all draws, choices and seats by map. Image donors and eligible denominators are recomputed per resample. We added intervals on decision changes during collection, before inspecting test performance. Uncertainty is conditional on this training set and these five seeds. Additional comparisons are descriptive. The study concerns these four campaigns, ten sites, frozen encoders and one stochastic opponent.

The next test should separate remembering a decision from remembering a useful decision. Spend an equal rollout budget on uniform replay and on revisiting positions where an independent set of draws can resolve a large predicted advantage. Keep selection inside training, retain a uniform sample alongside the prioritized cases and compare old-campaign score on new maps.

## Reproduction

Keep the tracked [order sweep](orders.json) beside the code to rebuild the viewer. The [archive](../data/midgame.zip) contains simulator traces, visual features, hashes, all 200 decision checkpoints and the summary. Run these commands from a checkout with development dependencies. CPU replay checks moves and outcomes. Analysis uses the saved policy weights. The training command refits and checks the lock in the original CPU environment (PyTorch 2.15.0, NumPy 2.5.5). Optimizer behavior can vary by platform and version.

```bash
set -e
work=$(mktemp -d)
py=.venv/bin/python
unzip -q research/data/midgame.zip -d "$work"
for split in train test; do
    "$py" -m research.midgame.games "$split" --root "$work/midgame" --mode verify
done
"$py" -m research.midgame.analysis --root "$work/midgame" --verify
"$py" -m research.midgame.plot --root "$work/midgame" --output "$work/plot.png"
"$py" -m research.midgame.publish --root "$work/midgame" --output "$work/page.html"
cmp docs/midgame.html "$work/page.html"
"$py" -m research.midgame.learn --root "$work/midgame"
"$py" -m research.midgame.orders --root "$work/midgame" --verify
```

To collect fresh games, use the [original Champion and Qwen setup](../intervention/results.md#reproduction) and [visual detector](../relearn/results.md#reproduce-or-use-the-controller) in a checkout with an empty `results/midgame` directory. Keep the Metal jobs sequential. Use `--mode resimulate` on archived games to regenerate the original actors’ moves. The [live player](play.py) defaults to the final replay + KL checkpoint, forward order, seed 41. Arena defaults are unchanged.

```bash
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
"$py" -m research.midgame.games train
"$py" -m research.midgame.features train
"$py" -m research.midgame.learn
"$py" -m research.midgame.games test
"$py" -m research.midgame.features test
"$py" -m research.midgame.analysis
"$py" -m research.midgame.orders --output results/midgame/orders.json
"$py" -m research.midgame.play --verify sample
"$py" -m research.midgame.play --stage 4 --seed 90000000
"$py" -m pytest -q tests/test_midgame.py
```
