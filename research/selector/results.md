# Can a vision policy beat Champion?

[Explore every decision](https://www.tylermalka.com/clausewitz-rl/selector.html) · [Protocol](protocol.md) · [Replication plan](replication.md) · [Download the experiment](../data/selector.zip)

**A promising 53.09% score fell to 49.77% on fresh maps.** We trained visual decision policies on final game rewards from four campaigns. The original primary, which sees the board, campaign and seat, scored 51.91% against stochastic Champion PPO (659 wins, 610 losses, 11 draws). Its 95% interval included 50%. The image-only control scored higher, so we tested that frozen player again on 960 new maps. It won 947, lost 956 and drew 17. Neither visual policy showed a reliable edge in the replication.

The simplest useful benchmark came from training. Giving Champion the same center order every game scored 52.34% in the replication and beat the image-only player by 2.58 percentage points on paired maps. This experiment gives us a strong baseline for the next decision policy.

[![Head-to-head scores against Champion with paired map intervals](../data/selector.png)](https://www.tylermalka.com/clausewitz-rl/selector.html)

## What did we train?

Our [column-seven experiment](../relearn/results.md) made a marker easier to locate without improving game scores. Here we let the final game result teach the model what to do. At its first decision the player sees a 288 × 288 public board, its seat and the campaign. On the second side this comes after the opponent’s first turn. We include every game, even those that would have ended before the previous study’s turn-four decision.

The learned policy makes **one choice per game**. It can leave stochastic Champion alone, take Champion’s highest-probability action at every step, apply the existing center order to Champion with strength 1.25, increase the logit of TacticalBot’s suggestion by three before sampling, or let TacticalBot play. The chosen player then controls every move. The opponent always uses stochastic Champion PPO, seed-42 checkpoint. No weights in Champion, TacticalBot or the Qwen3.5-4B backbone change. The [live player](play.py) is opt-in and leaves the Arena defaults alone.

This is a full-feedback contextual bandit. The simulator lets us try all five choices from each training opening. A win earns 1, a draw ½ and a loss 0. We subtract the average of the five outcomes for that opening and learn to predict each option’s relative return. No teacher chooses a preferred mode. Each option has a single rollout per opening, so even a winning choice can have low expected value under other random draws.

* **Visual input.** Pool the frozen crossing projector’s 9 × 9 Qwen embeddings into 3 × 3 regions. Compress each region to 48 channels with a fixed random projection. Center and normalize the spatial features within each image. Add the previous detector’s two scores, the campaign, the seat and a constant. No test-set statistics enter this transformation.
* **Continual update.** At each campaign accumulate the feature cross-products and the products of features with centered rewards. Solve the ridge equations with penalty 8 and pick the largest of five estimates. This stores two matrices, with no need to keep individual examples. The final weights matched a joint fit in both campaign orders. This algebraic property does not guarantee that the player retains its earlier scores.
* **Comparisons.** Reset and fit only the latest campaign, or refit with 24 paired maps from each earlier campaign. A fourth learner takes 128 policy-gradient updates per campaign with the same memory, 32 examples per batch and eight replay slots after stage one. It optimizes expected terminal score plus 0.02 times entropy at learning rate 2. The replay methods average seeds 41–45 on the same maps. Their intervals reflect map uncertainty conditional on those runs.

## Results

| Opening policy | First test, 640 maps | Replication, 960 maps |
| --- | ---: | ---: |
| Image + campaign + seat | **51.91% (49.73% to 54.14%)** | 50.08% (48.20% to 51.95%) |
| Image only | 53.09% (50.90% to 55.27%) | **49.77% (47.89% to 51.64%)** |
| Ridge + replay | 51.99% (50.41% to 53.57%) | 51.05% (49.61% to 52.52%) |
| Policy gradient + replay | 51.43% (49.53% to 53.38%) | 51.01% (49.38% to 52.63%) |
| Latest campaign only | 52.03% (49.88% to 54.14%) | 51.07% (49.24% to 52.92%) |
| Campaign + seat | 50.12% (47.89% to 52.38%) | 51.64% (49.71% to 53.59%) |
| Campaign + seat + site | 50.70% (48.48% to 52.93%) | 52.03% (50.16% to 53.91%) |
| Campaign + seat + site + true half | 52.23% (50.04% to 54.41%) | 51.22% (49.32% to 53.10%) |
| Campaign + seat + ring detector | 49.88% (47.62% to 52.19%) | 50.60% (48.70% to 52.53%) |
| Center guidance (training winner) | 51.33% (49.06% to 53.59%) | 52.34% (50.52% to 54.22%) |
| Greedy Champion | 53.91% (51.64% to 56.13%) | 51.61% (49.71% to 53.54%) |
| Tactical advice | 52.54% (50.12% to 54.96%) | 49.40% (47.42% to 51.38%) |
| TacticalBot | 42.07% (39.53% to 44.65%) | 44.30% (42.24% to 46.38%) |
| Stochastic Champion | 50.00% (50.00% to 50.00%) | 50.00% (50.00% to 50.00%) |
| Shuffled within campaign and seat | 51.68% (50.38% to 52.98%) | 50.65% (49.56% to 51.73%) |
| Also matched on site | 51.63% (49.96% to 53.37%) | 50.25% (48.84% to 51.61%) |

The first test’s primary player gets the image, campaign and seat. The replication’s primary player gets the image alone. Both use continual ridge. The shuffle rows use each panel’s primary player. Other memory methods use all three inputs. Each column shows score and map-based 95% interval.

| Primary minus comparator, points | First test | Replication |
| --- | ---: | ---: |
| Stochastic Champion | +1.91 (−0.27 to +4.14) | −0.23 (−2.11 to +1.64) |
| Greedy Champion | −1.99 (−4.96 to +1.02) | −1.85 (−4.30 to +0.55) |
| Center guidance (training winner) | +0.59 (−1.95 to +3.12) | −2.58 (−4.56 to −0.60) |
| Campaign + seat | +1.80 (−0.62 to +4.18) | −1.87 (−3.93 to +0.21) |
| Shuffled within campaign and seat | +0.23 (−1.62 to +2.07) | −0.88 (−2.40 to +0.64) |
| Also matched on site | +0.28 (−1.34 to +1.85) | −0.49 (−1.80 to +0.86) |
| Latest campaign only | −0.12 (−2.73 to +2.50) | −1.30 (−3.41 to +0.76) |
| Ridge + replay | −0.08 (−1.80 to +1.64) | −1.29 (−2.74 to +0.17) |

### Where did the points go?

The image-only policy switched away from center guidance on 1,236 of 1,920 replication openings. In those games it improved the outcome 192 times, hurt it 242 times and left it unchanged 802 times. The net loss was 49.5 game points. Of that deficit, **34 points came from the 678 openings where the selector chose tactical advice**. This is a descriptive breakdown of the same paired results. In the first test the full policy gained 4.5 points from tactical advice. Treat the reversal as a reason to estimate those decisions more carefully before changing the policy.

We computed this breakdown by summing each selected score minus the center score, grouped by the selected mode. The same original random streams were used within a map and seat. Different actions can change subsequent random draws. The within-site swaps in the table also show little evidence that matching a specific image to its opening helped.

A useful follow-up would start from the fixed center order and learn whether to override it at a later decision. Estimate each override’s advantage on multiple paired training rollouts and measure whether the sign survives independent draws on the same opening. Reserve new maps for the final comparison. That would separate unreliable reward estimates from a lack of useful visual information in the opening.

## What changed across campaigns?

The sufficient statistics preserved the joint solution. Performance on earlier campaigns still moved in both directions. In the forward order, the full policy’s retention advantage over the latest-only learner changed from +0.94 to −1.08 points between panels. Replay also gave no consistent advantage. On the replication, ridge with replay, policy gradients with replay and latest-only training all finished within 0.07 points of each other.

| Method | First test, forward | Replication, forward | First test, reverse | Replication, reverse |
| --- | ---: | ---: | ---: | ---: |
| Image + campaign + seat | −1.51 (−3.75 to +0.73) | +0.03 (−1.91 to +2.01) | +1.15 (−1.25 to +3.49) | −0.38 (−2.40 to +1.63) |
| Image only | −1.04 (−3.44 to +1.35) | +0.21 (−1.84 to +2.29) | +2.71 (+0.21 to +5.21) | −0.94 (−3.02 to +1.08) |
| Latest campaign only | −2.45 (−5.99 to +1.04) | +1.11 (−1.74 to +3.99) | −0.99 (−4.43 to +2.50) | +2.67 (−0.10 to +5.49) |
| Ridge + replay | −1.75 (−4.01 to +0.53) | +1.10 (−0.74 to +2.94) | −0.71 (−2.89 to +1.52) | +1.84 (−0.02 to +3.69) |
| Policy gradient + replay | −0.41 (−1.85 to +1.03) | −0.73 (−1.85 to +0.37) | −1.07 (−2.40 to +0.24) | +1.61 (+0.49 to +2.72) |

Each entry is final score minus score when first learned, averaged over the first three campaigns in that order. Positive values mean improvement. Forward order is Schwerpunkt, Kleinkrieg, Nebel Vedettes, Kulminationspunkt. Reversing it also changes which three campaigns count. Intervals on retention and the paired comparisons with latest-only training are exploratory. We added them after examining the first test.

| Retention relative to latest-only training, points | First test, forward | Replication, forward |
| --- | ---: | ---: |
| Image + campaign + seat | +0.94 (−2.40 to +4.32) | −1.08 (−3.92 to +1.74) |
| Ridge + replay | +0.70 (−1.74 to +3.18) | −0.01 (−1.97 to +1.91) |
| Policy gradient + replay | +2.04 (−1.43 to +5.50) | −1.84 (−4.70 to +0.94) |

## How to read the evidence

The [protocol](protocol.md) was recorded during training collection. We locked all policies and the fixed comparator before test scoring. After seeing the first panel, we [locked a replication plan](replication.md) that promotes the image-only control to the new primary. We used the original weights unchanged. Each of four campaigns and ten sites contributes 12 training maps, 16 first-test maps and 24 replication maps. Each map supplies both seats. There are 4,800 training and 16,000 evaluation outcomes, including duplicate Champion self-play trajectories viewed from opposite seats. The main player’s score uses **one** of the five results per opening, selected without seeing the returns. We verified that openings match across options and no opening image appears across different panels.

Intervals use 20,000 paired bootstrap resamples of complete maps within each campaign and site. Each draw retains both seats, all options and all methods. For the swap controls we average the actions the same policy picks on all other boards of the same campaign and seat, optionally also matching site. We recompute those averages on each resample. The primary comparison in each panel is against 50%. The additional comparisons have no multiplicity adjustment. To attribute a gain to vision in the replication we required positive lower bounds against greedy and center modes, a campaign-and-seat learner and within-site shuffling. They test these frozen checkpoints on fresh seeds within familiar campaigns and sites. They do not measure general Elo, unseen campaigns or variation across independent training datasets.

We ran the [live player check](check.py) on the first map of every campaign and site in both seats for each panel. The first test used the full policy and the replication used the image-only one. All 160 games matched the selected mode, complete sequence of moves, ending condition and return. All 20,800 archived outcomes passed simulator replay.

## Reproduce

The [archive](../data/selector.zip) includes every move, the 434 saved visual values per opening, their image hashes, policy checkpoints and summary. It excludes the base networks. From the repository root with development dependencies installed, reproduce the fits, paired scores, simulator outcomes and page on CPU.

```bash
set -e
work=$(mktemp -d)
py=.venv/bin/python
unzip -q research/data/selector.zip -d "$work"
for split in train test replica; do
    "$py" -m research.selector.games "$split" --root "$work/selector" --mode verify
done
"$py" -m research.selector.analysis --root "$work/selector" --verify
"$py" -m research.selector.analysis --root "$work/selector" --verify --replica
"$py" -m research.selector.retention --root "$work/selector" --verify
"$py" -m research.selector.publish --root "$work/selector" --output "$work/page.html"
cmp docs/selector.html "$work/page.html"
"$py" -m research.selector.plot --root "$work/selector" --output "$work/plot.png"
```

Simulator replay checks legal moves, end conditions and returns. To regenerate the moves from the original actors, use `--mode resimulate` with the Champion checkpoint. For fresh training use the [original Qwen revision and projector](../intervention/results.md#reproduction), the [frozen detector](../relearn/results.md#reproduce-or-use-the-controller) in `results/relearn/readout.npz`, and a fresh `results/selector` directory. Run the Metal jobs sequentially on Apple Silicon.

```bash
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
"$py" -m research.selector.games train
"$py" -m research.selector.features train
"$py" -m research.selector.learn
"$py" -m research.selector.games test
"$py" -m research.selector.features test
"$py" -m research.selector.analysis
"$py" -m research.selector.games replica
"$py" -m research.selector.features replica
"$py" -m research.selector.analysis --replica
"$py" -m research.selector.retention
"$py" -m research.selector.check --all
"$py" -m research.selector.check --all --replica
"$py" -m research.selector.play --image-only --stage 4 --seed 50000000
"$py" -m pytest -q tests/test_selector.py
```
