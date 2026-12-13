# Can better rewards teach Qwen when to switch?

[Try the experiment](https://www.tylermalka.com/clausewitz-rl/learn.html#allocation) · [Explore all 16 legal moves](https://www.tylermalka.com/clausewitz-rl/learn.html#moves) · [Protocol](protocol.md) · [Data](../data/switch.zip)

**The primary player scored 52.88% against Champion on 800 new maps. Always keeping center scored 53.05%.** Adjusting a decision threshold got Qwen to switch. We did not find evidence that updating its weights improved gameplay over the fixed strategy. Qwen chooses once on turn three and Champion still plays every move.

[![Gains on familiar positions and scores on new maps](../data/switch.png)](https://www.tylermalka.com/clausewitz-rl/learn.html#evidence)

## The test on new maps

We started with a [player that never switched](../qwenrl/results.md). We first spent more simulation on uncertain strategy comparisons, then trained two copies of Qwen3.5-4B on the same positions across four campaigns. We chose a separate decision threshold for each player on 80 calibration maps, including a copy with no new training.

| Player | Score against stochastic Champion, 95% interval | Advantage RL minus player, percentage points |
| --- | ---: | ---: |
| Advantage RL | 52.88% [51.06, 54.70] | — |
| Preference | 52.83% [51.06, 54.58] | +0.05 [−0.69, +0.78] |
| Frozen Qwen | 53.31% [51.53, 55.09] | −0.44 [−1.30, +0.42] |
| Always keep center | 53.05% [51.23, 54.87] | −0.17 [−0.81, +0.45] |
| Always switch | 51.97% [50.12, 53.81] | +0.91 [−0.55, +2.31] |

The primary player cleared 50% on this panel. Our predeclared standard also required the lower bound for each paired difference against the two constant strategies and calibrated frozen Qwen to exceed zero. None of the three paired comparisons cleared that bar. The head-to-head comparison between training methods is secondary.

Of 1,600 starts across both seats, 78 ended before Qwen could choose. In the remaining 1,522 positions, only 488 had different mean scores for the two actions. We ran each model on those 488 and on a prespecified sample of 303 eligible positions chosen independently of returns, with overlap for a total of 682 predictions per model. All starts contribute to game scores.

### Did training improve which boards Qwen picks?

| Player | Raw cutoff | Calibration switches / 157 | Test sample switches / 303 | Switch helped / hurt on unequal returns | Matched ranking, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Advantage RL | -2.75 | 17 | 39 | 38 / 43 | 53.11% [45.87, 60.44] |
| Preference | -3.375 | 33 | 65 | 60 / 62 | 50.78% [43.68, 58.05] |
| Frozen Qwen | -3.0 | 34 | 71 | 65 / 52 | 48.25% [41.17, 55.31] |

The helped and hurt counts use all 488 positions where rewards differed. They describe two trials per strategy and ignore the size of each difference. We also compared 772 pairs of boards with opposite empirical winners from the same campaign, site and seat. How often did the model give a higher switch score to the board where switching paid off? Relative to frozen Qwen the change was +4.86 [−5.05, +14.78] points for advantage RL and +2.53 [−7.57, +12.83] for preference learning. A cutoff shift alone cannot improve this ranking.

| Player | Original zero cutoff | Calibration median cutoff | Selected cutoff |
| --- | ---: | ---: | ---: |
| Advantage RL | 53.05% | 53.19% | 52.88% |
| Preference | 53.05% | 52.77% | 52.83% |
| Frozen Qwen | 53.05% | 52.67% | 53.31% |

The original zero rule produced no switches on the 682 observed positions for any model. Frozen Qwen also switches after calibration. The change in behavior therefore needs a separate test of whether the learned scores identify good opportunities. Only the selected rule counts for the main comparison. We show the other cutoffs to illustrate sensitivity.

## Do the new estimates travel to fresh games?

The adaptive rule lowered mean squared error against fresh paired returns by **36% relative to four pairs** and **20% relative to eight pairs**. It also cost more. Of 303 eligible positions on 160 fitting maps, 185 stopped at eight pairs, 16 at sixteen and 102 at thirty-two. At 5,000 pairs total, the adaptive estimate used about twice the budget of eight everywhere. A cost-matched fixed budget would be needed to isolate the benefit of allocation itself.

| Evidence per position | Pairs used | Recommendations to switch | Mean squared error | Apparent gain | Gain on fresh pairs, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four | 1,212 | 55 | 0.0774 | +5.90 | +2.10 [+0.70, +3.61] |
| Eight | 2,424 | 80 | 0.0617 | +5.94 | +2.72 [+1.27, +4.26] |
| Adaptive | 5,000 | 77 | 0.0495 | +4.46 | +3.14 [+1.61, +4.77] |

These gains are percentage points over always keeping center on the **same training positions**, switching wherever that position’s measured advantage was positive. The adaptive rule improved fresh score by +1.03 points [+0.20, +1.90] relative to four pairs and +0.41 [−0.20, +1.03] relative to eight. The corresponding changes in mean squared error were −0.0279 [−0.0382, −0.0180] and −0.0122 [−0.0177, −0.0068].

This is evidence about how we measure action values. The simulator can retry a familiar position dozens of times. Qwen has to recognize useful opportunities on new boards from the public observation alone.

## Did the updates reach both components?

Yes. The projector and language adapters each had a nonzero gradient at all 32 steps of both runs. Each learner saw the same 52 distinct positions from 49 maps, evenly split by estimated winner, plus 12 replay exposures. Preference learning clipped the global gradient at 28 steps and advantage RL at 24. Both finished with changes in all 497,920 LoRA values.

| Projector values that changed | Preference | Advantage RL |
| --- | ---: | ---: |
| First update stored directly at model precision | 8,059,351 | 8,059,016 |
| First update in the float32 copy | 27,259,395 | 27,258,120 |
| First update visible after rounding for inference | 8,059,388 | 8,059,100 |
| Final model relative to initialization | 22,982,036 | 22,844,752 |

Keeping a precise copy preserves tiny steps that would otherwise round away. Most of the additional first-step changes were invisible to the forward pass at that point. We ran one direct-storage comparison per arm on an identical gradient. Estimating the effect of precision on gameplay would require training the comparison models to completion.

## How much of a game does Qwen play?

Qwen chooses a policy once. Champion picks individual actions throughout the game, including after the switch. This lets us observe returns for both policies from exactly the same starting state. In RL terms, Qwen is solving a full-feedback contextual bandit. It never gets to reconsider the choice or propose a move outside those two continuations. Switching also changes both the guidance and how Champion samples moves, so the comparison cannot isolate either mechanism.

To see what this leaves out, we did a **separate exploratory follow-up** on fitting boards after both models had finished training. At the turn-three decision, the 303 eligible positions had **5 to 53 legal actions** for the first unit, with a median of **24**. In the first saved pair on each board the two strategies picked the same first action **262 times (86.5%)**. They could still diverge later.

On [one Borodino board](https://www.tylermalka.com/clausewitz-rl/learn.html#branches) we counted every legal sequence for the next three friendly units. With the first trial’s random stream fixed, we got 16 first moves, 208 two-move sequences and **4,816 three-move sequences**, all before the next reply. Paths can lead to the same state. Both recorded strategies chose the same first move, differed on the second and won, taking 39 and 15 friendly decisions respectively.

We then forced each of the 16 legal first actions in turn. After that single intervention, the center-guided stochastic player took over against the standard stochastic opponent. We matched initial random streams across all actions, with new seeds for each of 64 trials. [Explore all 1,024 continuations](https://www.tylermalka.com/clausewitz-rl/learn.html#moves). Here are three moves using one-based coordinates from the top left of the engine board.

| Action | First 32 games | Fresh 32 games |
| --- | ---: | ---: |
| Row 6, column 5, both players’ original choice | 16 wins | 19 wins |
| Row 6, column 6, first batch leader | 27 wins | 18 wins |
| Row 6, column 4, second batch leader | 23 wins | 26 wins |

The action that looked best in the first batch lost its lead. Selecting the largest noisy estimate can overstate its value. We picked the second batch leader after seeing those outcomes too. This one-board illustration establishes neither an optimal move nor an improvement by Qwen. The extra games never entered training, calibration or the primary test.

### What to try next

Give Qwen repeated opportunities to score legal actions from the public board. Start with a single controlled move, compare against Champion’s choice with identical continuation policies, then extend to several decisions per game. Measure the cost per decision and the fraction of legal actions covered by any candidate shortlist. Keep a control with the same shortlist and no Qwen updates. Across campaigns, compare replay with an equal-budget run without replay and re-evaluate earlier campaigns after every stage. A fresh whole-game panel should decide whether local improvements survive changes in the positions the player reaches.

## Design

We kept the [previous observation and executor](../qwenrl/results.md). On turn three Qwen sees only the public board, seat, campaign and two options. Continuing keeps center guidance with stochastic Champion. Switching removes guidance and takes Champion’s highest-scoring legal move for the rest of the game. The opponent always uses the frozen stochastic Champion checkpoint. We score a win as 1, a draw as ½ and a loss as 0. For each choice we replay the same prefix with paired initial random streams. The strategies can diverge after their first move.

### Allocation and audit

We split the original midgame training maps within each campaign and site, reserving indices 0–3 for fitting and 4–5 for calibration. Both seats stay together. For each eligible training position, take the original four pairs and add four new ones. At eight and sixteen pairs, add one hypothetical difference of +1 and one of −1 for regularization. Let m be the mean of the augmented differences (switch minus keep), s their population standard deviation divided by the square root of the augmented count, and w = |m| / (|m| + s). Double the budget up to 32 when at least two observed pairs have unequal returns, |m| < 2s and |m| + s ≥ 0.08. These cutoffs and weights are heuristics. Repeated looks and data-dependent stopping prevent a fixed-sample confidence interpretation.

For every eligible fitting position, reserve four independent pairs with new streams for both seats. The audit measures the effect of changing the simulation budget, independent of Qwen. We compare the raw paired gap after 4, 8 and the adaptive count with the same four fresh pairs. Ties keep center. Mean squared error includes noise in those four fresh draws. The paired difference in errors is more informative than the absolute error. The softening and reliability weights enter model fitting separately. Calibration uses exactly eight pairs per eligible position and never trains the model.

### Continual Qwen updates

Both arms start from the same Qwen3.5-4B MLX 4-bit model with the earlier crossing projector. The original language weights and visual encoder stay frozen. We optimize all 27,271,680 projector parameters and 497,920 language LoRA parameters (rank 4, last two layers). Each arm uses a single Adam history across the four campaigns, learning rate 0.000003, global gradient clipping at 1. Adam maintains float32 states and parameter copies, rounding the parameters to their original forward precision. We run a single shadow update at the original precision on the same first gradient. This checks numerical effects.

Within each stage sample nonzero targets without replacement, prioritizing w × |m| and balancing signs where possible. The first campaign uses 16 positions. Each later campaign uses 12 new and four previously trained positions. At two boards per step that is 32 updates and 52 distinct boards per learner. The memory holds at most 48 positions. This is a small, single-seed comparison with matched training inputs. It does not test whether replay outperforms no replay.

Each board goes through Qwen twice with option order reversed. Average the two switch-minus-keep scores after aligning signs. At training time add the fixed offset 3.3125 from the previous experiment to center a typical initial score near zero. Let p be the sigmoid of that adjusted score and p₀ the starting probability on this board.

* Preference learning maximizes w × |m| × log probability of the observed winner. The two-option likelihood is computed directly. The better action can be uncertain.
* Advantage RL maximizes w × m × p, the weighted expected gain over always keeping.
* Both subtract 0.04 × KL(p || p₀) from their objective. A new optimization run starts from the original model for each arm. Both learn through the visual projector and language adapters.

### Calibration and confirmation

We fit each player's threshold on **raw** switch-minus-keep scores. The training offset is a constant, so any cutoff on the adjusted score can be expressed as one on the raw score. We compare the original zero cutoff, both constants, and calibration quantiles at 87.5%, 75%, 50%, 25% and 0%. Switching requires strictly exceeding the cutoff. We choose the highest calibration game score, breaking ties toward fewer switches and then the earlier listed candidate in the [protocol](protocol.md). The final checkpoints and calibration rules are fixed before test scoring.

The test uses 20 new maps per campaign and site, both seats and two paired continuations per eligible position. Early endings count once under every rule. Scores are exact even when we skip inference on tied returns. We never infer an action from a skipped position. For an outcome-independent behavioral sample, we run all players on every eligible board of the first four maps within each of the 40 cells. Ranking pairs compare opposite empirical winners within campaign, site and seat, awarding equal scores half credit.

All intervals use 20,000 paired bootstrap draws with seed 2026, resampling maps within campaign and site while retaining seats and strategies. Audit intervals resample the fitting maps and recompute eligible denominators. The test intervals condition on the training and calibration runs. The comparison of both trained methods is descriptive. We designated calibrated advantage RL as primary and required lower bounds above parity, both fixed strategies and calibrated frozen Qwen to claim learned superiority.

## Verification

We replayed the recorded trajectories for all 240 fitting and calibration maps and all 800 test maps. As an end-to-end check, each of the three players ran directly from model weights on the first two test maps per campaign with both seats. All 48 decisions and 96 selected continuations matched the stored results.

## Reproduction

The [record archive](../data/switch.zip) and [original training games](../data/midgame.zip) are sufficient for CPU verification with the development dependencies. They include model predictions, thresholds, gradient norms, checkpoint hashes and game trajectories. The large model files stay local. CPU verification checks the recorded answers against inputs and weights metadata. Recomputing logits needs the original model files.

```bash
set -e
work=$(mktemp -d)
py=.venv/bin/python
unzip -q research/data/midgame.zip -d "$work"
unzip -q research/data/switch.zip -d "$work"
"$py" -m research.switch.games both --mode verify --root "$work/switch" --previous "$work/midgame"
"$py" -m research.switch.choices --mode verify --root "$work/switch" --previous "$work/midgame"
"$py" -m research.switch.analysis --root "$work/switch" --previous "$work/midgame" --verify
"$py" -m research.switch.publish --root "$work/switch" --previous "$work/midgame" --output "$work/learn.html"
"$py" -m research.switch.plot --root "$work/switch" --output "$work/plot.png"
cmp docs/learn.html "$work/learn.html"
```

For a new run on Apple Silicon, use the [Qwen, projector and Champion setup](../qwenrl/results.md#reproduction) with the original training games in `results/midgame` and an empty `results/switch`. Use `--mode resimulate` for actor-level comparison against existing logs. The local player leaves the Arena defaults unchanged.

```bash
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
"$py" -m research.switch.games both --workers 6
"$py" -m research.switch.learn
"$py" -m research.switch.score
"$py" -m research.switch.analysis
"$py" -m research.switch.choices
"$py" -m research.switch.play --verify
"$py" -m research.switch.play --player advantage --seed 150000000
"$py" -m pytest -q tests/test_switch.py
```
