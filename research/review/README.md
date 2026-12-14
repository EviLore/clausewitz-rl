# Clausewitz-RL research review

**Decision point after [8dc17e8](https://github.com/EviLore/clausewitz-rl/tree/8dc17e8).** The next experiment should change **which decisions Qwen learns from**. We have changed how far the simulator looks ahead, which player follows a move, and which previous examples the learner remembers. The direct player has received remarkably little supervision on the range of decisions it must make in a full game.

There are two worthwhile goals. The engineering goal is an autonomous visual player that reliably beats Champion. The scientific goal is to explain when improvements in visual perception, individual decisions and retained knowledge translate into better play. We can make progress on the second even if the first takes much longer.

## What we have built

| Asset | What it lets us ask |
| --- | --- |
| [Playable environment](../../README.md#play-all-25-maps) with 25 layouts, four campaigns, two seats, partial observation and stochastic transitions | Can a player adapt to changing rules and unfamiliar layouts? |
| [Champion PPO and smaller continual RL baselines](../../README.md#detailed-experimental-results) | How far can a specialist learn from structured state? How much does it retain? |
| [Hierarchical players](../roadmap/results.md) and [visual selectors](../selector/results.md) | Does a high-level choice add anything to an already capable executor? |
| [Direct Qwen player](../direct/policy.py) | Can a vision-language model score every legal destination and hold, then play from the opening by itself? |
| [Branching simulator](../credit/paths.py), paired randomness, checkpoints and [replay archives](../data) | What happens when we change one choice or one policy while keeping the starting game fixed? |
| [Interactive course](https://www.tylermalka.com/clausewitz-rl/learn.html) and [research labs](https://www.tylermalka.com/clausewitz-rl/credit.html) | Can readers inspect the exact examples behind the conclusions? |

Champion has played four roles in this project. It is an opponent, an executor of high-level orders, a teacher that supplies action probabilities, and a continuation player that finishes simulated games. **Always say which roles apply when reporting a score.** A 53% score with one learned decision and a 25% score with autonomous control answer different questions.

The historical [technical report](../../REPORT.md) captures the project's first phase. It should carry a more prominent version label before wider distribution. The [audit](../visual-grounding-audit.md) and [corrections](../phase0-results.md) identified sampling, rollout and dormant-unit reset problems. The old three-seed PPO comparison makes uniform replay a sensible baseline. The historical Elo table and reset counts cannot establish the current visual player's strength or the benefit of neuron recycling.

## The evidence in order of usefulness

### 1. Better isolated decisions can accompany much worse play

The [six-stage study](../value/results.md) is the clearest demonstration. Adding value prediction, replay and anchoring to Guided produced Combined. Its one-move score rose from **50.78% to 58.59%** on fixed probes. In 32 autonomous games on a separate panel, its score fell from **37.50% to 10.94%**. The paired decline was 26.56 points, with a 95% interval of 12.50 to 40.63 points.

The most informative comparison used the *same game openings* and progressively delayed the handoff to Champion. This was an exploratory analysis after seeing poor full-game results.

| Decisions before handing back control | Guided | Combined | Combined minus Guided |
| --- | ---: | ---: | ---: |
| 1 | 51.17% | 55.08% | +3.91 points |
| 3 | 57.81% | 53.52% | −4.30 |
| 10 | 54.69% | 43.36% | −11.33 |
| 30 | 44.53% | 29.69% | −14.84 |
| Entire game | 37.50% | 10.94% | −26.56 |

The positions, active pieces and consequences of earlier choices change as control lasts longer. This identifies a failure of the evaluation shortcut. It leaves the cause open.

### 2. Visual design matters, and a shortcut can look like progress

In the [column-seven study](../alignment/results.md), moving padding from the edges to the center changed accuracy from 6/32 to 30/32. [Training improved localization](../relearn/results.md) on independent panels, yet using that prediction to choose orders produced no demonstrated game-score gain.

The strongest direct-policy improvement came from the [15-layout transfer study](../transfer/results.md). Across 240 starts on layouts held out at the time, the score for three decisions rose from 36.46% to 45.68% against 48.18% for matched Champion. The gain of 9.22 points had an interval of +4.27 to +14.22. Adding goal markers produced the largest observed step. The individual benefit of teacher guidance remained uncertain.

Original never chose a rival-occupied cell in 135 opportunities. Guided chose one 128 times. On a selected set of 70 disagreements, Champion’s alternative earned 8.35 points more on fresh continuations. That is evidence about a particular kind of disagreement, with Champion following up. It is a good target for a new experiment.

### 3. Stable decisions and reliable rewards are intermediate achievements

- The [image-only selector](../selector/results.md) scored 53.09% initially and 49.77% on replication. Fixed center guidance scored 52.34% on the second panel.
- After [directly updating Qwen](../qwenrl/results.md), probabilities changed while the player kept the same strategy on all 1,507 eligible boards. [Calibrated switching](../switch/results.md) produced actual switches, yet scored 52.88% against 53.05% for always keeping center.
- On the [frozen-feature decision task](../midgame/results.md), replay plus KL reduced old decision changes from 48.59% to 37.42%. The retained-score advantage was +0.32 points, with an interval of −0.41 to +1.05. [Prioritizing repeatable rewards](../priority/results.md) improved the stored examples without a corresponding gain on new games.

These studies teach a useful discipline. Measure what changed inside the model, whether the chosen action changed, and whether the action improved the outcome. Each transition needs its own evidence.

### 4. The latest study narrowed the explanations

| Hypothesis | [Controlled result](../credit/results.md) | Interpretation |
| --- | --- | --- |
| A better follower makes Qwen's moves look better | The advantage of Combined’s first move over Guided’s shrank by 13.67 points when Combined took over from Champion. Three fresh draws averaged a 5.08-point shrinkage, with an interval spanning zero. | Suggestive. All four estimates share the same 32 positions. The exploratory pooled estimate of −7.23 points describes a relative advantage, not a loss of 7.23 points per move. |
| Poor value forecasts hurt play | Recalibration reduced mean squared error from 0.354 to 0.244. A constant 50% forecast scored 0.249. The estimated ten-decision gain of 4.69 points was uncertain. | Bad calibration is real. Evidence that it explains the game losses is weak. |
| Later training erases earlier skills | The final checkpoint averaged 3.52 points below the immediate post-campaign scores, with an interval from −14.45 to +7.42. | Some campaigns deteriorated and others improved. A general forgetting explanation remains unresolved. |

On Ligny and Corunna, the learner using its own follow-ups won **4/16** versus **3/16** with Champion follow-ups, **1/16** for Guided and **11/16** for the matched Champion control. The two trained players differed on just three outcomes. The paired difference of +6.25 points had an interval of −12.50 to +25.00. Both used the same starting weights, boards and update schedule. Neither earned promotion.

## New finding from the archived games

I replayed the two most recent full-game panels, covering 160 player-start records and 9,367 decisions by the evaluated side. I also reconstructed the positions used in actual optimizer batches. Each source example counts once, even when replayed or recolored. These counts describe **direct supervision at the active piece**. Other pieces can appear in the image, and changes to shared weights can generalize to them.

| Stage | Distinct supervised positions | Friendly decision within turn three | Active piece types represented |
| --- | ---: | --- | ---: |
| Guided parent | 64 | First through third | 3 of 5 |
| Combined continuation from Guided | 46 | Second through fourth | 4 of 5 |
| Latest Champion-follow-up run from Guided | 23 | First only | 2 of 5 |
| Latest Qwen-follow-up run from Guided | Same 23 | First only | 2 of 5 |

The last two runs are siblings of Combined. Both restart from Guided. The simulator uses a [fixed activation order](../../clausewitz/game.py), so sampling the first friendly decision strongly selects particular piece types.

| Active piece in the game | Guided examples | Latest additional examples per learner | Qwen-follow-up learner's decisions in 16 games |
| --- | ---: | ---: | ---: |
| Hussar | 26 | 21 | 113 |
| Artillery | 25 | 2 | 166 |
| Tirailleur | 13 | 0 | 139 |
| Cavalry | 0 | 0 | 201 |
| Infantry | 0 | 0 | 281 |
| **Total** | **64** | **23** | **900** |

**482 of 900 decisions (53.6%) involved piece types that were never the active piece in this player's direct move training.** Of the 900, 295 came before turn three and 470 after it. Only 16 matched the first friendly decision of turn three. These are workload fractions. They do not measure the fraction of mistakes or the amount of knowledge the model transferred.

Why did extending training to ten decisions leave this gap? The [training code](../credit/learn.py) branches four candidate moves and uses later play to score the original choice. Only that original position receives the move loss. The follow-up decisions affect the reward without receiving individual training targets. The latest procedure is a useful form of rollout-based policy improvement with teacher guidance. It has yet to train directly throughout the trajectories it generates.

### A second issue is what the player can see

[Champion’s observation](../../clausewitz/obs.py) has 31 grid channels plus global and campaign features. It includes piece types, condition, readiness, supply, and terrain and ownership information outside the visibility mask. The [visual renderer](../intervention/vision.py) draws same-colored pieces as identical discs and masks unseen terrain. [Guided](../transfer/learn.py) adds goal brackets and texture. The [prompt and action scorer](../direct/policy.py) provide campaign, turn, active position and legal choices. Some attributes may be inferred indirectly. The input difference makes it hard to attribute the gap to learning ability alone.

On the **same 900 positions reached by the latest Qwen learner**, I queried frozen Champion’s highest-probability action without advancing the game. Qwen selected Hold zero times. Champion ranked it first 73 times. When a move onto the opposing goal was legal, Qwen selected it 4/15 times and Champion ranked it first 14/15 times. These are diagnostic disagreements. Neither teacher agreement nor moving onto the goal guarantees a win. Test the consequences with matched branches before rewarding either behavior.

## Where to invest next

**Primary question. Can broader supervision on the positions a visual policy actually reaches close the gap between short tests and autonomous play, while preserving previously acquired skills?**

1. **Establish a fair observation baseline.** Write down the information each policy may use under fog of war. Render the active piece type, visible condition, readiness and other permitted state clearly. Train a small structured policy on the same public information and a small image policy on the same renderer. Keep the current Champion as an external benchmark. This separates observation quality, visual representation and the value of the large pretrained model.
2. **Run the coverage experiment first.** Freeze Guided and gather training-only trajectories from both Guided and Champion. Sample across early, middle and late turns, all five piece types, both seats and the four campaigns. Compare equally sized pools drawn from the old narrow slice, broad Champion trajectories and broad Guided trajectories. Record the natural distribution as well as the balanced training sample. Keep the renderer, starting weights, candidate rule, continuation policy, replay fraction, optimizer steps and simulator budget fixed. The first contrast tests breadth. The second tests whose positions matter. Report cases with no useful reward contrast.
3. **Turn successful coverage into continual learning.** Collect new positions with the current learner after each campaign. On a fixed memory budget compare no replay, uniform replay with the original rewards, and uniform replay with rewards recomputed under the current follower. Match simulation costs, including a control that spends the same extra simulations on fresh positions. Evaluate all previous campaigns after every stage. Measure both gains on new campaigns and retained autonomous score. A stored board can stay relevant while the consequences of a move change as the learner improves.
4. **Reserve a genuine final test.** Use separate development seeds for model choices and power planning. Freeze the sampling plan, weights, opponents and primary endpoint before opening a new test set. Include all campaigns, both seats, multiple training seeds and independent layouts for any new layout-generalization claim. Reusing the 25 maps is fine for fresh-seed claims. The existing 15 transfer layouts have informed the research. Report paired differences by map, variation across training runs and compute per improvement. Require evidence above both 50% and the matched Champion control before claiming superiority.

Keep one-, three-, ten- and thirty-decision handoffs as diagnostics. Promote models by full-game performance. If broader data helps the small policies alone, investigate Qwen’s scoring architecture and optimization. If richer public inputs help all models, prioritize the representation. If the gap persists under comparable inputs and coverage, test longer-horizon planning or memory. Defer another replay-priority sweep, a larger backbone and more public map production until there is evidence they address the bottleneck.

## What is worth publishing

The strongest current report would trace **how handing a game back to an expert can change what a benchmark rewards**. Lead with the same-opening handoff curve. Let readers swap followers at [Leipzig](https://www.tylermalka.com/clausewitz-rl/credit.html#follow), show the repeated draws immediately, then show the training-coverage table. Close with a prospectively tested remedy. The research platform and [course](https://www.tylermalka.com/clausewitz-rl/learn.html) already make unusually detailed inspection possible. A claim of methodological novelty would require a separate literature review.

## Reproduce the new audit

Run from the repository root with the project installed.

```bash
.venv/bin/python -m research.review.coverage
.venv/bin/python -m research.review.coverage --teacher
```

The first command uses committed archives. The second also requires the pinned local Champion checkpoint. The script reconstructs game states, verifies recorded Qwen choices against legal sets and checks terminal scores. It does not regenerate Qwen logits, retrain models or estimate the effect of changing a move. All new comparisons here are retrospective.
