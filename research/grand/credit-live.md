# Does paired credit help when training uses live games?

**No reliable advantage emerged in live training.** The paired method used both possible endings for each decision. Unbranched PPO played more games with one sampled ending apiece. Across 16 independent training pairs, their primary scores differed by just 0.08 percentage points.

[Results](#results-across-16-training-pairs) · [Budgets and reproduction](#accounting-and-reproducibility) · [Archive pilot](credit.md)

## Protocol fixed before live training and evaluation

The [archive pilot](credit.md) found a small gain using two endings per position. The fits shared previously inspected games. Repeat the pilot with **16 independent pairs of training runs**, using new Waterloo games. Apply the two learned actors to the [fresh position study](position.md), which was already collecting games when we set this protocol. Use all runs and the final iterate with no model selection.

1. Hold the Phase 5 opening and the split assignment on turn 29 fixed. Give the actor one decision on turn 38, with a single input, the number of fresh contacts. Score France 1 for a win, 0.5 for a draw and 0 for a loss.
2. Each update gets five new openings with a future draw per opening. Play each against staff, rear and east, with the switch on turn 29. Use three updates. Run the paired learner on the first three triplets per update and the unbranched PPO learner on all five. Simulate each arm independently. The paired learner branches once into two endings on every position. PPO must sample a single choice before its game ends. The shared games must agree on public input and on the outcome of the sampled action.
3. Use the [pilot's optimizer and objective](credit.md#protocol-recorded-before-the-first-credit-score) unchanged. Share initial weights within a pair. Standardize the contact count using the first nine shared observations. Use a separate action sampling stream for PPO. Each pair has its own initialization, opening seeds, future seeds and sampling stream. Charge all simulator steps including alternative endings and count optimizer steps and action terms. Report elapsed time separately.
4. The primary evaluation is the familiar three opponents with nine turns of warning. Greedily decode each trained actor on each of 96 fresh opening seeds, two futures and three opponents using the saved split-start branches. This is exact evaluation of a single binary choice with no simulator access by the actor. Compare paired minus PPO. Use 5,000 draws resampling whole training pairs and whole evaluation openings independently, retaining all nested games. Require the lower endpoint of a two-sided 95% percentile interval above zero and positive gains on both futures. Also report training variability, the evaluation-only interval conditional on these fits and the number of paired runs ahead, tied and behind.
5. Report transfer across new opponents and the five-turn date separately using the same criteria. Also compare with the two original split thresholds as descriptive references. The thresholds had different training budgets. A small gain limited to one timing or opponent mixture does not by itself justify more expensive training.

The unit of learning is a contextual bandit with one scripted correction, no value model and no exploration bonus. The paired method changes both the number of actions observed and the baseline. This study cannot isolate either change or establish that an agent can discover the opening. Keep 92001–92016 unused.

## Results across 16 training pairs

**The small gain in the archive pilot did not replicate reliably with live training.** On the primary comparison, paired credit scored 86.28% and PPO scored 86.20%. The difference was +0.08 percentage points, with a 95% interval from −1.78 to +2.13 points. The two futures gave opposite signs. Across the 16 training pairs, paired credit finished ahead six times, tied three times and fell behind seven times.

Each actor played the same 576 archived evaluations per row. The **crossed interval** resamples both training pairs and evaluation openings. It addresses how the mean gain might vary if we repeated training and evaluation. The **fixed-fit interval** resamples only evaluation openings, keeping these 16 pairs of actors fixed. All gains and intervals are in percentage points, computed before rounding.

| Opponents | Warning | Paired | PPO | Gain | Crossed 95% interval | Fixed-fit 95% interval | Gain by future |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 9 turns | 86.28% | 86.20% | +0.08 | [−1.78, +2.13] | [−0.08, +0.22] | −0.07, +0.22 |
| Familiar | 5 turns | 86.07% | 85.63% | +0.44 | [−1.13, +2.23] | [+0.22, +0.67] | +0.55, +0.33 |
| New | 9 turns | 87.04% | 86.79% | +0.25 | [−1.35, +2.24] | [+0.03, +0.46] | +0.22, +0.28 |
| New | 5 turns | 71.05% | 71.18% | −0.13 | [−1.22, +1.00] | [−0.35, +0.08] | 0.00, −0.26 |

The distinction matters most for familiar opponents at five turns and new opponents at nine turns. Both fixed-fit intervals are positive. Both crossed intervals include zero, as do the other two crossed intervals. None of the four comparisons met the preset criterion. The results remain compatible with modest benefits or costs from using paired credit.

| Opponents | Warning | SD across fits in points, paired / PPO | Paired ahead / tied / behind | Original split scores A / B |
| --- | ---: | ---: | ---: | ---: |
| Familiar | 9 turns | 2.71 / 3.53 | 6 / 3 / 7 | 88.72% / 88.54% |
| Familiar | 5 turns | 2.29 / 2.91 | 8 / 3 / 5 | 87.93% / 88.19% |
| New | 9 turns | 2.04 / 3.13 | 5 / 5 / 6 | 88.72% / 88.54% |
| New | 5 turns | 1.32 / 1.93 | 5 / 4 / 7 | 72.14% / 71.79% |

The observed spread in scores was smaller for paired credit in each row. These rows reuse training pairs and evaluation openings, so they offer limited evidence about training stability. Both [original split thresholds](pair.md) scored above the two method averages in each row. Each threshold fit used 8,592 simulator turns and searched cutoffs directly. The difference in training budgets limits that comparison.

**Scope of the null result.** Each actor had two parameters, one contact count and a single binary decision. Training stopped after three updates of four full-batch Adam steps each at a learning rate of 0.1. On the main comparison, variation across fits (2.71 and 3.53 points) was large relative to the 0.08-point difference. Both means were about 2.4 points below the earlier directly fitted thresholds. Those thresholds used more simulator turns. Their scores provide a reference point without establishing an optimum. This short experiment leaves open whether paired credit reduces variance or improves scores with longer training or several decisions per game.

## Accounting and reproducibility

The [training archive](credit-live-v1.json) contains the per-game public inputs, sampled actions, terminal outcomes, fitted weights, seed schedule and source hashes. There are 240 training openings across 16 independent pairs. The 432 positions shared by the two methods were simulated separately in each arm. Every shared observation and sampled outcome had to agree before training could continue. Each unbranched actor saw only its own sampled outcome. Its normalization used the first nine contact counts from the paired simulation, checked against the corresponding unbranched observations. Both methods started each update with frozen behavior weights and retained Adam state across updates.

| Training work | Paired | Unbranched PPO |
| --- | ---: | ---: |
| Positions per fit | 27 | 45 |
| Endings per fit | 54 | 45 |
| Actual turns per fit | 4,833 | 4,860 |
| Optimizer steps per fit | 12 | 12 |
| Action terms per fit | 216 | 180 |
| Actual turns across 16 fits | 77,328 | 77,760 |

The two arms used 155,088 simulator turns and 1,584 endings together. Each paired position cost 37 turns to reach the decision plus two 71-turn endings. PPO used 0.56% more simulator turns and paired credit used 20% more action terms. Evaluation reused the [position study](position.md) without additional simulator steps. The simulator has no access to the other method's actions during play.

The four-worker run took 151.38 seconds of wall time. The runner writes a machine-local `*.json.timing.json` file alongside the training archive. Summed across workers, simulation took 297.22 seconds for paired credit and 294.86 seconds for PPO. Initialization, collection of gradient terms and optimizer updates took another 7.15 ms and 2.05 ms respectively. Simulation includes live action sampling. Other simulations ran concurrently, so these are workload measurements on one machine, unsuitable for ranking hardware efficiency.

We collected the full training panel twice. The first run finished in 224.79 seconds. Node 22 and Node 26 differed in the last bits of weights reconstructed from the saved games. Replay now allows an absolute error of 10⁻¹² in weights and still requires all sampled actions and shared outcomes to match exactly. The repeat produced exactly the same weights and every training game on Node 26. Both versions produced identical reported scores and intervals. The duplicate run adds 155,088 verification turns and no independent training pairs.

Run from the repository root with Node 22 or later. The [reporter](credit-live-report.cjs) replays the policy updates from archived games and checks all sampled actions and budgets. The [live runner](credit-live.cjs) requires a fresh output path. Use Node 26.11.0 to compare the training archive byte for byte. Timings will vary.

```sh
node research/grand/credit-live-report.cjs
node --test research/grand/credit*.test.cjs
out=$(mktemp -d)
node research/grand/credit-live.cjs --workers 4 --out "$out/live.json"
cmp "$out/live.json" research/grand/credit-live-v1.json
node research/grand/credit-live-report.cjs "$out/live.json" research/grand/position-v1.json
```
