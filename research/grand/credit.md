# Paired credit in a two-action Waterloo decision

## Protocol recorded before the first credit score

This is a development pilot using the existing [pair archive](pair-v1.json). The [earlier study](pair.md) already inspected these games. Freeze the split start, the original turn 29 switch and the turn 38 correction for all fits. Keep all three opponents. Do not select a cutoff, hyperparameter, checkpoint or seed from game outcomes. Leave the locked panel untouched.

* Use the two 16-opening training panels separately. Shuffle whole openings once per fit. For each of three updates take five unused opening triplets for PPO and their first three for paired credit. A triplet includes staff, rear and east on one opening and future. Leave the sixteenth opening unused. Each actor can only see the count of fresh contacts. Standardize using the mean and population SD of the first nine shared training observations, with a scale floor of one. Freeze that transform before observing rewards.
* Use a Bernoulli logistic actor with bias and slope drawn independently from uniform [−0.05, 0.05). Action 4 sends both corps to the ridge, action 0 to the farm. The old policy stays fixed within each update. PPO draws one action before reading its terminal reward, then subtracts the fixed midpoint 0.5. Paired credit reads both terminal rewards, subtracts their old-policy expectation and weights both clipped terms by their old probabilities. Score wins as 1, draws as 0.5 and losses as 0. This comparison bundles branching with its exact per-position baseline.
* Maximize the mean clipped surrogate per position with ratio bounds [0.8, 1.2], four full-batch epochs per update and Adam ascent (step 0.1, moments 0.9 and 0.999, epsilon 1e−8). Carry optimizer state across updates. Use no other losses or advantage scaling. Decode the final actor greedily, choosing farm on ties.
* Cross eight opening orderings and eight initializations per panel, sharing each combination across methods. Cross these with eight action sampling streams for PPO. Use separate deterministic streams by panel and factor. Report all fits equally weighted, variation across fits, and mean scores by factor level. The 64 paired and 512 PPO fits per panel reuse data. They are not independent replications.
* Compare average terminal scores on the same 32 check openings × two futures × three opponents. Average each method over fits **within each game** before differencing. Report gains by future and the 95% paired percentile interval from 5,000 whole-opening bootstrap draws. This interval conditions on the fitted actors. Report training variability separately. A positive signal requires positive lower bounds and positive gains on both futures in both training panels. There is no model selection or confirmatory test here.

## Budget per fit

| Work | Paired | Unbranched PPO |
| --- | ---: | ---: |
| Positions | 27 | 45 |
| Endings read | 54 | 45 |
| Equivalent simulator turns | 4,833 | 4,860 |
| Optimizer steps | 12 | 12 |
| Action terms across epochs | 216 | 180 |

Paired pays 37 shared prefix turns plus two 71-turn endings per position. PPO pays 108 turns per game, giving it 0.56% more equivalent simulator work per fit. Paired processes 20% more action terms. These are matched update counts with approximate rollout budgets. They are not measured hardware costs.

The original archive physically cost 221,760 simulator turns for all 672 positions, both starts, four endings and all timings. This pilot runs **zero new games**. Complete outcome tables let PPO look up the sampled action with no rejection or filtering on payoffs. Each greedy evaluation uses 192 archived outcomes, equivalent to 20,736 turns if played afresh. Repeats reuse the same tables throughout.

## Results on the archived check games

Paired credit scored slightly higher on both training panels. Its advantage was under one percentage point in each. Both conditional intervals and all four future-specific differences were positive, meeting the pilot criterion.

| Training panel | Paired score | PPO score | Gain in points [95% interval] | Gain by future in points |
| --- | ---: | ---: | ---: | ---: |
| A (fit) | 89.80% | 88.95% | +0.85 [+0.62, +1.10] | +0.76, +0.95 |
| B (replicate) | 86.80% | 86.31% | +0.49 [+0.21, +0.79] | +0.43, +0.55 |

The check games are shared across panels. The intervals quantify variation across check openings conditional on this exact group of fitted policies. They leave out the uncertainty from replacing either training panel.

| Training panel and method | SD across fits in points | Mean score range by order | Mean score range by initialization |
| --- | ---: | ---: | ---: |
| A paired | 0.23 | 89.52–89.84% | 89.68–89.84% |
| A PPO | 2.66 | 87.00–89.84% | 88.81–89.05% |
| B paired | 3.56 | 80.99–89.84% | 86.65–86.82% |
| B PPO | 4.64 | 80.51–89.31% | 85.67–86.77% |

Each range spans eight means, averaging over the remaining factors at each level. Order changes which openings each learner sees, how the first nine observations normalize contacts, and the order of updates. On panel B, both methods moved by almost nine points across orderings. That sensitivity is much larger than the average gain. The [machine-readable results](credit-results.json) also give PPO sampling-stream means, mean win/draw/loss counts per fit, mean score margins, and rates of organization loss.

This is a single-decision contextual bandit with a prescribed start and scripted continuations. The earlier study identified the action menu and observation. PPO uses a fixed baseline and a small optimization budget. The pilot cannot establish an advantage over a learned critic, isolate the baseline effect after clipping, or demonstrate transfer to sequential campaigns. The [live follow-up](credit-live.md) repeated the comparison with 16 independent training pairs and new evaluation openings. Its intervals accounting for training variability included zero in all four comparisons.

## Reproduce

Run from the repository root with Node 22 or later. The [runner](credit.cjs) writes JSON to stdout. The [tests](credit.test.cjs) check the reward mask, gradient, clipping, budget, incremental updates and saved results. The simulation inputs stay unchanged.

```sh
node research/grand/credit.cjs | diff -u research/grand/credit-results.json -
node --test research/grand/credit.test.cjs
```
