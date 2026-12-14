# Who gets credit for the win?

[Interactive experiment](https://www.tylermalka.com/clausewitz-rl/credit.html) · [Study protocol](protocol.md) · [Replay archive](../data/credit.zip)

**Training Qwen on its own follow-ups yielded one extra win in 16 paired games.** Neither learner beat Champion. The larger finding concerns evaluation. A move can look excellent when a stronger player takes over, and that impression can depend on a single early random event. We tested that possibility separately from poor value forecasts and the loss of earlier skills.

## Autonomous play from the opening

We compared four players against the same sampling Champion on Ligny and Corunna, crossing both layouts with four campaigns and both seats. The seeds were new. The two layouts had appeared in an earlier transfer benchmark. Each Qwen player controlled every friendly decision from the start. The two new learners had identical starting weights and training budgets.

| Player | Wins / draws / losses | Score | Paired-map 95% interval |
| --- | ---: | ---: | ---: |
| Champion control | 11 / 0 / 5 | 68.75% | 62.50–75.00% |
| Guided parent | 1 / 0 / 15 | 6.25% | 0–12.50% |
| Qwen trained with Champion follow-ups | 3 / 0 / 13 | 18.75% | 6.25–31.25% |
| Qwen trained with its own follow-ups | 4 / 0 / 12 | 25.00% | 6.25–43.75% |

The primary contrast was **+6.25 percentage points** (−12.50 to +25.00). The learner using its own continuations did better on two starts and worse on one. Both gained wins over Guided, but their paired intervals against Guided reach zero. The self-following model trailed matched Champion by 43.75 points (−62.50 to −25.00). Neither passed the prespecified tests against 50% and Champion. Guided remains the reference checkpoint. A fresh evaluation on more layouts and training seeds is necessary before promoting a replacement.

Champion can earn more than half the points against itself here because each seed provides one sampled game for each evaluated seat. The two seats use distinct random streams. They are separate games, so their scores need not sum to one.

## Change the follower while keeping the move fixed

The [previous experiment](../value/results.md) reported a puzzle. After six more stages of training, a Qwen3.5-4B player called Combined improved on one-move evaluations yet scored only 10.94% in autonomous games, down from 37.50% for its parent Guided. A move that earns high rewards when Champion takes over might rely on follow-up decisions Qwen cannot make.

Consider **position 7 at Leipzig** in the [interactive crossover](https://www.tylermalka.com/clausewitz-rl/credit.html#follow). Guided chose F7. Combined chose E7. When Champion played the next nine decisions, E7 won all four endings and F7 lost all four. When Combined played those decisions the ranking completely reversed. The four endings after each handoff shared one intervening sequence. One lucky or unlucky event early on could affect them all.

We picked that example to illustrate the hypothesis. Only **two of 32 starts** had a strict reversal in this direction. None reversed in the other direction. Ten had identical first choices and zero interaction by construction. Here are the averages across all 32 starts, including ties.

| Next nine friendly decisions | Guided’s first move | Combined’s first move | Combined advantage |
| --- | ---: | ---: | ---: |
| Champion | 36.33% | 50.78% | +14.45 points |
| Combined | 37.89% | 38.67% | +0.78 points |

The difference between those advantages was **−13.67 points** (paired 95% interval −31.25 to +2.73). Leipzig alone contributed −6.25 points to the average. Switching the follower from Champion to Combined across both moves cost 5.27 points on average (−14.06 to +3.52). The interaction asks whether the follower changes which move is valuable. The average asks how well the follower plays overall.

A separate one-move test handed play to Champion immediately, using four independently seeded continuations from before each first move. Combined’s lead there was only 2.73 points (−5.47 to +10.94). This disagreement motivated an extra check on the role of randomness.

## Does the crossover repeat?

We replayed the entire crossover three more times, changing the environment and rival streams from the first move onward. We used the same starting positions, first choices and frozen follow-up policies. Each row estimates how many percentage points Combined’s first pick gained over Guided’s under the specified follower.

| Draw | Champion follows | Combined follows | Interaction |
| --- | ---: | ---: | ---: |
| Prespecified comparison | +14.45 | +0.78 | −13.67 |
| Repeat 1 | +8.59 | +6.64 | −1.95 |
| Repeat 2 | +3.91 | +1.56 | −2.34 |
| Repeat 3 | +17.19 | +6.25 | −10.94 |
| Three fresh draws | +9.90 | +4.82 | −5.08 |
| All four draws | +11.04 | +3.81 | −7.23 |

All four estimates point toward a smaller advantage under Combined. The **fresh-draw estimate of −5.08 points** has an interval of −13.28 to +2.08. Pooling all four gives −7.23 (−14.75 to −0.10). The latter interval barely excludes zero and includes the observation that motivated the repeats. Treat the pooled comparison as exploratory. The new draws reduced sensitivity to chance events on these boards, while the effective number of map pairs stayed at 16.

At Leipzig the two moves tied under Champion on two of the three repeats. The interactive table lets you check all four draws for any position. Across starts, Combined’s first pick still had a positive average advantage under either follower. The evidence suggests that Champion can exaggerate the size of an advantage. It does not establish a general reversal of move preferences or explain the whole earlier autonomous loss.

## Check the value forecasts

We fitted a monotone logistic correction on 1,188 legal moves from the prior study. On the 822 new moves, raw predictions averaged **10.54%** and the outcomes averaged **47.22%**. Recalibration predicted **47.20%**. The tiny fitted slope of 0.021 on the log-odds scale pulled almost all forecasts toward the center.

| Forecast | Mean squared error | First picks changed | Ten-decision score |
| --- | ---: | ---: | ---: |
| Original | 0.354 | 0 | 38.67% |
| Recalibrated | 0.244 | 7 | 43.36% |
| Value contribution removed | — | 8 | 41.80% |
| Constant 50% | 0.249 | — | — |

The forecast error fell by 0.109 (95% interval for the change −0.165 to −0.056). The improvement in game score was less certain. Recalibration gained 4.69 points (−4.69 to +13.67). Removing the bonus gained 3.13 points (−6.25 to +12.11). A constant forecast came close to the corrected model on squared error. Getting the mean right says little about choosing between alternatives on a particular board.

The error metric compares each forecast with individual game scores, then averages within each position and across positions. The means above pool all legal moves. The policy comparisons hold weights fixed, so they leave intact any effect that value gradients had on shared features during training.

## Follow the same campaigns through training

We restored every checkpoint and replayed the same 32 starts. Each checkpoint controlled up to ten friendly moves before handing back to Champion. The last column is an exploratory comparison using only the first move and the separate immediate handoffs.

| Trained through | Open | Villages | Fog | Winter | Ten moves | One move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Guided | 25.0 | 43.8 | 32.8 | 37.5 | 34.8 | 40.2 |
| Open | **59.4** | 17.2 | 31.3 | 25.0 | 33.2 | 43.8 |
| Villages | 28.1 | **25.0** | 43.8 | 21.9 | 29.7 | 41.4 |
| Fog | 42.2 | 46.9 | **68.8** | 40.6 | 49.6 | 37.5 |
| Winter | 56.3 | 34.4 | 65.6 | **15.6** | 43.0 | 40.6 |
| New sites | 25.0 | 34.4 | 53.1 | 9.4 | 30.5 | 38.3 |
| Greedy rival | 46.9 | 28.1 | 46.9 | 32.8 | 38.7 | 43.0 |

All cells are percentages. The bold cells measure each campaign immediately after its own stage. Those scores averaged 42.19%. The final checkpoint scored 3.52 points lower (−14.45 to +7.42) and 3.91 points above Guided (−10.94 to +20.31). Open and Fog lost ground after their respective training stages. Villages and Winter improved. This is weak evidence for catastrophic forgetting as a general explanation. Only eight starts inform each campaign, and training already began from a model familiar with all four.

The best ten-move checkpoint, Fog, had the lowest one-move score. Selecting a player from one-move tests alone would have missed it. This observation is retrospective. We used the prespecified starting and final models in the new training comparison.

## Teach Qwen to value its own follow-up

We restarted from Guided and changed the continuation policy used to assign training credit. We sampled the same four legal moves from a common candidate list on each eligible board, including Guided’s and Champion’s preferred choices. Each forced move led to a short sequence played either by Champion or by the Qwen learner frozen at the start of that wave. Champion then finished both sides from four random streams, with a single result for any game already over.

| Next friendly decisions | Boards | Candidate scores changed | No shared top move | Flat boards, Champion / Qwen |
| --- | ---: | ---: | ---: | ---: |
| 1 | 8 | 7 / 32 | 0 | 3 / 4 |
| 3 | 8 | 18 / 32 | 2 | 1 / 0 |
| 10 | 7 | 13 / 28 | 4 | 1 / 1 |

The two methods disagreed on **38 of 92 returns**. On six boards they had no best move in common, counting ties. The waves used different boards and later checkpoints, so differences between rows cannot identify a causal effect of depth. One of 24 games ended before training and supplied no decision. The two methods recorded 356 and 365 endings respectively, including early results.

The [training calculator](https://www.tylermalka.com/clausewitz-rl/credit.html#training) shows how a changed reward becomes a gradient. For each candidate, subtract the four-move mean from its score. Retain only positive differences. Scale them down if their sum exceeds one. Those weights multiply the negative log probabilities over the four candidates. When all four moves tie, the reward term contributes no gradient. The full legal set still contributes through a KL penalty toward Guided and cross-entropy with Champion’s policy.

Each learner made 18 Adam updates in three waves. The first wave repeated current examples. The next two replayed four earlier boards apiece with their original targets. We checked the actual parameters of the vision-language projector, language LoRA adapters and move head after every wave. All three groups changed in both learners. The value output stayed at zero before its sigmoid. The only planned difference between these two runs was which player generated the follow-up. Several details changed relative to the previous six-stage experiment, so comparing across studies cannot isolate the effect of any one of those changes.

## What to test next

The most direct next test is to **train and evaluate on positions Qwen reaches from the opening**. This experiment assigned better-matched follow-up credit on turn-three boards reached by Champion. That leaves a gap between the positions where the policy receives training and the ones it encounters in a full game. Save positions from Qwen’s own games, branch the same legal candidates under both followers and measure how often their preferred moves disagree as the game progresses. Hold out entire layouts, use multiple training seeds and choose the final model before scoring autonomous games.

The calibration experiment gives a second practical lesson. A better average forecast can coexist with little information about which move wins on a given board. Evaluate within-board ranking alongside forecast error and actual play.

## Uncertainty and reproducibility

Each win scores one, each draw half and each loss zero. Every estimate first averages the recorded endings per start. The 95% intervals use 20,000 paired bootstrap draws of map and campaign pairs within campaigns, keeping both seats together. They condition on the positions, sampled outcomes and trained weights. The four original layouts recur across campaigns and only two transfer layouts enter the full games. Neither the boards nor the training seeds support a broad generalization claim.

To replay without model weights, start from the project root with the package installed. The previous archive supplies the fitted calibration data and adapter identities. Verification checks legal choices, inputs, recorded scores, matched schedules, the saved parameter-change logs, the repeated crossovers and all 64 autonomous games. It does not regenerate neural predictions or gradients.

```bash
set -e
py=.venv/bin/python
out=$(mktemp -d)
unzip -q research/data/value.zip -d "$out"
unzip -q research/data/credit.zip -d "$out"
"$py" -m research.credit.panel verify --root "$out/credit" --previous "$out/value"
"$py" -m research.credit.diagnose verify --root "$out/credit" --previous "$out/value"
"$py" -m research.credit.analysis --root "$out/credit" --verify
"$py" -m research.credit.publish --root "$out/credit" --dest "$out/rebuild"
cmp docs/data/credit.js "$out/rebuild/docs/data/credit.js"
```

For fresh training on Apple Silicon, first [rebuild Guided and the six Combined checkpoints](../value/results.md#reproduce). The experiment checks the exact Guided adapter hash. Use an empty `results/credit` directory.

```bash
set -e
py=.venv/bin/python
"$py" -m research.credit.panel run
"$py" -m research.credit.diagnose infer
"$py" -m research.credit.diagnose finish
"$py" -m research.credit.learn
"$py" -m research.credit.arena
"$py" -m research.credit.repeat
"$py" -m research.credit.analysis
"$py" -m research.credit.publish
```

With weights available, `panel resimulate` regenerates the starts and all-action rollouts. Use `diagnose recompute` to regenerate Qwen choices, `diagnose resimulate` to rerun the Champion controls and endings, and `arena --recompute` and `repeat --recompute` to recompute complete games and the extra draws.
