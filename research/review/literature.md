# Which move would a later version of the same player want to remember?

**Clausewitz-RL literature and research strategy · 12 December 2026 · Project revision [8dc17e8](https://github.com/EviLore/clausewitz-rl/tree/8dc17e8)**

[Project review](README.md) · [A. Evaluation](#a-when-do-better-decisions-produce-worse-agents) · [B. Continual replay](#b-when-should-a-learner-revise-old-move-values) · [C. Visual game learning](#c-what-can-a-visual-player-learn-through-continual-experience) · [First study](#the-first-study-to-run)

## Recommendation

Use **A as the measurement study, B as the main research hypothesis and C as the public demonstration**. Begin with successive checkpoints we already have. The first decision is whether changes in follow-up ability create enough *reproducible, consequential changes in the ranking of moves* to warrant a new replay method. A renderer redesign can wait for that result.

| Direction | Already well covered | Best opening I found | What would weaken the case |
| --- | --- | --- | --- |
| A. Better decisions, worse agents | Distribution shift, expert follow-up bias, rollout choice, misleading local scores | Measure how often the choice of follow-up player changes which checkpoint a benchmark would select, then measure the cost in autonomous games | The same checkpoints win regardless of the follower, or all differences vanish on fresh draws |
| B. Evolving action values | Returning to saved states, regenerating targets, current-policy replay, selective rehearsal | Distinguish moves that gain value as a skill develops from moves that lose value as a skill disappears. Test whether these cases benefit from different replay updates | Apparent changes are mostly estimation noise, or simple uniform refresh performs equally well at equal cost |
| C. Visual mastery | Long-horizon visual RL, strategic game benchmarks, multimodal grounding diagnostics | Test whether a compact visual learner retains the ability to **profit from particular visual facts** as campaigns change, with information-matched controls | The gain survives removing the relevant pixels or is explained by richer inputs alone |

This is a targeted narrative review. I searched the RL, imitation-learning, planning, continual post-training, chess, multimodal and game-agent literatures for conceptual and experimental overlap. I checked primary records, and method sections for the closest comparisons. Links to arXiv identify the version consulted and do not imply peer review. The proposed openings are hypotheses about the literature, not priority claims. The study designs below are proposals. The project measurements come from existing archives.

## A. When do better decisions produce worse agents?

### What is already known

| Closest work | Implication for the paper |
| --- | --- |
| [DAgger, AISTATS 2011](https://proceedings.mlr.press/v15/ross11a) | A learner changes the states it will encounter. Collecting examples in states visited by the learner is an established remedy. |
| [AggreVaTe, Ross and Bagnell, pp. 5–6](https://arxiv.org/pdf/1406.5979#page=5) | The paper gives a strikingly similar failure. An expert prefers a difficult shortcut that the learner cannot reliably complete. The expert's estimate of future cost can make the wrong first action attractive to the learner. |
| [LOLS, ICML 2015](https://proceedings.mlr.press/v37/changb15.html) | Separates the policy reaching a decision from the one completing a trajectory. It studies mixing reference and learned continuations. This is a necessary training baseline if we optimize who follows up. |
| [Rewarding Progress, §3–4](https://arxiv.org/abs/2410.08146) | A reasoning step can be scored using a different model to finish the solution. A weaker evaluator can sometimes supply useful training signals. Matching the learner is an empirical question. |
| [Improving Human Performance with Value-Aware Interventions, 2026](https://arxiv.org/abs/2604.14465) | The closest game precedent. Chess assistance accounts for what the recipient can do after a recommendation. The authors report simulations and a 20-player, 600-game human study. |
| [Rome Wasn’t Built in One Turn, §§5–6, 2026](https://arxiv.org/pdf/2610.41264#page=5) | Freeciv positions are saved, branched and evaluated through later play. A learned judge supplies training rewards, and the agent is evaluated from held-out starts. Branching a strategy game and showing that a proxy can mislead both have direct precedent. |

### What Clausewitz can add

The [six-stage experiment](../value/results.md) produced a particularly useful contradiction. Combined gained 7.81 percentage points on isolated probes yet lost 26.56 points against its parent in paired autonomous play. The initial probes and autonomous games used different panels. The stronger illustration is the exploratory **same-opening handoff curve**. Combined went from +3.91 points relative to Guided after one move to −11.33 after ten and −26.56 over the full game.

Three questions must stay separate.

1. **Which positions did the model reach?** Save states reached by Champion, Guided and the learner, and run every candidate checkpoint on every bank. Differences across banks describe sensitivity to where decisions are measured.
2. **Which first move was useful?** On the exact same state, force two legal choices, then give each to both followers. For each follower compute the score difference between the choices. Subtract those two differences. A uniformly poor follower can hurt both moves without changing their relative value.
3. **Would the evaluation choose the wrong model?** Use a development bank to select among several frozen checkpoints by one-move score, short self-continuations, mixed continuations and autonomous validation. On independent full games, report the paired cost of each selection relative to the checkpoint selected by autonomous validation. Avoid picking an oracle winner on the final games.

This third question is the strongest candidate contribution for A. A simulation budget matters. A cheap benchmark that ties full-game selection at a fraction of the cost is also a useful result. Compare policies at matched inference cost, report ordinary rank correlation as a secondary measure, and count independent training runs separately from snapshots within a run.

### What a closer read of our crossover shows

I compared the [initial draw](../credit/results.md) with the average of the three fresh draws, keeping the 32 starting positions fixed. Ten starts had identical first moves. Among the 22 disagreements, two originally favored the Combined pick with Champion following and the Guided pick with Combined following. Only one retained that pattern in the fresh average.

| Course position | Initial pick advantage under Champion / Combined | Fresh average under Champion / Combined |
| --- | ---: | ---: |
| 7 · Leipzig | +100 / −100 points | +33.33 / −50.00 |
| 25 · Austerlitz | +25 / −25 | −25.00 / +8.33 |
| 16 · additional opposite reversal | 0 / −75 | −8.33 / +16.67 |

Here each number is the Combined pick’s score minus the Guided pick’s score. These are the three positions with a strict reversal in either comparison. The three fresh draws together gave a mean interaction of **−5.08 points** across all 32 starts, with a paired interval of −13.28 to +2.08. We selected these examples retrospectively. The repeats share the original boards and do not constitute a new map sample. Run `.venv/bin/python -m research.review.reversals` to [recompute the table](reversals.py) without model weights.

The demonstration is valuable precisely because one vivid example persisted and another changed direction. It tells us to separate discovery from confirmation. Crucially, **the two followers were Champion and Combined**. This experiment does not show that a single learner's replay targets became stale over its own training history.

## B. When should a learner revise old move values?

### What is already known

An observed terminal reward is a historical fact. Its relevance to choosing a move today depends on what the player will do afterward. A learner can revisit a saved transition, recalculate a value estimate, generate a new trajectory, or rescore a fixed set of alternatives. Those operations address different questions.

| Prior work | What it already does | What to distinguish here |
| --- | --- | --- |
| [Rollout Sampling Approximate Policy Iteration, 2008](https://link.springer.com/article/10.1007/s10994-008-5069-3) | Allocates simulations to learn action preferences under a policy | Sampling competing actions efficiently is established. The proposed outcome is how the preference changes across checkpoints. |
| [Q-filter, §IV.C](https://arxiv.org/pdf/1709.10089#page=4) and [CLEAR, NeurIPS 2019](https://arxiv.org/abs/1811.11682) | The former gates demonstration cloning by estimated action quality. The latter combines replay, on- and off-policy updates and imitation to maintain performance. | Compare against both value-gated imitation and preservation of prior behavior. |
| [LiDER, 2021](https://arxiv.org/abs/2009.13736) | Restores a past simulator state, plays with the current policy and admits better trajectories to memory | This directly anticipates our initial refresh proposal. Include a refresh-only-when-better baseline. |
| [MuZero Reanalyse, 2021](https://arxiv.org/abs/2104.06294), [EfficientZero, §4.3](https://arxiv.org/pdf/2111.00210#page=6) and [ReZero](https://arxiv.org/abs/2404.16364) | Improve old targets via planning, reduce reliance on stale multi-step returns, and accelerate periodic reanalysis | Generating newer targets and controlling their cost have extensive precedent. Our simulator can directly score the same alternatives under old and new followers without relying on learned dynamics. |
| [The Phenomenon of Policy Churn, NeurIPS 2022](https://arxiv.org/abs/2206.00730) | Measures rapid changes in a policy’s preferred action | A model changing its mind is distinct from a change in the returns obtained by forcing each action. Log both. |
| [Continual Reasoning Gym, Fig. 7, 2026](https://arxiv.org/pdf/2608.18574#page=8) | Compares reuse of old trajectories against generating new responses to old prompts with the current policy | Even the basic stale-versus-fresh comparison exists in continual reasoning. Keep the first action fixed to isolate the value of the continuation. |
| [Policy Improvement-Guided Replay, November 2026](https://arxiv.org/abs/2611.25989) | Selects historical prompts using changes in response likelihood, then replays them with the current VLM policy | A close competitor for memory selection. Keep admission and target revision separate in the first experiments. |
| [Replay under dynamics shift, 2026](https://arxiv.org/abs/2609.18167) | Asks when replay becomes harmful after physical dynamics change | Restore the original rules and opponent for every old board. The variable of interest is internal change in the learner. |

### A more discriminating hypothesis

**Refreshing a move's value can help an agent exploit a new skill or teach it to avoid a skill it has forgotten.** The latter may be rational for today's game yet harmful to recovery. The following numbers are illustrative expected scores, not measured results.

| Same old choice between A and B | Old A | Old B | Current A | Current B | What changed? |
| --- | ---: | ---: | ---: | ---: | --- |
| New option became viable | 60% | 40% | 60% | 75% | B improved by 35 points |
| Previously good continuation deteriorated | 60% | 40% | 25% | 40% | A declined by 35 points |

Both cases move B's advantage from −20 to +15 points. A system trained only on the new ranking gets the same instruction in each case. Only the second offers evidence of a lost capability worth trying to restore. A decline in one branch can also be noise or a trade-off. Call it a **candidate for recovery** until an intervention restores performance.

For each saved state and fixed first action, estimate expected terminal score under the checkpoint that collected it and a later checkpoint. Measure the absolute change for each action as well as the change in their difference. Classify ambiguous, tied and mixed cases separately. Keep both improvements and regressions, even when the preferred action stays unchanged.

**A critical distinction for our archives.** The [six-stage labels](../value/sample.py) used Champion to finish candidate moves. A fixed Champion target can remain accurate for Champion while becoming inappropriate for Qwen. Rebuild both Qwen estimates from the saved position, first with the collection checkpoint and then with the later checkpoint. Comparing the archived Champion return directly with the later Qwen return would confound a change of player with learning over time. The [three-wave learner](../credit/learn.py) did use its own follow-ups in one arm, but depths changed across waves. Hold depth fixed within every old-versus-new comparison.

### A controlled test of the mechanism

1. **Detect changes.** Use a training-only bank with frozen candidate lists, original campaign rules and a fixed opponent. Include a random sample alongside disagreements. Branch both actions under the original and current follower using paired randomness. Create a noise control by comparing independent simulations of the same checkpoint. Use fresh streams to confirm screened changes. Keep the full policy's information state consistent on restoration, including history if memory is introduced. Report exact simulator-state results separately from results averaged over different hidden states compatible with a player's observation.
2. **Establish that revising matters.** Select an action using the stored estimates and another using updated estimates. Evaluate both on independent streams with the current follower. Measure the score cost of using the stored choice, including zeros for unchanged decisions. A common rise or fall in all move values can affect calibration while leaving this cost at zero.
3. **Test recovery.** When the previously successful branch deteriorates, compare training on the revised first-move preference with rehearsing later states from the old successful continuation. Re-evaluate both branches after training. If later-state rehearsal restores A, re-estimate which choice is best. Never force the old choice just because it was once successful.
4. **Test continual performance.** Compare no replay, fixed uniform replay, uniform refresh, improvement-only refresh and the proposed split between refresh and downstream rehearsal. Include a budget control that spends the same extra compute on new examples. Match memory, candidate access, update counts and simulator calls. Report accelerator time and retained checkpoint storage separately. Give the uniform comparator access to the same saved continuation data.
5. **Choose by outcomes.** The primary result should be retained autonomous score on earlier campaigns at a fixed budget, with a prespecified acceptable loss on the newest campaign. Also report recoverability, forward transfer, full-game strength, and how often estimated reversals survive confirmation. Evaluate multiple training seeds and campaign orders. Separate the memory used for training from the independent test bank.

The key control is **uniform refresh with an equal budget**. If it performs just as well, the case for a special replay algorithm is weak. If reliable preference changes are rare, the more valuable result may be a practical bound on when refreshing is worth its cost.

## C. What can a visual player learn through continual experience?

### What is already known

| Closest work | Implication for the paper |
| --- | --- |
| [DeepNash](https://arxiv.org/abs/2206.15378) and [TextCraft](https://arxiv.org/abs/2611.41328) | Specialists have learned complex imperfect-information games, and text interfaces already support an agent controlling a whole side. These are complementary comparison points for specialization and modality. |
| [VS-Bench](https://arxiv.org/abs/2506.02387) and [RTSGameBench](https://arxiv.org/abs/2606.18950) | Multi-agent visual strategy evaluation, full games and targeted diagnostics are established. A new environment needs to isolate something beyond game complexity. |
| [Seeing Without Understanding, ICML 2026](https://proceedings.mlr.press/v306/jin26a.html) | Separates localization, applying rules and predicting what follows. The present project's column-seven result belongs within that broader pattern. |
| [Odysseus](https://arxiv.org/abs/2605.00347) and [Vision-Zero](https://arxiv.org/abs/2509.25541) | Long-horizon VLM training with a lightweight turn-level critic and competitive visual self-play both have precedents. Odysseus is especially useful as a recipe to test, although its environment differs substantially from ours. |
| [Same Reward, Different Skills](https://arxiv.org/abs/2610.01908) and [Seeing is Not Necessary](https://arxiv.org/abs/2612.06700) | Gains on tests with images can survive training without informative images. Include the blind-training control even if removing pixels at evaluation hurts. |
| [Hidden Forgetting in Continual Multimodal Learning](https://arxiv.org/abs/2607.02020) | Stable answer accuracy can mask changing reliance on evidence. A game supplies an additional outcome, the measurable cost of losing useful evidence. |
| [Simple Recipe Works](https://arxiv.org/abs/2603.11653) and [RL Forgets!](https://arxiv.org/abs/2607.04364) | Sequential low-rank adaptation can be strong in embodied tasks while continual multimodal reasoning still exhibits forgetting. Treat the need for extra memory as a testable property of the task. |

### A test worth doing even if Champion remains stronger

Ask **which visual facts actually earn game points, and whether those gains survive later campaigns**. This extends the [original grounding plan](../visual-grounding.md) to autonomous actions and makes it possible to distinguish retained perception from retained competence.

We already have a [transfer result](../transfer/results.md) of +9.22 points over Original across 240 starts on the 15 layouts held out at that time. It bundles representation, augmentation and teacher guidance and covers at most three moves. The [coverage audit](README.md) found that two active piece types missing from direct training accounted for 482 of the latest learner's 900 decisions. These limitations can explain poor autonomous play even when a short-horizon probe improves.

1. **Equalize information.** Document which fields are publicly available. Give the structured learner, small image network and Qwen the same facts and legal actions. Keep the current Champion as an external reference since its [structured inputs](../../clausewitz/obs.py) differ from the [visual representation](../transfer/learn.py). Any advantage from accessing additional hidden information must be reported separately.
2. **Separate representation from coverage.** In a small factorial study, cross the current and richer renderer with narrow turn-three training and broad trajectory sampling. Fix the source of the trajectories in this comparison. Then compare broad expert and learner positions. Count examples by phase and active type. Control for training updates, simulation and teacher access.
3. **Isolate a visual fact.** Create paired legal game states that differ in one permitted observable fact, such as the active piece's visible condition. Match prompt, legal options, orientation and other input cues. Check for indirect leakage through the mask. For each true state, compare the return of the action chosen from the correct image against the action chosen from the paired image. Keep the follower fixed for the causal comparison and repeat with autonomous play. Identical choices contribute zero. Include counterexamples where the fact should not matter.
4. **Measure retention.** Repeat before and after each campaign with fresh states. Train a sibling with the informative pixels masked, restoring real images for both at test. Track three outcomes separately, namely visual discrimination, the score contribution of correct visual information, and full-game score. If informative vision no longer earns points but gameplay stays strong, test whether a nonvisual shortcut has replaced it.

For a claim about *autonomous mastery*, require a locked full-game test against multiple opponents, paired controls, new training seeds and independent layouts. For a claim about *the value of vision*, the primary comparison is the paired gain from correct evidence and how that gain changes across campaigns. A model can lose to Champion and still teach us something important about visual learning.

## The first study to run

**One pilot serves A and B.** Freeze the existing visual interface and use the [six-stage Combined lineage](../value/learn.py). The starting Guided player and the two new three-wave learners are useful secondary checks. Never treat siblings as a time series or checkpoints as independent training seeds.

- **Two position banks.** First reconstruct actual old training examples at their collection checkpoints and retain the original move candidates. For stage one the collector was Guided, before the first update. Separately reserve new positions across phases, piece types, both seats and campaigns for testing generalization. Track whether positions came from Champion or Qwen.
- **Three distinct measurements.** Compare old and later followers on the same move pair to measure change over training. Cross Champion and the learner to measure expert bias. Repeat an unchanged follower on fresh draws to measure noise. Keep opponent, rules, legal options and original campaign constant. Include random positions as well as likely disagreements, reporting the strata separately.
- **Feasible first pass.** For example, 64 positions × 2 forced moves × 2 checkpoints × 4 independent streams × up to 9 friendly decisions gives a ceiling of 9,216 learner follow-up decisions for a single checkpoint comparison. This excludes the noise control, Champion endings, confirmation and full games. This is a cost illustration, not a powered sample size. A short handoff estimates a bounded-horizon effect. Confirm a subset through game end.
- **Protect against false discoveries.** The four streams must diverge before the forced move. Endings sharing one preceding trajectory do not give independent evidence about that trajectory. Lock candidates before scoring. Confirm flagged changes on fresh streams, and audit a random sample of unflagged states. Cluster by source game, keep paired seats together and estimate between-training-seed variation in the eventual trial. Use the pilot to choose an effect worth paying for and a sample size before testing.
- **Check generality cheaply.** Construct a small two-step game where either a new skill raises one branch or interference depresses the other. Verify the estimator against exact returns. Then try a second simulator such as [OpenSpiel's Leduc poker](https://openspiel.readthedocs.io/en/latest/games.html) with a fixed opponent and a controlled sequence of training tasks. Validate the mechanism with small policies before paying for repeated Qwen runs.

| Pilot outcome | Research decision |
| --- | --- |
| The wrong follower regularly selects the wrong checkpoint, but old move rankings remain useful | Lead with A and publish a benchmark selection study. |
| Updating old rankings saves points beyond the same-policy noise control | Proceed to B. Test unconditional refresh before any selective method. |
| Downstream rehearsal restores old choices and outperforms unconditional refresh at equal cost | The strongest case for a distinct B contribution. Replicate on an independent environment and training seeds. |
| Little evidence of either effect | Report the negative result. Prioritize C's coverage and information controls. |
| Gains depend on distinctive visual evidence and survive continual training | Develop C as a standalone study of retained visual competence. |

**Proposed research question**

When an agent changes its mind about a past decision, has it learned a better way to play, forgotten how to finish the old move, or simply sampled a different outcome?
