# Clausewitz II research roadmap

**Question.** Can a player discover a plan, infer from partial observations when it has stopped working, and revise it successfully against unfamiliar opponents? The strongest result would transfer to new terrain and survive subsequent training.

This is the research plan as of 17 December 2026. The weeks below are an order of work. Progress depends on the experiments. [HANDOFF.md](HANDOFF.md) records completed runs and open decisions.

**First results.** The [adaptive benchmark](research/grand/adaptive.md) reproduced the three plan reversals and measured how the value of visible evidence changed with opponent timing. The [v3 pilot](research/grand_ppo/V3.md) exercised all four arms without reaching the offensive milestone. The [three-review study](research/grand/review.md) found that choosing a destination from a later view helped. Learning when to act gave no reproducible improvement over a review time chosen during training.

**What waiting costs.** The [Papelotte study](research/grand/window.md) found that delaying the ridge order against an early change cost 68.0 percentage points. Against two opponents whose intentions were still hidden, new reports improved both late rules. The early order already covered both cases well. It scored 89.8% overall. Even with hindsight, a rule acting on the same observations at the two available dates could earn at most 94.4% on the main panel.

**Independent assignments.** In [two new fits](research/grand/assignment.md), revising the turn-29 plan using turn-38 reports beat the strongest fixed schedule chosen during training by 14.8 and 16.8 points. Neither fit consistently beat the previous joint rule. Transfer to later changes and reactive opponents remained unreliable. The [two-choice follow-up](research/grand/pair.md) fixes the action menu in advance and tests how the value of a single contact count varies with warning time.

**A hidden reversal.** The [fresh five-turn test](research/grand/position.md) found no reliable benefit from dividing the corps. In 112 of 192 matched split-start pairs, two opponents showed identical histories but required opposite turn-38 decisions. [Short histories](research/grand/history.md) added little. A [turn-47 review](research/grand/reversal.md) opened a way to act on information that arrived after the first decision.

**Where the contacts are.** In the [spatial follow-up](research/grand/spatial.md), both training groups chose the same threshold on fresh contacts within six hexes of La Haye Sainte. With four turns of warning, it scored 94.4% against a ceiling of 60.7% for choosing among three schedules before the reversal. At six and eight turns the advantage remained positive. At zero it was exactly zero. The opening, family of opponents and time of review were specified in advance. In a separate [live credit experiment](research/grand/credit-live.md), 16 independent training pairs showed no reliable gain from paired continuations over unbranched PPO.

**What a single report misses.** The [temporary pressure test](research/grand/pressure.md) broke the 24-contact rule. In 118 of 192 pairs the same history through turn 47 called for opposite actions. [Waiting until turn 56](research/grand/reconsider.md) made a new report worth about 12 points against a player trained to act on older information at that same date. Learning the review date still gave no reliable improvement.

**Remembering a count.** A [matched test of two attack dates and two withdrawal dates](research/grand/recall.md) found a repeatable advantage from retaining the earlier count near the farm. With pressure from turn 41 and withdrawal on 52, a fall of at least 18 fresh contacts from turn 47 to 56 triggered a return to the farm. This scored 93.21% versus 85.45% for the best possible mapping from the current farm count alone on these same games. Delaying withdrawal increased the advantage over trained local rules. Moving the start had no clear effect. With two current counts, the hindsight comparison was inconclusive.

**Learning from raw reports.** On [six previously unseen attacking policies](research/grand/roster.md), adding one earlier count to ten current fields raised two linear players' scores by 2.54 and 2.73 points. [Nonlinear controls](research/grand/roster.md#nonlinear-controls-added-during-review) removed the reliable advantage on that mixture. Both quadratic fits benefited on the familiar mixture, which includes a no-attack opponent. Adding that opponent to the six attackers gave mixed results. A [visibility audit](research/grand/recall.md#what-the-drop-measures) found that the drop in sightings reflected fewer units near the farm. It could occur even with persistent attack orders.

## Next research decisions

1. **Prioritize independent plan discovery (v3.1 capacity vs. exploration result in hand).** The [scaled Grand PPO v3.1 study](research/grand_ppo/V3.md#scaled-v31-four-arm-factorial-and-separate-imitation-control--18-december-2026) (`6,700+` campaigns, unseen holdout `82009–82016`, `92001–92016` still sealed) cleanly separated representation capacity from random-init exploration on the exact same `435k`-parameter `GrandPlanPolicy(width=32)`:
   - *Separate imitation control (`bc_only` → `bc_kl_ppo`, strictly non-independent):* Verified `100.0%` waypoint legality for `staff`, reached **`47.9%` det / `42.7%` stoch** vs. `staff` (`+30.2pp` to `+37.5pp` above matched order-count controls), beat `v2.1` **`79.2%`** head-to-head, and achieved super-staff unseen holdout scores on **Austerlitz (`62.5%`, France `93.8%`)** and **Leipzig (`59.4%`, Coalition `81.2%`)** — proving compact waypoint capacity is not the bottleneck. Waterloo France (`0%` for `staff` and `BC`) remains open.
   - *Demonstration-free 4-arm matched factorial (`1,200` games / `2,400` optimizer steps per arm + `seed=137` replicate):* Even after fixing per-factor PPO clipping, normalized entropy, finite-horizon `gamma=1.0, lam=0.995` GAE, and per-`(site, side)` standardization, every random-init arm stalled at `1.0%–17.7%` vs. `staff` (near matched random controls; `0%` Waterloo France / Austerlitz France).
   - *Search-guided Expert Iteration ([Grand ExIt v4](research/grand_ppo/V4.md), [results_v4.json](research/grand_ppo/results_v4.json)):* Replacing unguided PPO with parallel public-waypoint plan search during training (`51.7% → 68.3%` compounding across 3 iters on `s42`, replicated `45.8% → 66.7%` on `s137`) broke the demonstration-free matched-control barrier on unseen `82009–82016` with **zero search at test time**: `exit_coord_s42` reached **`20.83%`** (`-3.56` margin, **`+15.6pp` over matched control**, CI `[+7.3, +24.0]`, first demo-free unseen Austerlitz France win `12.5%`), both `evo` seeds beat `v3.1` pure PPO deterministically (`+14.6pp` and `+10.4pp`, CIs `> 0`; stochastic contrasts span zero: `+2.1pp`, `-1.0pp`, `+4.2pp`), and all three demo-free ExIt models crushed 4× larger `v2.1` deterministically (`62.5%–72.9%` H2H). On the separate imitation+ExIt control, search hit **`79.8%`** overall and **`29.2%` Waterloo France score** (`96.7%` on the other 5 seats), lifting zero-search `exit_bc_super_iter2` to **`43.75%` stoch** / **`-0.56` margin** (`62.5%` on both Leipzig seats, **`90.6%` H2H vs `v2.1`**) while showing that seed-specific Waterloo France timing pivots suffer mode-averaging under stateless supervised distillation. Next independent-discovery steps: scale demo-free ExIt search/distillation with value-guided tree backup (or recurrent/policy-gradient ExIt refinement) to close the `68% → 21%` search-to-policy gap before returning to larger VLM or continual-learning runs.
2. **Test learned memory against a strong current report.** Before another scripted study, freeze a transfer mixture that includes a no-attack ridge opponent alongside unseen combinations of attack dates and corps. Report the full mixture, attackers alone, and sustained and temporary attacks separately. Give a recurrent player the sequence of ten public fields through turn 56 without selecting the farm count or turn 47 for it. Require a gain across independent fits against a capacity-matched nonlinear current-only network. Also compare with cross-validated quadratic regression, a two-report network and the frozen two-observation rule. Match training games, simulated endings and neural optimizer steps. Check whether scrambling earlier reports removes the gain while preserving the current view.
3. **Learn when to reopen a decision.** Vary which objective is threatened and include games where waiting is expensive. Offer at least two feasible review dates, including one after the last possible switch. Compare adaptive timing with the best fixed review date selected on training games. Require positive paired intervals on independent openings and unseen opponent policies. Keep the single-decision [credit pilot](research/grand/credit.md) as a control and match actual simulator turns, optimizer steps and action terms when testing a longer learned policy.

## Starting evidence

The [Grand PPO v2.1 audit](research/grand_ppo/README.md) found that the selected checkpoint beat uniform play head-to-head but scored zero as France at Waterloo and on both Austerlitz seats against staff on the eight post-selection seeds. French staff itself won zero of 128 Waterloo campaigns in [Phase 5](research/grand/phase5.md). A searched schedule won 94. The strongest scripted plan is an important control and a poor substitute for evidence of independent discovery.

Exploratory replays at `b0c5ed8` motivate two parallel experiments.

* **Representation.** On Waterloo development seeds 82001–82016, deterministic u175 issued 2,182 targeted orders without one exact objective hit. Forcing all targeted modes onto reachable objectives at inference still lost all 16 games. The Phase 5 challenger limited to four French orders won 11 and drew two. Its orders, targets and timing all differed. This leaves open whether a policy trained with waypoints or persistent plans would improve.
* **Choice under uncertainty.** On 48 historical turn-32 positions, the best of three fixed schedules scored 55.5% across eight resampled futures. Choosing after seeing each result scored 76.8%. Choosing on seven futures and evaluating on the eighth scored 56.3%. The paired difference from the observed best fixed schedule was +0.8 percentage points with a descriptive 95% interval of −4.6 to +6.4. This says little about the value of a policy trained across positions. It warns against using hindsight as a training target without checking fresh continuations.

## Experiments and decisions

| Stage | Experiment | Evidence required to advance |
| --- | --- | --- |
| Week 1 | Adaptive opponent benchmark | A pair of plans changes rank across opponents on independent seeds and fresh future draws. A player can use public evidence to improve its choice. |
| Week 2, starting in parallel | Hierarchical Grand PPO v3 | Repeated offensive wins in the previously unsolved map and seat combinations. Isolate waypoint and persistence effects in the four-arm experiment below. |
| Week 3 | Counterfactual credit assignment | Better terminal match scores than PPO at comparable simulator and optimization cost. Include the cost of all alternative continuations. |
| Week 4 | Adaptation during play | At least ten percentage points over the strongest preselected fixed plan on a fresh opponent mixture, a positive paired interval, and a measurable loss when histories are shuffled. Replicate across training seeds. |
| Week 5 | Strategic reasoning and vision | Compare Qwen to the compact controller on the same actions and information. Test intact, blank, shuffled and misleading maps plus text-only and shuffled histories. Require an added benefit in full campaigns. |
| Week 6 | Transfer and continual learning | Test unseen opponents, Austerlitz and Leipzig in both seats. Measure retention and positive backward transfer on identical evaluation panels after each stage. Compare naive, replay, prior KL and both with continuous optimizer state. |

### Find a decision worth learning

Start with a common French opening, a fixed decision turn and multiple legal continuations. Vary Coalition priorities, review intervals and unannounced changes. Freeze the strongest fixed plan, a public observation selector, and each opponent's preferred plan using only the fit split. The last comparator has access to the opponent identity and measures how useful it would be to know it. At a single decision time, a clock-only policy reduces to a fixed plan.

Check the same plan pair against the same opponents on fresh seeds. Compare the public selector against the fixed plan and a within-seed permutation of histories. If even the informed comparator fails, vary the plan library and opponents. If only the informed comparator succeeds, inspect what a player can actually observe. Reserve entire opponent families for a later transfer check. A selector over scripts can demonstrate adaptation. Independent discovery requires a separate run without script labels, winning schedules or demonstrations.

### Train the four v3 arms

| Destination space | Reconsider each turn | Persistent plans |
| --- | --- | --- |
| Reachable hexes | Spatial control | Persistence effect with the original target space |
| Public waypoints | Waypoint effect alone | Test the interaction of both changes |

Give each arm the same public order history, per-corps assignments, pending deliveries and readiness signals. Use the same four-order cap, training starts, map and seat mixture and evaluation rules. Record actual orders, empty turns, durations and interruptions. Match realized order counts in random controls. Compare against scripted search and a separate imitation baseline. Allow no hidden state or simulator calls for the deployed policy.

### Attribute credit and test transfer

Restore a common training position and try alternative actions under paired future randomness. Learn the difference in eventual returns, with the same continuation policy. Evaluate the choice on unused draws. Compare compute-matched unbranched PPO and uniform branching with adaptive branching. Report complete games under the learned policy as well as decision-level metrics.

For transfer, score preselected checkpoints against opponents and map layouts excluded from fitting. Compare public history, current observation alone, clock alone and shuffled history. Record the cost of adapting and performance on the original tasks. Only return to large VLM and continual-learning runs after the compact learner demonstrates a reproducible advantage over the controls.

## Evaluation contract

* Score a win as 1, a draw as 0.5 and a loss as 0. Report wins, draws, losses, score margin and loss of organization separately. Keep the campaign rules unchanged.
* Separate simulator seeds, training initialization seeds and future randomness. Keep all sibling branches from a single position in the same split. Resample entire seed clusters for paired intervals. Report uncertainty across independent training runs separately.
* Use development and designated training subpanels for screening. Freeze the candidate set, model, decoding mode, budget, opponent mix and analysis before confirmation. **Keep 92001–92016 sealed** until that point. A previously inspected panel is development data for subsequent work.
* For new sequence archives, use gzip-compressed JSON (`.json.gz` via `node:zlib`). Check the decoded records against the original data and keep the existing JSON readers working. Keep machine-specific timing files local.
* Release configurations, seed lists, code fingerprints, per-game records and negative results. A smoke run establishes that the training path works. A breakthrough claim requires independent replication and transfer.

Methodological references include [The Option-Critic Architecture](https://arxiv.org/abs/1609.05140), [Counterfactual Rollout Replay](https://arxiv.org/abs/2609.33875) and [Selectable Headroom](https://arxiv.org/abs/2610.37196).
