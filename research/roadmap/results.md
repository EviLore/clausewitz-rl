# Does better map reading produce a stronger player?

**The projector learned the visual task. The strongest opponent still won more games.** Training the layer that connects vision to language took Qwen3.5 from 40/64 to 64/64 correct routes. That raised its score against TacticalBot from 60.64% to 63.28% with Champion executing orders. Against Qwen3-4B GRPO, the original challenger went 15–17 and the projector went 13–1–18 in a separate exploratory test. Neither established superiority.

The clearest clue comes from the nine route errors the projector corrected against the incumbent. Seven game outcomes stayed the same, one win became a draw and one win became a loss. The model learned exactly what we rewarded. Choosing the open passage was only weakly connected to winning.

[Research roadmap](../visual-grounding.md) · [Follow-up protocol](protocol.md) · [Initial training study](../grounding-results.md) · [JSON evidence](../data/roadmap-logs.zip) · [Per-campaign scores](../data/roadmap-stages.csv)

![Head-to-head score intervals and route accuracy versus game score](../data/roadmap.png)

Left, the challenger plays each listed opponent with a marked map and a gray control. Bars are 95% bootstrap intervals for the marked score. The dashed line is even play. Right, an independent panel compares route accuracy with the score against TacticalBot using Champion as the executor. The two panels use different opponents.

## Stage 5 · Locked head-to-head test

We committed to the previous development winner before starting this experiment. The challenger is Qwen3.5-4B with the seed-42 sequential language adapter and the same two-sector interface used in [the earlier holdout](../grounding-results.md#held-out-results). It chooses one pregame order, held throughout. Every player uses the same Champion PPO weights. The role-specific generators start from the same seeds across both seats and image conditions. Gray replaces only the challenger's image.

The text incumbent uses its original Qwen3-4B Base-KL GRPO adapter and gets a detailed briefing every friendly turn. The frozen map-and-text player also issues a new order each turn. Both are free to choose from the full order vocabulary. These games compare complete systems with different information, decision frequencies and costs. The frozen route opponent isolates the adapter change more directly.

| Opponent | W–D–L | Challenger score | 95% interval | Gray score |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B GRPO | 15–0–17 | 46.88% | 31.25–62.50% | 40.63% |
| Frozen Qwen3.5, map and text | 15–0–17 | 46.88% | 31.25–62.50% | 50.00% |
| Frozen Qwen3.5, route interface | 16–0–16 | 50.00% | 37.50–65.63% | 43.75% |
| Champion alone | 15–1–16 | 48.44% | 40.63–56.25% | 51.56% |
| Fixed center order | 14–0–18 | 43.75% | 28.13–59.38% | 37.50% |

The primary interval for score minus 50% was **−18.75 to +12.50 points**. The predeclared superiority test failed. Against the incumbent, the map gained 6.25 points over gray (interval 0 to 12.50). Both extra wins came from Schwerpunkt. Against Champion alone the marked score was slightly lower than gray. Recoloring visible pieces left the incumbent score unchanged. On the same 32 inputs, reversing the instruction to choose the sector *without* a passage changed eight decisions. Only seven inputs got both rules right. An agent that can use the diagram can still fail to condition its choice on the instruction.

The effective sample is 16 independently seeded natural river boards, four per campaign, each played from both seats. We resampled worlds within campaign with 20,000 replicates. Draws count as half. We replayed all 320 marked and gray game records from saved orders, plus color controls. Identical decisions reused deterministic simulator branches. All 319 incumbent orders parsed in the primary matches. The free-form frozen vision opponent had three invalid orders out of 332. Those games retained parser fallback behavior. We make no strength claim about sites without a unique open candidate.

## How the other stages support that test

### Stage 0 · Integrity

The [original audit](../visual-grounding-audit.md) and [corrected baseline](../phase0-results.md) cover the temperature, sampled likelihoods, duplicate rewards, rollout horizon, checkpoint restoration, seat pairing and neuron reset bugs. The frozen baseline replayed all 32 games. The present follow-up checks the actual incumbent and executor files by digest and verifies the selected adapter against the earlier selection lock. Unchanged historical logs remain separate.

### Stage 1 · Frozen perception and action leverage

The [32-pair diagnostic](../grounding-results.md#frozen-perception-and-play) measured the original board, a mask, a color intervention, gray, detailed text and reduced text. The original board gave 32/64 factual answers correct. Reversing a worked example flipped 14 of 16 free-form orders. The simplified two-answer protocol scores both label assignments and removes tactical examples. It measures a narrower skill.

The new river panel uses 16 controlled sibling pairs and 16 pairs of independently generated ordinary boards. In controlled pairs only the crossing mask changes. Ordinary pairs vary the rest of the board too. We report them separately in the logs. Eight shared simulation seeds score each action on each layout for both Champion and Doctrine-conditioned PPO against TacticalBot. Every condition is scored by the same outcome table. The executor sees structured board features even when the high-level model receives gray.

| Duration of guidance | Frozen matching advantage with Champion | With Doctrine-conditioned PPO |
| --- | ---: | ---: |
| First friendly turn | +0.20 points | +0.39 points |
| Three friendly turns | +2.54 points | +1.17 points |
| Entire game | +1.95 points | +2.34 points |

The matching advantage V subtracts the result of exchanging the two image-conditioned choices. On Champion, the 95% interval for the full-game advantage was −0.20 to +4.69 points. The difference from one turn was +1.76 points (−0.39 to +4.20). The earlier 6.45-point result on new crossing widths did not recur at that size. These data support neither a guaranteed advantage nor a monotonic effect of duration.

The frozen model scored 60.64% with Champion. An oracle that simply identified the open sector scored 63.28%, fixed center 59.67% and neutral Champion 59.77%. The oracle has perfect geometric information but no knowledge of which sector wins a particular rollout. There is limited room here for improved recognition alone to raise score.

### Stage 2 · Isolating the training data

The earlier unpaired comparison had merely reshuffled the same examples. The new ordinary arm draws separate procedural worlds from each of the two natural river sites. It matches the counterfactual arm's campaign, seat, offered sectors and label frequencies. Only the counterfactual arm fixes the background within a pair. Both consumed 20,672 prompt tokens, 32 updates and exactly the same action budget. The gray arm has identical observations with opposite labels, making its expected gradient analytically zero. No adapter tensor moved in that control.

With Champion, both real-image training conditions improved from 40 to 44 correct choices out of 64. The balanced arm's improvement was +6.25 points (paired interval +1.56 to +12.50). Its matched game score S rose by just 0.10 points (−0.78 to +1.27), and V moved by −0.10 (−0.78 to +0.59). The gray training control stayed at the frozen values. Training on paired backgrounds showed no clear advantage. On synthetic pairs, S fell from 57.23% to 56.84%. On ordinary pairs it rose from 64.06% to 64.65%. The frozen model answered 64/64 correctly with an explicit text description of the opening.

The new training objective rewards choosing the public opening. The policy gradient sums over both legal answers exactly. Training used no game outcomes. This isolates visual learning in a contextual bandit. The [earlier terminal-reward comparison](../grounding-results.md) addresses learning from play. Both are narrower than generating a sequence of orders freely.

### Stage 3 · Continual retention

The bounded reservoir retains four earlier pairs per campaign, including input provenance, prompts, RNG state, visibility and legal actions. Stored descriptors regenerate the exact pictures. The scorer checks image and prompt hashes, and the policy scores both actions again at retrieval time. Each replay condition replaces six of 32 updates. A full serialized reservoir took about 59 KB, excluding simulator code and weights. The earlier design and the priority rule are documented in the [protocol](protocol.md).

Uniform replay and fresh draws reached 45/64 correct. The fresh comparison drew independent states with the same campaign, seat and offered flank. Prioritized replay selected the greatest decrease in correct-route probability among the available earlier pairs. In three of its six draws even the largest decrease was negative, meaning every available candidate had improved. This limits how much the priority rule could help.

Holding the six uniform draws fixed, increasing base KL from 0.10 to 0.25 reduced realized training KL from 0.01683 to 0.01566. The penalty grew from 0.26% to 0.60% of summed expected reward. Both the stronger anchor and prioritized replay got one extra route right. Neither increased S. The present objective uses an exact two-action distribution and a frozen base reference. These values cannot be compared directly with free-form token-level KL.

![Two versions of board 92019 and the scores for the selected orders](../data/route-example.png)

Only the crossing mask differs between these two versions of board 92019. The frozen model chose center on both. The prioritized replay model switched to east on the right. With Champion, both orders won five of eight games on that version. Across 64 boards, prioritization corrected six decisions relative to frozen and introduced no new errors. One correction increased game score, two lowered it and three left it unchanged. The net gain was half a point across 512 game outcomes.

To measure forgetting, we compare each of the first three campaigns immediately after learning it and at the end. For sequential language LoRA, mean earlier-campaign S and V each changed by −0.26 points (−0.78 to 0). Route accuracy rose by 2.08 points and the mean probability assigned to the right answer rose by 3.93 points. That probability rose by 4.31 points with uniform replay and 4.31 with fresh states. Reversing the order gave 45/64 correct. Changing the optimization seed from 42 to 43 gave 46/64 versus 44/64. Both changes left Champion score unchanged. The two seeds use the same training worlds, so the range describes initialization and ordering sensitivity only.

The [protocol](protocol.md) requires a 95% interval for the change in S within ±3 percentage points and a decline in V of at least five points with its upper bound below zero to count as hidden forgetting. Distillation is conditional on that V decline or an average loss of at least five points in correct-route probability. The campaigns share a single visual rule, which makes interference difficult to elicit. Format validity is 100% by construction because we always choose one of two legal actions.

### Stage 4 · The full visual projector

The projector converts the vision network's features into inputs for the language model. We first trained [low-rank adapters on each side, together and separately](../grounding-results.md#where-did-the-confidence-gain-come-from). With both adapters the earlier study reduced Brier loss from 0.138 to 0.087. Swapping early and late components showed a contribution from both. That confidence gain warranted the full-merger test despite unchanged top-choice accuracy.

We unfroze all six BF16 tensors of the final merger and froze the rest of Qwen3.5. We chose a learning rate after four updates on training examples, restoring the base before each probe. On eight separate calibration pairs the mean probability of the correct choice was 60.40% at 0.000001 and 94.31% at 0.00001. We used the latter for a fresh 32-update run. The two projection matrices, both biases and the normalization bias changed. The normalization scale ended at its initial value. The saved seed-42 weights reproduced the decisions on reload.

**This was the largest improvement in perception.** At initialization and after each campaign, the model got 40, 63, 64, 64 and 64 routes right out of 64. Both members were right on all 32 pairs at the end, up from eight pairs initially. Changing piece colors preserved 64/64. Gray reduced accuracy to 32/64 and Champion score to 59.47%. Mean KL reached 0.46189, much higher than for language LoRA. This comparison changes parameter count, placement and learning rate. It cannot identify which factor accounts for the difference.

- With Champion, 12 of the 24 corrected choices improved game score, eight hurt it and four had no effect. Relative to frozen, **S increased by 2.64 points** (95% paired interval +0.49 to +4.98). The changes were +2.54 on controlled pairs and +2.73 on ordinary pairs. Swapped score rose by 0.20 points. V increased by 2.44 points (−1.27 to +6.35).
- With Doctrine-conditioned PPO, S increased by 1.56 points (−1.56 to +4.69). V rose by 4.88 points (+1.76 to +8.40), driven in part by a 3.32-point drop on swapped images. Matching can look more useful because misleading the model becomes more costly.
- Average earlier-campaign accuracy, S and V were unchanged from the post-training checkpoint of each campaign. This held separately for controlled pairs and ordinary boards. Perfect accuracy leaves little room for replay to improve this result.

These comparisons are exploratory. The intervals resample the 32 pairs within four campaigns and keep the eight simulator draws with their parent layout. They capture variation over these positions, exclude optimizer randomness and have no correction for testing multiple methods. A perfect score here establishes success on two specific marked crossing patterns. It does not establish general map reading.

### Does it transfer?

After the first promising checkpoint we added an [exploratory follow-up](protocol.md#exploratory-projector-follow-up). It uses the final seed-42 merger, regardless of which checkpoint looks best. These inputs had been evaluated in earlier comparisons and were held out of projector training.

| Test | Frozen | Locked language adapter | Full projector |
| --- | ---: | ---: | ---: |
| Changed widths, river | 24/32 | 25/32 | 32/32 |
| Changed widths, cliff | 30/32 | 31/32 | 32/32 |
| Natural match boards, choose open passage | 22/32 | 23/32 | 32/32 |
| Same pictures, choose sector without a passage | — | 15/32 | 28/32 |
| Both instructions correct | — | 7/32 | 28/32 |

The first two rows use identical image and prompt hashes across the three models. Most of the improvement came on rivers. The frozen model was already strong on cliffs. On natural boards, changing the yellow markers to white and updating the legend gave 30/32. Removing the image gave 16/32. All four reversed-instruction errors occurred on split openings with the eastern flank offered. The same text can elicit different choices from different layouts, and the same layout can elicit different choices from different rules. The test still uses a deliberately simple schematic.

**Against the incumbent the projector went 13–1–18**, a score of 42.19% (26.56 to 59.38). The difference from the locked challenger was −4.69 points (−10.94 to 0). All nine changed orders corrected route errors. Seven preserved the outcome, one turned a win into a loss and one turned a win into a draw. We used identical simulator branches for identical orders and generated eight additional branches. All 290 incumbent orders in this comparison were valid. These are the same 16 worlds as the original head-to-head test. This exploratory result establishes no superiority for either adapter.

## Comparing all configurations

The following results use the common river panel against TacticalBot, with orders active for the full game. S is the percentage score under the matching image. V is the difference from swapping the two choices within each pair, in percentage points. “Both” counts pairs with two correct decisions. Every row uses a marked map at evaluation, including the model trained on gray.

| Method | Correct / 64 | Both / 32 | Champion S | Champion V | Doctrine S | Doctrine V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 40 | 8 | 60.64% | +1.95 | 40.82% | +2.34 |
| Sequential, seed 42 | 44 | 12 | 60.74% | +1.86 | 41.80% | +3.32 |
| Ordinary maps | 44 | 12 | 60.74% | +1.86 | 41.80% | +3.32 |
| Gray training | 40 | 8 | 60.64% | +1.95 | 40.82% | +2.34 |
| Uniform replay | 45 | 13 | 60.74% | +1.46 | 41.80% | +3.12 |
| Fresh earlier states | 45 | 13 | 60.74% | +1.86 | 41.60% | +3.32 |
| Prioritized replay | 46 | 14 | 60.74% | +1.46 | 41.60% | +3.12 |
| Uniform replay, KL 0.25 | 46 | 14 | 60.74% | +1.46 | 41.60% | +3.12 |
| Mixed campaigns | 46 | 14 | 60.74% | +1.46 | 41.60% | +3.12 |
| Sequential, seed 43 | 46 | 14 | 60.74% | +1.46 | 41.60% | +3.12 |
| Reverse, seed 42 | 45 | 13 | 60.74% | +1.46 | 41.80% | +3.12 |
| Full merger, seed 42 | 64 | 32 | 63.28% | +4.39 | 42.38% | +7.23 |
| Full merger, seed 43 | 64 | 32 | 63.28% | +4.39 | 42.38% | +7.23 |

**Replication and retention.** The second projector run kept the rate and pretrained weights fixed and shuffled the same examples within each campaign using seed 43. It reached 64/64 at the first checkpoint and stayed there. Every trained configuration got 32/64 on gray evaluation. Across all ordered runs with both executors, the interval for mean earlier-campaign S change stayed inside ±3 points. None reached the hidden-forgetting or instability threshold. Under the protocol we therefore skipped previous-stage distillation. Its effect remains untested.

The [campaign table](../data/roadmap-stages.csv) lists each checkpoint, the campaign just trained, the evaluation campaign and six metrics on a zero-to-one scale, with V expressed as a signed difference. Stage zero is the shared frozen baseline. The archive's `panel_results.json` also contains intervals, ordinary and controlled subsets, decision changes, retention and training diagnostics. Matrix columns follow Schwerpunkt, Kleinkrieg, Nebel & Vedettes and Kulminationspunkt in that order, even for reverse training.

**Compute.** Twelve training runs each completed 32 two-example updates with no skips. Each used 20,672 prompt tokens or 20,644 in the four replay and fresh-state conditions. The eight calibration updates and priority scoring calls were additional. Mean pre-clipping gradient norms were 0.700 for uniform replay and 0.669 for the stronger anchor. Their mean KL penalties were 0.00168 and 0.00391. The two projector runs had mean norms of 0.519 and 1.583, with individual peaks of 3.78 and 34.5 before clipping to one. MLX peak memory was about 3.84 GB for language adapters and 10.25 GB for the full projector. Training and checkpoint evaluation took approximately 100 minutes combined, excluding the frozen run, simulator panel, transfer evaluation and head-to-head games.

## What to test next

The [four-action follow-up](../decisions/results.md) tests this proposal on fresh boards with the projector frozen.

First check the decision itself. On fresh boards, give the executor several distinct plans, play each plan to the end using paired seeds and ask whether the preferred plan depends on something visible. Validate that dependence on independent seeds before training. In the [first screening experiment](../grounding-results.md), none of the five Champion or seven Doctrine candidates repeated the required reversal. Keep an unscreened evaluation set to measure how often such decisions arise.

Then hold the learned projector fixed and compare choosing the open route with choosing the plan that maximizes expected game score. Train on outcomes, with a separate diagnostic for reading the board. For continual learning, vary which visual fact determines reward across campaigns and revisit identical earlier decisions. This gives replay a specific failure to address if a later rule interferes with an earlier one.

## Reproduction

From the repository root, [download or open the archived logs](../data/roadmap-logs.zip). These are the JSON inputs, outputs and metadata for the follow-up. They contain hashes and decisions but no model weights. To verify the analysis on CPU, use the project's development dependencies and Pillow for the map renderer.

```bash
work=$(mktemp -d)
unzip -q research/data/roadmap-logs.zip -d "$work"
.venv/bin/python -m research.roadmap.verify --root "$work/roadmap"
.venv/bin/python -m research.roadmap.plot --root "$work/roadmap" --output "$work/roadmap.png"
```

The verifier recomputes the tables from option margins and simulator outcomes. It checks pairings, training budgets, replay identity, the reservoir draw schedule, decision validity, rate selection, held-out inputs and the transfer summary. Add `--replay` to rerun the matches on CPU with the matching Champion checkpoint. This verifies simulator outcomes from the saved orders. Regenerating the neural decisions requires the original weights.

For a fresh run, start with an empty `results/roadmap` directory. Follow the [first study’s setup and selection procedure](../grounding-results.md#reproduction). The lock is `results/grounding/confirmation/selection.json` and identifies `results/grounding/study/sequential/stage4.safetensors`. Keep the original incumbent adapter in `results/llm_4b/adapters/Qwen3-4B-4bit_base_kl_grpo_seed42`, the Champion and Doctrine-conditioned PPO files in `results/checkpoints` and the two local model revisions specified in [matches.py](matches.py). The archive records their identifiers and the package versions in `matches/config.json` and the panel logs. Run the MLX jobs serially on Apple Silicon.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
"$py" -m research.roadmap.matches
"$py" -m research.roadmap.variations
"$py" -m research.roadmap.panel
"$py" -m research.roadmap.suite
"$py" -m research.roadmap.transfer
"$py" -m research.roadmap.analysis --csv research/data/roadmap-stages.csv
"$py" -m research.roadmap.verify --replay
"$py" -m research.roadmap.plot
"$py" -m pytest -q
```

One evaluation was interrupted by Metal after the balanced language run had saved its last update. [Recovery](recover.py) reloaded stage three, reproduced the complete marked panel, then scored the saved fourth stage and checked reload again. Its elapsed time is approximate and its recorded peak covers recovery only. No optimizer steps were repeated. Subsequent MLX runs used one process at a time.

**Verification of this run.** All 54 tests passed. The CPU replay check reproduced all saved matches, including the projector follow-up. Unpacking the 199 JSON files into a separate directory reproduced the metrics and both figures. We checked all 488 rows of the campaign table against the stage matrices.
