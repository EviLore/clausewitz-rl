# Does seeing the board make a better player?

**Literature review and proposed study · 12 December 2026 · Clausewitz-RL at `c7d156f`**

See the [results for stages 0–5](roadmap/results.md), the [first training study](grounding-results.md) and the [corrected baseline](phase0-results.md). The design below records the original plan. The reports explain how the protocol evolved.

The most interesting result would be a player that **uses the right map to make better decisions, keeps doing so after learning new campaigns, and wins more games against the strongest existing opponent**. Each part needs its own test. A tournament measures strength. Swapping maps measures whether the image affects decisions. Replaying those decisions in the simulator tells us whether the effect is useful.

**Recommendation.** Keep projector tuning on the agenda. First establish a trustworthy learning signal and a held-out test for useful vision. The [local audit](visual-grounding-audit.md) found that the installed VLM sampler received zero temperature when the trainer requested 0.70. One controlled probe produced four identical completions. Forwarding the intended argument in memory produced four distinct, valid decisions. Separately, identical decisions could earn different rewards. The old runs cannot establish why the visual score declined.

## What would count as a contribution?

The broad ideas already have substantial precedent. Researchers have trained agents in visual games, used paired images to remove language shortcuts, measured declines in evidence use despite stable accuracy, and adapted the projector during continual learning. I would drop any claim to have discovered visual forgetting or invented counterfactual image training.

The narrower question I would pursue is **whether continual training preserves the game value of information available only in pixels, even when the downstream policy can compensate for a weak high-level decision**. Clausewitz can hold the downstream network fixed, clone a position, and evaluate the same two decisions in both versions of the world. That gives a behavioral test without a language-model judge or an assumption that every position has one correct answer.

This is a candidate contribution. I found no direct match for that combination in the work reviewed here. Establishing priority would require a further search once the precise method is fixed.

### Scope and evidence

This is a targeted narrative review through 12 December 2026. Searches covered game agents, visual reliance and counterfactual interventions, multimodal RL with verifiable rewards, continual reasoning, projector adaptation, and RL evaluation. I checked primary papers, proceedings and model documentation, including method sections and ablations for the closest comparisons. Links to arXiv indicate the version consulted, without implying peer review. Numbers from other tasks illustrate experimental design and do not forecast Qwen3.5-4B results on this game.

## 1. What the literature changes

### A game can test perception, decisions and learning separately

| Prior work | What it supports | Implication for Clausewitz |
| --- | --- | --- |
| [BALROG](https://arxiv.org/abs/2411.13543) and [VS-Bench, CVPR 2026](https://vs-bench.github.io/) | Adding graphics can hurt some agents. VS-Bench separates perceptual competence from prediction and returns across ten multi-agent environments. | Measure map reading, high-level decision quality and complete games independently. |
| [G1 / VLM-Gym](https://arxiv.org/abs/2505.13426) and [Game-RL, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3ad98e6306c5ed8a228b7240152f65af-Abstract-Conference.html) | G1 studies visual game interaction and a perception warm start. Game-RL generates checkable questions from game logic across 30 games. | The simulator can produce exact visible-state labels. Use them to locate failure before choosing how to train. |
| [Odysseus, §4.2](https://arxiv.org/pdf/2605.00347) and [turn-level credit assignment](https://arxiv.org/abs/2505.11821) | In a long video game, Odysseus found an advantage for PPO with a turn-level critic over several critic-free variants. The second study distinguishes types of intermediate feedback. | A single decision repeated until the end answers a different question from its value for one turn. Try a fixed continuation first. A learned critic becomes interesting if rollout variance dominates. |

[MARSHAL, ICLR 2026](https://thu-nics.github.io/MARSHAL/) is particularly relevant to the incumbent Qwen3-4B model. Its self-play scheme estimates credit by turn and normalizes advantages per agent. I would reserve this approach for a later experiment. Changing the opponent while studying visual retention introduces another source of performance drift.

One useful analogy comes from [Do GUI Agents Believe Their Eyes?](https://arxiv.org/pdf/2607.04334). Its paired tests distinguish reading a screenshot from choosing what to believe when a structured description is available. Our equivalent of the structured description is the briefing. A player could read the map perfectly in isolation and ignore it whenever a familiar site name appears.

### The decisive control is what the model saw during training

[VQA v2](https://arxiv.org/abs/1612.00837) paired similar pictures with the same question and different answers years before modern multimodal RL. Two newer results explain why this matters here.

1. In [Same Reward, Different Skills, Table 1 and Appendix G](https://arxiv.org/pdf/2610.01908), training with gray images recovered about 52% of the real-image gain at 3B and 78% at 7B on Geometry3K when real images returned at test. On specially constructed tasks where an unnamed target had to be found visually, the blind control recovered little. Giving away the answer in a caption weakened learning from the image.
2. [Seeing is Not Necessary](https://arxiv.org/pdf/2612.06700) reports that training without images can help even on tasks requiring images at test. Improvements in producing completed, usable answers can transfer when sight returns. Removing a few text fields alone cannot resolve that explanation.

**Consequence.** A model trained with maps might beat itself with the map removed because its pretrained vision was already good. Compare it with a sibling trained on the same positions without informative pixels, then give *both* the correct image. Log invalid replies, truncations and fallback decisions. A gain confined to producing valid JSON is still useful engineering, but does not demonstrate learned map reading.

### Start with the examples, then change the objective

[Counterfactual Cross-View Policy Optimization (CXPO), Tables 4–5](https://arxiv.org/pdf/2612.10549) gives an unusually useful ablation. In the paper's paired-image question-answering experiment, single-view GRPO achieved **50.12%** counterfactual accuracy. Balancing the two views under the same objective reached **72.36%**. Adding their divergence term reached **74.75%**. The data change contributed 22.24 percentage points and the extra loss 2.39 points in that comparison. Higher divergence weight also hurt performance. This ordering motivates a cheaper first experiment here.

Other approaches answer different questions.

- [CFPO](https://arxiv.org/pdf/2606.23206) suppresses visual clues and encourages differences in predictions. [VPPO, ICLR 2026](https://arxiv.org/pdf/2510.09285) uses token-level visual dependence to adjust credit. Both suggest diagnostics when feedback on an entire response is coarse. A decision tuple gives us a much cheaper unit to evaluate first.
- [Faithful GRPO](https://arxiv.org/abs/2604.08476) studies consistency and visual support for explanations. [Persistence-aware credit assignment](https://arxiv.org/abs/2609.36572) shows why sensitivity to an image can coexist with unsupported claims. Avoid rewarding an answer simply because it changes under perturbation.
- [When Vision Overrides Language](https://arxiv.org/abs/2602.17659) tests the reverse failure in embodied agents by varying instructions for the same scene. Include situations where the image stays fixed and the correct choice depends on a rule given in text. Blindly maximizing visual influence can damage a multimodal agent.

### Continual learning makes the source of the improvement important

| Study | Finding or mechanism | What to borrow |
| --- | --- | --- |
| [Hidden Forgetting in Continual Multimodal Learning](https://arxiv.org/pdf/2607.02020) | Tracks which evidence channels support answers across stages. Its RCL method compares a previous checkpoint with the current one under channel interventions. | This is the closest conceptual precedent. Track changes in the **value** of image-conditioned choices as well as changes in reliance. Old behavior may itself be wrong. |
| [A Visual Dependence-Aware Framework](https://arxiv.org/abs/2608.26095) | Models changes in token-level visual dependence during unsupervised continual adaptation. | Token-level analysis is a follow-up if the behavioral measures disagree. Its unsupervised setting differs from game feedback. |
| [Retaining by Doing](https://arxiv.org/abs/2510.18874) and [RL Forgets!](https://arxiv.org/pdf/2607.04364) | On-policy training reduced forgetting relative to supervised tuning in the former language experiments. The latter still observed forgetting on sequential multimodal tasks and targets drift on past distributions. | Both findings can hold. Stronger base KL on current prompts need not protect old states, and a base model cannot anchor a skill acquired later. Measure divergence on held-out old prompts. |
| [Continual Reasoning Gym, §§5–6](https://arxiv.org/pdf/2608.18574) | Separates weak initial learning from later forgetting. Replaying old prompts and sampling fresh answers reached the mixed-task reference on average in their experiments. | Store earlier simulator states and regenerate answers on-policy. Include a joint-training reference at equal budget. Compare replay against fresh sampling of earlier campaigns. |
| [CORA](https://arxiv.org/pdf/2110.10067) | Separates continual evaluation, interference and transfer across RL settings. | Log the whole stage-by-task matrix. A single final mean conceals both failure to learn and late improvement. |

### Unfreezing the projector could help or hurt

The projector maps features from the image encoder into vectors the language model consumes. It is an attractive place to specialize to hex graphics, but moving it changes the input seen by all downstream language layers.

[The Projector Forgets Too, Fig. 1](https://arxiv.org/pdf/2604.14016) restores earlier language adapters with and without their corresponding projectors. In continual instruction tuning, restoring just the language component sometimes left a gap. [PROUD](https://arxiv.org/pdf/2611.34078) studies constrained updates to the terminal projection layer. Both give reasons to isolate the interface. Neither demonstrates that unfreezing it under this game's RL objective will repair a decline.

For the [MLX Qwen3.5-4B checkpoint](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit/blob/main/config.json), local weight inspection found a BF16 `vision_tower.merger` with 27,271,680 parameters. The final linear layer alone contains 10,488,320 including bias. Start with a low-rank update on that layer, keep the encoder frozen and verify a save/reload round trip. A rank-4 update on its 4096 × 2560 matrix adds just **26,624** coefficients. This comparison tests access to the bridge. Parameter-matched controls are needed before attributing a difference to *where* capacity was added.

## 2. A test that only needs two model decisions per pair

Imagine two legal positions A and B with the same brief. In A, a visible path connects the left half of the board. In B, an equally plausible layout connects the right half. No identifier, coordinate list, caption or status line tells the model which one it has. Only render evidence available to the player. Ask the model once per view. Call its parsed choices **a** and **b**.

Clone each position and try both choices. For one friendly turn, apply the proposed choice through the same frozen executor. After that turn, use the same fixed continuation policy for every branch. Estimate the expected final score using several shared random seeds. Count a win as 1, a draw as ½ and a loss as 0. Let Q be that estimate. The following numbers are **illustrative**.

| Starting position | Choice a from image A | Choice b from image B |
| --- | ---: | ---: |
| A | **0.70** | 0.40 |
| B | 0.45 | **0.65** |

**Paired visual benefit** = ½ × [(Q(A,a) − Q(A,b)) + (Q(B,b) − Q(B,a))]. Here it is **+0.25**, or 25 percentage points of game score. The same two choices appear on both sides of the comparison. A generally strong default choice earns no extra credit for being paired with the right picture. If the choices are identical, the difference is exactly zero with shared rollouts. A change that makes play worse earns negative credit.

This is a proposed within-pair contrast, not an estimate of optimal play. It measures the value of giving this particular decision maker the matching image under a specified executor and continuation. Both choices might be bad. Keep absolute matched score, a no-image baseline and complete games alongside it. Sensitivity to any information that leaks through the figure counts, so the construction of the pair matters.

### Constructing tests the model cannot pass by accident

1. **Vary the world, then render it.** Generate valid sibling states with a single visible, relevant difference. Hold hidden variables, perspective, caption and other evidence fixed where feasible. Reject impossible states and changes outside the player's information. Verify state validity, legal actions and the rendered change programmatically.
2. **Hold the text byte-for-byte constant within the pair.** Keep rules, side and turn. Remove names that reveal the layout, derived warnings and coordinate dumps from this test. Strip the image title and global statistics too. Use a common instruction, the same renderer, dimensions and token budget. Hash the serialized inputs. Check how often text alone predicts the label.
3. **Separate selection from evaluation.** For diagnostic pairs, screen a fixed set of legal high-level choices using independent pilot rollouts. Retain pairs with a reliable preference reversal and a predeclared margin. Score them with new seeds. Also report an unscreened, naturally sampled set and the screening acceptance rate. Selecting only dramatic reversals would inflate apparent benefit.
4. **Add negative and reverse controls.** Change colors or typography with a stable legend while preserving the world. Test an irrelevant visual change, a matched blank canvas, a plausible sibling swap and a text-only rule change on the same picture. Measure failures on unchanged-answer pairs. Reserve generator families and seeds before training. Keep siblings in one split.
5. **Locate the bottleneck.** Ask separate, automatically scored questions about visible connectivity, counts or relative positions. Include both-member accuracy for pairs with exact labels. Evaluate high-level decisions independently. If the executor produces almost the same behavior for every choice, report that limit and repeat with a second frozen executor. Keep the original matched briefing for ordinary gameplay.

The low-level policy still sees its structured board in every condition. This isolates the **incremental value of sight for the high-level model**. Success here would not establish end-to-end play from pixels.

## 3. Experiments in order of information gained

The following are proposed experiments, not results. The small numbers are initial engineering budgets. Use pilot variance and runtime to size a separate confirmation set.

| Stage | Comparison | Decision it informs |
| --- | --- | --- |
| 0. Validate | [Sampling, rollout and checkpoint tests](visual-grounding-audit.md) on a few hand-checked states. Verify the selected executor against its hash. | Stop if identical decisions get different paired scores, candidate diversity is absent across the pilot or weights fail to reload. |
| 1. Frozen evaluation | Start with 32 pairs balanced over four campaigns, plus invariant controls. Compare the full brief, reduced brief with correct map, reduced brief with gray canvas, and text only. Cross-score the two real-image choices. | If perception fails, check resolution, symbols and legend first. If perception succeeds but choices have no effect, examine the order interface and executor before updating weights. |
| 2. Learning signal | Compare frozen Qwen3.5, language LoRA trained on gray images, language LoRA on ordinary maps and language LoRA on balanced sibling maps. Match tasks, group size and token budget. | Does balanced data improve paired benefit and absolute score? Evaluate every trained arm with both real and gray images. |
| 3. Continual retention | With the selected input protocol, compare sequential training, fresh prior-campaign sampling, exact snapshot replay, and a joint mixed-campaign reference. Run a separate base-KL strength comparison holding replay fixed. | Does remembering specific evidence add anything over simply revisiting a campaign? Does a stronger anchor preserve skills or suppress new learning? |
| 4. Projector | Cross language LoRA on/off with final-merger LoRA on/off. Hold the data, reference model and rollout policy fixed. If promising, try full BF16 merger updates at a separately tuned rate. | Does joint adaptation outperform each part? Swap earlier and later adapters and mergers in all four combinations to localize drift and interactions. |
| 5. Confirmation | Lock the configuration. Evaluate held-out maps, map variations, side swaps, a different campaign order, and full games against Qwen3-4B GRPO, frozen Qwen3.5, Champion alone and a fixed-order control. | Can vision beat the incumbent under matched play? Does the advantage survive removal of nonvisual shortcuts, and disappear when visual evidence is removed? |

**Compute discipline.** On the first pass use one debug seed and four completions per prompt, measure actual seconds per accepted group and peak memory, then set equal generation and simulator-call budgets. Record optimizer steps, attempted groups, tokens, wall time and rejected groups by cause. If one condition skips more updates, add a matched-update comparison with the extra cost disclosed. Advance only promising settings to independent training seeds. The previous 16-group runs included evaluation and different acceptance rates, so their wall times do not predict a full sweep.

**Replay design.** Keep a bounded, campaign-balanced reservoir of training snapshots with their legal observations, renderer version, prompt and RNG state. Sample a fixed share of slots from the reservoir and regenerate completions with the current policy. Reserve evaluation snapshots permanently. Compare uniform replay with a later variant prioritizing positions where earlier useful visual choices deteriorated. Never use the held-out scores to set priorities. Report memory and compute. Prioritization needs a uniform control because noisy estimates can masquerade as forgetting.

**KL design.** First compare the two existing base coefficients, 0.10 and 0.25, changing only that coefficient. Log realized divergence, policy gradient norms and the relative magnitude of the penalty. Separate the pretrained reference from the previous-stage reference. A coefficient is not a measured constraint. If current-state regularization leaves old visual behavior unstable, test previous-stage distillation on replay states. Only then consider a penalty on changes in image dependence. An early model with poor image use is a poor teacher for that penalty.

## 4. Analysis plan and failure cases

For each snapshot checkpoint, let **S** be mean score with the correct image and **V** the paired benefit above. Estimate each on an unchanged held-out set before training and after every campaign. Compute a separate matrix for each metric, with training stage on rows and evaluation campaign on columns.

- **Acquisition.** Compare the change in V from initialization after real-image training against the corresponding change after blind training, using the same test images. Report both arms separately. Check that a wider gap is not entirely due to a drop on the swapped-image condition. Compare S with the frozen model and inspect paired factual accuracy.
- **Retention.** For each earlier campaign, compare V immediately after learning it with V at the end. Show the same differences for S, factual accuracy and format validity. A fall from the pretrained checkpoint is a separate measurement. Compare against joint training to expose skills that never developed in the first place.
- **Hidden forgetting.** Predeclare a practical equivalence band for S and a meaningful decline in V using development data. Look for stable S within the band alongside declining V. A nonsignificant change in S is insufficient evidence of stability. Retest on natural positions and with a second executor.
- **Uncertainty.** Pair conditions by world seed, side, campaign, map and opponent. For diagnostic tests resample whole sibling families, keeping repeat rollouts together. For games resample whole side-swapped scenarios within campaign. Show per-training-seed results and uncertainty across seeds separately. One checkpoint supports conditional statements only. With few seeds, show the raw variation as well as intervals. See [Agarwal et al., NeurIPS 2021](https://arxiv.org/abs/2108.13264).
- **Strength.** Predeclare the primary head-to-head comparison with the incumbent. Use both colors on each fixed scenario with the same executor and paired randomness. Require a positive lower confidence bound for the score difference from 50% before claiming clear superiority. Treat Elo as a secondary summary across opponents. Re-evaluate the winner with informative pixels removed. A win over another model family alone cannot identify the contribution of vision.

| Observation | Interpretation worth testing next |
| --- | --- |
| S rises, V stays flat, blind training gains as much | Better formatting, general reasoning or a stronger default behavior may explain the gain. |
| V rises while matched S falls | The agent may be increasingly vulnerable to a wrong map. Check gray and natural controls before calling this progress. |
| Factual accuracy rises, V stays near zero | The model can extract evidence. Test whether the choice interface lets it use that evidence. |
| V declines, S is demonstrably stable | Potential hidden forgetting. Check shifts in executor sensitivity and language shortcuts. |
| Both improve on screened pairs only | The constructed curriculum may be too narrow. Evaluate unseen layout families and ordinary games. |

## Suggested reading sequence

Start with [the real versus gray training comparisons](https://arxiv.org/pdf/2610.01908), then [CXPO Table 4](https://arxiv.org/pdf/2612.10549) to decide which ablation to run first. Read [Hidden Forgetting](https://arxiv.org/pdf/2607.02020) alongside [Continual Reasoning Gym §5.3](https://arxiv.org/pdf/2608.18574) to connect evidence use to replay. Finish with [the projector restoration experiment](https://arxiv.org/pdf/2604.14016) before budgeting a full merger run.
