# Does the player benefit from the right map?

The [follow-up study](roadmap/results.md) checks the duration effect on fresh worlds, evaluates the full projector and plays the locked winner against the incumbent.

**The clearest signal came from how long the order lasted.** On new crossing shapes, frozen Qwen scored 61.13% with the correct image and 54.69% with the other layout's image when an order lasted the entire game. Yet always choosing the first candidate scored 60.35%. Language LoRA improved route identification by two answers out of 64 on these boards and did not beat frozen Qwen in the games. [Held-out results](#held-out-results) · [Reproduction](#reproduction)

[Experiment protocol and amendments](grounding-protocol.md) · [Earlier pilot](phase0-results.md) · [Research roadmap](visual-grounding.md)

## First check the decision, then the learning rule

The original pilot suggested that answer order could dominate a two-choice question. This time Qwen3.5-4B scored A and B under **both assignments** of the choices to letters. We averaged the two signed logit differences, keeping the same meaning for a positive result. This cancels an additive letter preference. It cannot remove interactions between wording, label and image.

For each of 32 new development positions we generated two valid layouts. Both presented the same two sector choices. Only one sector contained a passage in each layout. We asked a factual question and a separate question about where to send the army. We then tried both orders on both boards with the same simulation seeds. The low-level executor always sees the structured board. The experiment measures the additional contribution of the high-level model.

### Frozen perception and play

| Input | Factual answers correct | Both siblings strictly correct | Changed order | Matching score | Swapped score | Difference in points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original board | 32/64 | 2/32 | 6/32 | 57.18% | 58.54% | −1.37 |
| Passability mask | 48/64 | 16/32 | 16/32 | 56.54% | 56.49% | +0.05 |
| Recolored mask | 48/64 | 16/32 | 17/32 | 56.54% | 56.40% | +0.15 |
| Gray image | 32/64 | 0/32 | 0/32 | 57.86% | 57.86% | 0 |
| Reduced text | 32/64 | 0/32 | 0/32 | 57.57% | 57.57% | 0 |
| Detailed text with open columns | 48/64 | 16/32 | 3/32 | 56.84% | 56.93% | −0.10 |

The original board produced 64 distinct images. We regenerated every prompt and image hash. For all 64 factual queries the same letter was preferred under both label assignments (ties assigned to B for this raw count). Although both answers often favor one letter, the strength of that preference can change. Calibrating the margins still left factual accuracy at 50%. The 95% paired bootstrap interval for matching minus swapped game score was −3.37 to +0.24 points.

The mask condition isolated one skill. It gave 32/32 correct on left versus right cliff openings and 16/32 on central versus split river crossings. Only six distinct mask images existed. Each reused template appeared in several campaigns or game states. The result describes these templates. The detailed text condition ranked the two siblings correctly by relative log odds in 32/32 cases, even though the individual decisions were often biased toward one answer. Relative sensitivity to a feature can exist without a change in the action taken.

### Does choosing the open sector matter?

We screened with eight shared rollout seeds, then rescored both actions on 16 independent seeds. A reversal required one order to win by at least 12.5 score points on one layout and the other to win by the same margin on its sibling. This screening rule is deliberately simple and noisy.

| Frozen executor | Passed screen | Reproduced in same direction | Average absolute gap between choices on fresh seeds | Benefit of following the screen on all pairs |
| --- | ---: | ---: | ---: | ---: |
| Champion | 5/32 | 0/5 | 7.03 points | +0.59 points |
| Doctrine-conditioned | 7/32 | 0/7 | 11.23 points | +0.68 points |

One Doctrine pair met the threshold twice but reversed direction between runs. For Champion, always selecting the physically open sector delivered just +1.46 points over always selecting the blocked sector. Routing is a weak proxy for the terminal score in this particular one-turn intervention. Small rollout counts could also hide real differences. The next experiment separates the two rewards.

### A more explicit visual task

The schematic uses a square per hex, with visible pieces and highlighted traversable cells in the middle rows. The new question asks which of the two candidate sectors contains a passage. Each input uses both answer orders. The visual aid, question and task all changed from the first check.

| Frozen input | Correct | Both strictly correct | Matching minus swapped game score |
| --- | ---: | ---: | ---: |
| Marked openings | 54/64 | 22/32 | +0.34 points |
| White openings | 50/64 | 14/32 | +1.03 points |
| Changed piece colors | 54/64 | 22/32 | +1.32 points |
| Gray | 32/64 | 0/32 | 0 |
| Explicit answer in text | 64/64 | 32/32 | +1.46 points |

The marked version solved all 16 cliff pairs and six of 16 river pairs. The confidence interval for its matching advantage spans −1.90 to +2.64 points. Recoloring pieces preserved aggregate accuracy and changed the score. Inspecting the identities of the correct cases matters.

### A direct test of example copying

The earlier pilot gave the same example order on 14 of 16 maps. [This follow-up](check_example.py) regenerated the 16 original orders exactly, then changed just the direction in the worked example, including its explanatory sentence. **All 14 examples that had matched the eastward order now matched the westward order.** Both prompt versions changed their decision across siblings on only one pair. Their mean matched advantages were +0.78 and −0.78 points respectively. Removing the example produced zero parseable orders out of 16 at the same 160-token limit. We report those as format failures and leave their game scores undefined.

This is evidence that the example exerts strong control on these prompts. The intervention changed the example's prose along with its JSON. It does not isolate which part caused the effect. A useful next free-form experiment is to constrain the output grammar and remove any worked tactical answer.

## What changed after training?

The models chose between two sectors with exactly known rewards for both alternatives. This lets us differentiate expected reward directly. It also removes the need to sample long responses just to extract one choice. For route training, the reward is one if the chosen sector contains a passage, zero otherwise. For the terminal arm, each action receives its mean score over 16 game continuations. Both use the same question about the opening. A disagreement between the best game action and the literal answer is therefore possible.

**An optimization failure changed the design.** With a single answer order during training and a learning rate of 0.0001, the adapter learned to prefer the letter A. Its gradient norm fell from 2.55 to below 0.00001 in six updates. I stopped that queue and preserved the partial log separately. Every row below used the same calibrated two-order policy in training and evaluation and a learning rate of 0.000004. The [protocol](grounding-protocol.md) documents the amendment.

The ten training runs each used 32 updates on two examples per update. The baseline trains rank-4 LoRA in the last two language layers. Each comparison changes one factor from this baseline unless specified. The gray control has a known constant objective, so it should stay frozen. All arms were evaluated on the same 64 marked development images. **P(correct)** is the probability assigned to the open sector after combining both answer orders. The binary Brier score averages the squared difference between that probability and one. Lower is better. Game benefit is the matching minus swapped score in percentage points.

| Condition | Correct | Both strictly right / 32 | P(correct) | Brier | Game benefit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 54 | 22 | 67.97% | 0.138 | +0.34 |
| Sequential language LoRA | 55 | 23 | 78.01% | 0.107 | +0.54 |
| Gray training control | 54 | 22 | 67.97% | 0.138 | +0.34 |
| Unpaired updates | 55 | 23 | 76.45% | 0.110 | +0.54 |
| Mixed campaign ordering | 55 | 23 | 77.94% | 0.109 | +0.54 |
| Fresh prior-campaign draws | 55 | 23 | 78.07% | 0.108 | +0.54 |
| Exact replay | 55 | 23 | 78.16% | 0.108 | +0.54 |
| Stronger base KL | 55 | 23 | 77.04% | 0.105 | +0.54 |
| Merger LoRA only | 53 | 21 | 74.69% | 0.106 | +1.22 |
| Language and merger LoRA | 54 | 22 | 83.04% | 0.087 | +0.63 |
| Terminal reward only | 54 | 22 | 68.29% | 0.136 | +0.34 |

The training runs took about 52 minutes in total on this Mac, including their stage checks. They used one optimization seed. Each run processed 20,672 prompt tokens except fresh and replay, which each processed 20,644 owing to campaign names. Each arm scored 32/64 when the image was replaced with gray at evaluation. The gray training control preserved all parameters exactly. Every other arm updated all its intended adapter tensors. The saved tensors and reloaded test margins matched, and parameters outside the adapters retained the same immutable array references.

### Continual learning

Exact replay reused 12 earlier images and both corresponding prompt orders, verified by hashes. Its fresh counterpart used 64 distinct input pairs. Their choices on the marked development set agreed on every image. Increasing the base KL coefficient from 0.05 to 0.50 lowered average training KL from 0.0184 to 0.0150. This reduced drift had no visible effect on the number of correct decisions.

All 160 stage-by-campaign accuracy measurements were 3/4. The probe has little power to detect differences. As an exploratory follow-up, compare the final probability of choosing the correct sector with its value immediately after each of the first three stages on that stage's campaign. The mean change was +5.00 points for sequential training, +4.35 for fresh draws, +4.70 for replay and +4.43 for stronger KL. The task is nearly invariant across campaigns. **These runs give no evidence of a forgetting problem that requires replay.** A better retention test would change which observations are needed, then revisit identical earlier states.

### Where did the confidence gain come from?

We loaded the early and late components of the **same jointly trained model** in all four combinations on the 64 development images. The two full reloads reproduced the corresponding logged stage scores. No image features were reused across different merger weights.

| Language adapter | Merger adapter | Correct / 64 | P(correct) |
| --- | --- | ---: | ---: |
| Stage 1 | Stage 1 | 53 | 69.43% |
| Stage 4 | Stage 1 | 55 | 77.76% |
| Stage 1 | Stage 4 | 53 | 74.90% |
| Stage 4 | Stage 4 | 54 | 83.04% |

Both components contributed to the change in confidence. The late merger with the early language adapter added 5.47 points, while the late language adapter with the early merger added 8.33. Their joint increase was 13.61 points. The highest-confidence combination got fewer answers right than the late language adapter with the early merger. No model demonstrated a clear game-score gain on this development set.

## Held-out results

Six adapters tied at 23 strict pairs and 55/64 correct on development data. The recorded tie rule selected the first, sequential language LoRA. We saved the selection and adapter digest, reloaded it in a fresh model and reproduced the development check before evaluating held-out data. The more confident joint model did not enter this comparison.

| Held-out condition | Model | Route accuracy | P(correct) | Matched score | Swapped score | Gray score |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| New boards, familiar shapes, one turn | Frozen | 52/64 | 67.26% | 57.08% | 57.62% | 57.37% |
| Same | Sequential | 54/64 | 76.60% | 57.28% | 57.76% | 57.37% |
| New crossing widths, entire game | Frozen | 54/64 | 70.20% | 61.13% | 54.69% | 56.05% |
| Same | Sequential | 56/64 | 82.03% | 60.94% | 54.49% | 56.05% |

The new-width set consists of 16 worlds × two layouts × both seats × four common simulation seeds. Each policy gets 256 game scores, with draws worth half a point. The model makes **one pregame commitment**. It does not issue new orders every turn. The branches for both candidate sectors and unguided Champion were simulated once per seed, then looked up using the model decisions. This makes differences across policies exactly zero whenever they choose identically. Resampling groups both seats, both layouts and all rollouts under their original world.

- On new widths, matching versus swapping yielded **+6.45 percentage points** for both models (95% paired bootstrap interval +1.56 to +11.91). On familiar shapes the matching effect was near zero. Recoloring pieces on the new widths gave 56/64 correct for frozen and 58/64 for sequential. Both scored 60.94% with the recolored maps. Gray yielded 32/64 in all four comparisons.
- Always choosing the first candidate (center on rivers and west on cliffs) scored **60.35%**, always choosing the second scored 55.47%, and unguided Champion scored 57.62%. With the correct image, frozen Qwen led the first candidate by +0.78 points (−3.32 to +5.08). The trained adapter scored **0.20 points below frozen** on this sample. A swap can make an otherwise useful policy worse even when a simple fixed policy is competitive.
- **Post hoc duration check.** The two held-out sets differ in geometry, seed distribution, opponent noise and order duration. To isolate duration we reran the new-width boards with identical decisions and seeds, ending the bias after the first turn. Every unguided outcome matched. Both models' matching benefit fell to +2.15 points (−1.56 to +6.25). The difference between durations was +4.30 points (−0.78 to +9.96). This suggests an experiment on order duration, with uncertainty still spanning zero.

### Where to go next

1. **Replicate the duration result.** On untouched maps randomly assign one-turn, three-turn and persistent guidance. Include the fixed-sector and unguided policies, plus a rule that reads the public opening mask. Report absolute performance alongside the swap contrast. A model can beat a misleading map and still add little to the best fixed choice.
2. **Make retention measurable.** Introduce campaigns with genuinely different visual requirements, such as identifying which revealed supply node is reachable under the current rules. Balance the correct sector conditional on the campaign and side. Probe earlier positions after each stage. Use more than four images per campaign and more than one training seed.
3. **Revisit the joint model under a separate protocol.** Its probability estimates improved without a corresponding accuracy gain. Test calibrated uncertainty as a way to defer ambiguous choices to a simple policy. Reserve fresh test data before changing the selection rule.

The binary interface, highlighted schematic and single seed limit the scope of every conclusion. These experiments neither rank the full free-form generals nor determine whether unfreezing the full vision tower is worthwhile. Only low-rank adapters on the final merger were trained in the visual branch.

## Reproduction

The [compressed JSON logs](data/grounding-logs.zip) contain the decisions, option margins, simulated outcomes, training histories, checkpoint metadata, selection and summaries. No weights are bundled. Recompute reported metrics from these records on CPU from the repository root. This checks internal consistency and the archived scores. It does not rerun the models.

```bash
work=$(mktemp -d)
unzip -q research/data/grounding-logs.zip -d "$work"
.venv/bin/python -m research.verify_grounding --root "$work/grounding"
.venv/bin/python -m pytest -q
```

For a fresh experiment use a clean checkout with the two local executor checkpoints in `results/checkpoints`, the [same environment and Qwen revision](phase0-results.md#reproduction), and a fresh `results/grounding` directory. Existing stage directories are protected. The following commands use the final two-order protocol. The archive also preserves the interrupted single-order attempt.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
model="$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3"
py=.venv/bin/python
"$py" -m clausewitz.llm.grounding --banks dev train fresh test
"$py" -m clausewitz.llm.grounding --banks dev --output results/grounding/second/scores \
  --checkpoint results/checkpoints/doctrine_conditioned_ppo_seed42.pt
"$py" -m clausewitz.llm.choice_probe --model "$model"
"$py" -m clausewitz.llm.grounding_metrics
"$py" -m research.check_example --model "$model"
"$py" -m clausewitz.llm.route_study --model "$model" --arm frozen
"$py" -m clausewitz.llm.route_suite --model "$model"
"$py" -m clausewitz.llm.route_report
"$py" -m research.swap_adapters --model "$model"
"$py" -m clausewitz.llm.route_games
"$py" -m clausewitz.llm.route_confirm --model "$model"
"$py" -m clausewitz.llm.route_games --one-turn
"$py" -m research.order_duration
"$py" -m research.verify_grounding
```
