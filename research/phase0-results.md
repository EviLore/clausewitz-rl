# What does the map add to frozen Qwen3.5?

The [expanded study](grounding-results.md) follows up on this pilot with calibrated choices, ten training comparisons and separate held-out games.

12 December 2026 · [Earlier audit](visual-grounding-audit.md) · [Study design and literature](visual-grounding.md)

**The clearest result was sensitivity to the prompt.** On 16 images with a balanced mix of central and split river crossings, reversing the order of the two answer options changed 15 answers. Changing the crossings changed the model's game order on just one of eight paired boards. Before training the projector, I would make the perception test robust to answer order and remove the example order from the decision prompt.

## Phase 0 · Paired full games

The frozen 4-bit Qwen3.5-4B model gave one order per friendly turn. Both modes received the same detailed text briefing and instructions. Vision also received a 100 dpi map with the title removed. Decoding was greedy with a 160-token cap. Champion PPO executed the orders stochastically against TacticalBot (aggression 1.0, noise 0.10). A malformed order retained the parser's fallback fields and counted against format validity. No games were discarded.

| Campaign | Two random sites | Text wins | Text + map wins |
| --- | --- | ---: | ---: |
| Schwerpunkt | Wagram, Borodino | 3/4 | 3/4 |
| Kleinkrieg | Aspern-Essling, Berezina | 1/4 | 2/4 |
| Nebel & Vedettes | Jena-Auerstedt, Austerlitz | 2/4 | 0/4 |
| Kulminationspunkt | Borodino, Austerlitz | 3/4 | 2/4 |
| **Total** | **8 worlds, 6 distinct sites** | **9/16 (56.25%)** | **7/16 (43.75%)** |
| Valid orders | | 161/164 | 123/124 |

Each world had both seat assignments in both modes, using the same world, opponent and executor seeds. There were no draws. Of 16 seat-matched comparisons, eight outcomes agreed, five favored text and three favored vision. Averaging seats within each world gives three ties, three worlds favoring text and two favoring vision. On Austerlitz in Nebel & Vedettes, text won both seats and vision lost both. Removing that world leaves the two modes level. This development set is too small for a ranking. The text already describes the site, units and supply, so a player can succeed with little use of the image.

All 32 outcomes reproduced from the [saved orders and seeds](data/frozen) after checking the checkpoint digest and pairing schedule. Replay verifies the simulator and executor given those orders. It does not regenerate the model responses. The historical experiments used different protocols and remain separate in [REPORT.md](../REPORT.md).

## Phase 1 · A controlled river test

The [pilot](data/river) used eight new starting positions, one per campaign and acting side (seeds 77120–77127). Each produced two legal layouts. The same 16 cells in rows 5 and 6 alternate between open terrain and river. The four passable columns per row are either 4–7 or 2–3 and 8–9. Units, depots, remaining terrain and visible units match. Both siblings receive identical text containing only campaign, turn and side, plus the standard order instructions. No site name or image title reveals the answer.

The model answered a factual question about the openings, then chose an order in a separate request without seeing its factual answer. A third order came from the same short briefing without any map. All 24 orders parsed. We tested all three orders on each sibling using eight common random seeds. Only the first friendly turn received order bias. The same unguided Champion policy continued to game end against TacticalBot with noise 0.12. Wins count as 1, draws as 0.5 and losses as 0.

| Order source | Total score over 16 layouts × 8 seeds | Mean score |
| --- | ---: | ---: |
| Matching image | 82.5/128 | 64.45% |
| Other sibling's image | 81.5/128 | 63.67% |
| No image | 81/128 | 63.28% |

**Matching minus swapped was +0.78 percentage points.** The entire difference came from [one pair](data/river/nebel_vedettes_0.json), also the only pair where both factual answers were correct. The sector stayed CENTER even there. For the other seven pairs, both images elicited the exact three fields of the example in the [system prompt](../clausewitz/llm/prompting.py). All 16 image orders differed from the no-image choice. Adding an image clearly changed behavior here, but the particular geometry seldom changed the choice.

Every recorded rollout score replayed on CPU. Duplicate orders share simulations, and repeated rollouts within a pair share a board. The independent sample size for the paired estimate is eight. This unscreened pilot cannot tell us whether the executor had a better alternative that depended on the layout. It covers one river family at turn one. The no-image comparison also changes input length.

### Exploratory follow-up on the same images

After seeing repeated CENTER responses, I crossed option order with a change in river fill from dark to bright blue. All other drawing settings stayed fixed. Each query allowed eight tokens, with exact matching after trimming and lowercasing. The repeated original condition reproduced all 16 image hashes and answers.

| River | First answer offered | Correct images | Both siblings correct | First option chosen |
| --- | --- | ---: | ---: | ---: |
| Original | CENTER | 9/16 | 1/8 | 15/16 |
| Original | SPLIT | 8/16 | 0/8 | 16/16 |
| Brighter | CENTER | 9/16 | 1/8 | 15/16 |
| Brighter | SPLIT | 7/16 | 0/8 | 15/16 |

There was one incomplete response in the final condition. The [control log](data/controls/controls.json) records both prompts and every answer. The strong first-option preference makes this a weak diagnostic of visual ability. Increasing contrast alone did little. The ability to read the board remains an open question.

## What changed in the implementation

- [Sampling and loss](../clausewitz/llm/policy_gradient.py) preserve sampled token IDs, EOS versus length stops and behavior log probabilities. The VLM passes the correct temperature keyword. Training uses the selected temperature for both sampling and scoring, with no top-k or nucleus truncation. The objective centers group rewards without dividing by their standard deviation, sums token terms against a fixed token budget and applies one clipped update per accepted group. Base and prior KL and adapter L2 depend on the preset. The older standardized advantage helper remains available separately.
- [Rollouts and training](../clausewitz/llm/grpo_cl.py) isolate random streams and score each unique parsed decision once per group with common random numbers. Duplicates retain their sample weight. Full-game rewards use terminal outcomes alone. Short horizons retain potential shaping. Invalid responses score −1.5. Groups with fewer than two distinct valid orders or inadequate reward contrast are logged and skipped. Earlier-campaign sampling still draws fresh states. Exact snapshot replay remains a separate experiment.
- [VLM training](../clausewitz/llm/vlm_grpo_cl.py) shares the processed inputs between generation and scoring. Qwen's differentiable path runs during gradient calculation with zero LoRA dropout. Reference passes restore the student even on failure. Initial tests exposed a small apparent KL on identical weights. Shared immutable parameter arrays now give exactly zero reference penalty without an extra forward pass. Once weights differ, the reference is scored separately.
- [Evaluation](../clausewitz/llm/evaluation.py) resets agent state per game and reuses the same seed bank across stages. The trainers save stage adapters, orders, actual sampled campaigns, group diagnostics and checkpoint identity. The tournament now swaps sides within a world before advancing campaigns. The [dormant-neuron reset](../clausewitz/cl/methods.py) writes into the original tensors and clears only the corresponding optimizer moments. Earlier CBP results need a rerun before attributing any effect to recycling.

## Reproduction

Python 3.12.11, Matplotlib 3.11.2 and the [recorded MLX, Transformers, NumPy and PyTorch versions](data/frozen/config.json) were used locally. The VLM trainer relies on MLX-VLM 0.8.4 internals. The checkpoint is local and untracked. Both verification commands require the matching file at `results/checkpoints/champion_ppo_seed42.pt` or an explicit `--checkpoint`. Its SHA-256 is `ac3cff7214772529559f8379d6d7b733ae55f4fde47e70a6a8d863f222ca94bf`. The logs omit machine-specific model paths and include the snapshot revision.

```bash
# CPU replay from the included decisions, without MLX or model weights
.venv/bin/python -m clausewitz.llm.baseline --verify --output-dir research/data/frozen
.venv/bin/python -m clausewitz.llm.visual_probe --verify --output-dir research/data/river

# Fresh offline inference on Apple Silicon with the cached snapshot
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
model="$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3"
run=$(mktemp -d results/repeat.XXXXXX)
.venv/bin/python -m clausewitz.llm.baseline --model "$model" --output-dir "$run/frozen"
.venv/bin/python -m clausewitz.llm.visual_probe --model "$model" --output-dir "$run/river"
.venv/bin/python -m clausewitz.llm.visual_probe --model "$model" --controls --output-dir "$run/controls"
.venv/bin/python -m pytest -q
```

### Local training checks

The [vision smoke run](data/vision-training-summary.json) attempted one group per campaign. The summary omits local paths and token traces, which remain in the original run directory. Use the model and run directory variables above to repeat it.

```bash
.venv/bin/python -m clausewitz.llm.vlm_grpo_cl --model "$model" \
  --corps-checkpoint results/checkpoints/champion_ppo_seed42.pt \
  --steps-per-theater 1 --group-size 4 --eval-games 0 \
  --lora-layers 4 --lora-rank 4 --rollouts-per-completion 2 \
  --output-dir "$run/vision-train"
```

| Campaign | Distinct valid orders | Gradient norm before clipping | Mean absolute token log-probability difference | Mean fraction outside ratio bounds |
| --- | ---: | ---: | ---: | ---: |
| Schwerpunkt | 2 | Skipped, equal rewards | — | — |
| Kleinkrieg | 2 | 0.7822 | 0.0188 | 0% |
| Nebel & Vedettes | 4 | 0.2326 | 0.0232 | 0.52% |
| Kulminationspunkt | 3 | 0.2511 | 0.0201 | 0.25% |

At temperature 1, 14 of 16 replies parsed and two hit the length limit. The run took 106.7 seconds and generated 1,510 tokens. All 62 adapter tensors changed relative to the skipped first stage and reloaded exactly. The vision tower had no trainable parameters and the reloaded model produced a valid order. The first update had zero base and prior KL. The later two had nonzero base KL and zero prior KL as each stage started at the previous snapshot.

The log-probability difference compares sampled token probabilities to a full forward pass with gradients. They are close but do not coincide. Clipping reflects a difference already present before the update. Measure this numerical effect over more groups before interpreting small KL changes. Separate earlier checks exercised Qwen3.5 without images at temperature 0.7 (two updates in four groups) and Qwen3-1.7B through MLX-LM at 0.75 (one update, three groups with insufficient distinct valid orders). Those checks preceded the identical-reference correction. These short runs test execution, gradient flow and serialization. They do not measure learning, retention or model strength.

## Next experiments

1. **Separate answer preference from perception.** Use new pairs, randomize labels and option order within each layout, mask sector headings and add a positive control with the gaps explicitly encoded in text. Record both label likelihoods and joint accuracy across siblings. Compare the normal map, a simplified occupancy mask and a gray image with the same dimensions.
2. **Measure the room for better decisions.** Remove the example order or counterbalance it. Estimate how often the best available order actually switches across siblings using a fixed candidate set and screening seeds. Score those choices with fresh rollout seeds. Report the unscreened set alongside the subset with reliable preference reversals. Expand to 32 pairs across several map families with both seats and invariant controls.
3. **Test learning and retention after those controls work.** Compare language LoRA with and without visual training, then vary exact visual replay and base KL separately. Test projector-only and joint updates with independent reference features and reload checks. Reserve untouched worlds and training seeds for the final paired games. Reusing this development set for tuning would rule it out as a final test.
