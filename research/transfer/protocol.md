# Will a visual move policy transfer to unseen battlefields?

The earlier experiment used the same ten layouts in fitting and testing. Keep that suite and the original random sampling distribution unchanged. Expand to 25 sites with 15 symmetric layouts from [the battlefield registry](../../clausewitz/battlefields.py). The panel was expanded from four to fifteen before generating evaluation starts, while training on the original sites. Keep them out of all updates. These are game abstractions, not reconstructions.

## Matched continual training

Use only the original 64 informative training positions and the 42 replay updates from the [direct pilot](../direct/protocol.md). Reuse its exact final replay checkpoint as the original condition. From identical initial weights train three more players with the same four campaigns, fitting returns, optimizer, replay examples, rates and schedule. Reserve the independent audit trials as before.

* **Goals** adds two distinct public goal markers. The opponent's headquarters is an explicit public objective like the corresponding channel available to Champion. No hidden pieces or terrain are added.
* **Pattern** also marks visible cover with a stable texture and randomly exchanges the open and cover fills at training time with probability ½ per exposure. This is a combined coding and augmentation intervention.
* **Guided** uses the pattern inputs and adds 0.15 times cross-entropy to the frozen Champion distribution on each fitting position. The rest of the objective is unchanged. The teacher sees Champion's structured observation during training only. At evaluation every Qwen player scores all legal moves independently.

## Fixed evaluations

The primary panel has two new seeds for each combination of four campaigns and fifteen new layouts starting at 200000000. A secondary panel has one new seed per combination of four campaigns and ten familiar layouts starting at 210000000. Play both seats. Keep the same turn-three three-move window and four paired continuations as the direct study. Score a win as 1, a draw as ½. Keep early endings. Use Champion versus Champion as the matched control. Run all four Qwen players on the new panel and just original and guided on the familiar panel. Use the final checkpoints with deterministic argmax and no model selection.

Primary comparison is guided minus original on the new layouts. Also compare guided against Champion on the same starts. An outperformance claim requires lower bounds above 50% against the opponent and above zero against the matched control. Use 20,000 paired whole-map bootstrap draws within campaigns, seed 2026. These are intervals for this pilot conditional on one training schedule. Secondary comparisons are descriptive.

At the first eligible decision of each new-layout start, exchange only the two terrain fills and score again. Record first-choice changes, occupied-cell choices, and agreement with the highest-scoring Champion move. Count all starts independently of effects on game score. Finally play the guided model from the opening on four other maps (one per campaign on the first four sites in registry order, seeds starting at 220000000), both seats. The eight full games are a separate demonstration.
