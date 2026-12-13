# From choosing a policy to playing the board

This is a pilot with one fixed order of four campaigns and one optimization seed. The earlier game panels stay retired. No tuning on the test panel. Use the same Champion PPO checkpoint for both seats, unguided stochastic play through the start of the controlled side's third turn, and stochastic Champion for all unspecified moves. Score wins as 1, draws as ½ and losses as 0.

## Data and credit

Use 40 training maps starting at 160000000 and 40 held-out maps starting at 170000000, one per campaign and site in each panel, both seats. In fitting games, let Champion make zero, one or two more friendly moves after reaching turn three, rotating by position index modulo three. Stop on game end or a change of side. At each remaining position simulate **every legal action** including hold, then return control to Champion. Use four matched random streams per action and reserve two new streams per action to check reward estimates. Start the three random generators afresh for each branch. Training never uses the two reserved streams.

## Learning

Render the board at 384 × 384 with canonical orientation, fog of war, legal choices and the active cell marked. Map the 144 spatial image tokens in Qwen3.5-4B to board cells. Use the active cell for hold. Read a scalar from each corresponding final language state with one shared trainable linear function and normalize over the legal set only. No Champion probabilities, hidden board, game seed or simulator results enter inference.

Fit on the mean return of each action. Maximize the expected score minus 0.03 times KL to uniform over legal moves. Use a common initial readout, Adam across campaigns and two positions per step. Compare joint training with replay (primary), joint without replay, and the readout alone with replay. Joint updates train the visual projector and rank-4 language LoRA in the last two layers. Use all eligible positions with varying fitting rewards, then one extra example per four fresh positions rounded up. Replay uniformly from earlier campaigns for those extra examples. In the first stage or without replay repeat examples from the current stage. Pad odd batches with another current position. Save every stage.

## Evaluation

Play the highest-scoring legal action and re-observe for up to three consecutive friendly moves, ending the intervention at a side change or game end. No test-time search. Compare each final player with stochastic Champion and greedy Champion controlling the same three decisions. Also score the primary player controlling only the first move. Keep the random streams for each of the three steps aligned across players. After this window, average four paired stochastic continuations. Count early endings once. Use all starts, averaging the two seats per map. For retention compare the score immediately after learning each of the first three campaigns with final performance on that same campaign for both joint runs.

Report paired 95% percentile intervals from 20,000 whole-map resamples within campaigns (seed 2026). Require the primary score to clear 50% and the paired gain over stochastic Champion to clear zero for an advantage against Champion. Compare with the frozen-backbone control for evidence about adapting Qwen and with the no-replay arm for evidence about replay. One map per site and campaign limits precision. No claim about autonomous whole-game strength follows from a short intervention.

## Additional demonstration

Before evaluating any model on held-out maps, also reserve a separate exhibition. Play the final joint replay policy from the opening to the end against stochastic Champion, both seats, one map per campaign, sites at indices 0, 3, 6 and 9. Use map seeds 180000000 through 180000003. No fallback or search. Eight games can demonstrate the interface and cost of autonomy. They cannot establish playing strength.

## Secondary image check

Added while training, before any Qwen test inference. Run the same final replay model through three steps after replacing the whole image with a neutral grid showing just the legal frames and the active cell. Keep the public text prompt unchanged. Compare the first action and final score with the normal image on matched starts. This is a distribution shift at inference. It tests sensitivity to removing the picture's content beyond the legal set, without identifying which features matter.
