# Does learning the boundary help Qwen play?

**Qwen learned part of the boundary on unmodified boards. That did not translate into stronger play.** With cross-entropy training, accuracy on column seven rose from 6/32 to 19/32. On the same fresh games the final score fell from 56.42% to 55.44%. A small classifier reading Qwen's frozen visual features reached 124/128 across all four columns. These results separate what the model can see from how its answer is used.

![Accuracy in column seven and the change in game score](../data/relearn.png)

[Inspect any of the 128 games](https://www.tylermalka.com/clausewitz-rl/relearn.html) · [Design](protocol.md) · [Replication plan](replication.md) · [Prediction and game logs](../data/relearn.zip) · [Earlier diagnosis](../alignment/results.md)

## Learning on the original pixels

In the previous study the visual projector learned to answer crossing questions and picked up a bias toward left. Moving the two halves of the board apart helped. Here we kept the board intact. Each training pair used the same turn-four position twice, moving only the yellow ring from column six to column seven. We reused 16 boards from the first alignment panel as training data and eight from its option-order follow-up for validation. Neither set counts toward the new test.

We updated the six BF16 tensors connecting vision to language in 4-bit Qwen3.5-4B. Each of four blocks had four adjacent-column pairs and one replay pair from the original crossing training data. The four memories covered both starting sides crossed with the two offered flanks. Both training arms used Adam at 0.00001, global gradient clipping at one, and a KL penalty of 0.02 to the starting projector on those inputs. Both prompts trade the A and B options and combine the margins before optimization. There were no terminal game rewards in projector training.

The two objectives differ most on confident mistakes. With correct-answer probability *p*, maximizing exact expected binary reward gives a gradient of *p*(1 − *p*) with respect to the correct log odds. Maximizing log probability gives 1 − *p*. At 1% confidence the latter correction is 100 times as large before clipping and regularization.

| Validation errors out of 32 | Step 5 | Step 10 | Step 20 |
| --- | ---: | ---: | ---: |
| Cross-entropy | 8 | 8 | 4 |
| Expected reward | 8 | 8 | 8 |

Each validation includes 16 boundary and 16 crossing questions. Both arms overshot early, often calling both middle columns right. Both selected step 20 by total errors, crossing errors and average negative log probability, in that order. The selected models each answered every validation crossing correctly. This is one matched training sequence. It does not establish which objective is generally better or whether replay was necessary.

## Fresh game positions

The first friendly piece to act on turn four carries the ring. Each of four campaigns, four sites and two seats contributes one game per column from five through eight. These are separate positions from natural play. No markers were reassigned. We screened 1,246 turn-four candidates, with 734 earlier endings. This sampling gives us enough boundary decisions to study. It changes the mix of games relative to ordinary play.

| Policy | Col 5 | Col 6 | Col 7 | Col 8 | Total / 128 | Crossings / 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting projector | 32 | 31 | 6 | 25 | 94 | 64 |
| Cross-entropy | 32 | 30 | 19 | 31 | 112 | 64 |
| Expected reward | 5 | 1 | 32 | 32 | 70 | 64 |
| Weight blend | 32 | 30 | 21 | 30 | 113 | 64 |
| Fitted cutoff | 30 | 22 | 26 | 32 | 110 | 64 |
| Visual readout | 32 | 32 | 28 | 32 | 124 | 64 |
| Center gap | 32 | 32 | 30 | 32 | 126 | 64 |

The last column measures the original skill on 32 new crossing pairs, evenly split between controlled and ordinary layouts. All columns have 32 answers each. The primary criterion required a positive lower paired 95% bound on column seven, no drop in any neighboring column and no loss on crossings.

**Cross-entropy gained 40.63 percentage points on seven** (paired 95% interval +25 to +56.25). It recovered 20 answers overall and lost two. Column six dropped from 31 to 30 correct, so the full criterion failed. Both middle columns were correct in 18 of 32 matched groups, up from six. In 29 groups the model gave the column-seven board a higher rightward score than the column-six board, up from 25. These are matched games rather than swaps on the same board.

**The reward model reversed the bias.** It chose right on 122 of 128 boards. Reporting only its perfect score on seven would hide a collapse to one correct answer on six. The old crossing task alone would miss this failure too.

### What the comparisons tell us

* **Fitted cutoff.** The starting model gave column seven a higher rightward score than six in all 16 training pairs. A threshold of −6.625 minimized training errors. It helped on seven but lost nine net answers on six in new games. The model can carry a useful ranking while applying a poor decision boundary.
* **Center gap.** The earlier 64-pixel input change got 126 of 128 right. It changes the geometry only for the localization prompt. The simulator still uses the original map.
* **Weight blend.** After seeing the early overshoot we [tested smaller updates](blend.md). Keeping 25% of the change at the first cross-entropy snapshot beat 50% and 75% on validation. The original two training runs remain the primary comparison.
* **Visual readout.** We [fit a separate classifier](readout.md) on the starting model’s 81 visual tokens. It maps each row to two scores and takes the maximum for each half across rows. It uses the same training boards but gets twice as many images, plus the vertical location of the ring during training. The selected penalty was 0.01. It corrected 30 mistakes without losing any correct answers on this panel. Its gain on seven was +68.75 points (+53.13 to +84.38). This shows that a specialized output layer can read location from the existing visual tokens. It cannot establish that the language model itself learned the distinction. We also applied this locked classifier to the second panel as an exploratory check.

The cutoff, center gap and visual readout all delegate crossings to the unchanged starting model. Their retention scores are shared. Only the trained projectors can change those answers.

## From answers to game outcomes

At the start of friendly turn four, left selects the existing west order and right selects east. The selected order biases the frozen Champion player for the rest of the game. The opponent is TacticalBot with noise 0.10. The unguided branch sets the order bias to zero after the same prefix. Every position has 16 matched continuations under each of the three choices, giving 6,144 terminal games. Each policy uses 2,048 outcomes. A win scores one and a draw half. This is a single visual decision inside a hierarchical player. Champion still observes structured state.

| Policy | Score | Change vs start, points | Paired 95% interval | Orders changed / 128 |
| --- | ---: | ---: | ---: | ---: |
| Starting projector | 56.42% | — | — | 0 |
| Cross-entropy | 55.44% | −0.98 | −2.20 to −0.05 | 22 |
| Expected reward | 56.08% | −0.34 | −1.81 to +0.95 | 90 |
| Weight blend | 55.71% | −0.71 | −1.39 to −0.10 | 21 |
| Fitted cutoff | 55.18% | −1.25 | −2.54 to −0.15 | 38 |
| Visual readout | 55.08% | −1.34 | −2.61 to −0.32 | 30 |
| Center gap | 55.08% | −1.34 | −2.61 to −0.32 | 32 |
| True half | 55.08% | −1.34 | −2.61 to −0.32 | 34 |
| Always west | 55.59% | −0.83 | −2.05 to +0.27 | 32 |
| Always east | 56.13% | −0.29 | −1.76 to +1.00 | 96 |
| Unguided | 55.20% | −1.22 | −2.61 to +0.12 | 128 |

**Cross-entropy changed 22 orders.** Scores rose on 14 paired draws, fell on 34 and tied on 2,000. The model lost 20 game points in total, a drop of 0.98 percentage points. The 20 positions where localization improved accounted for the entire net loss. The two newly incorrect positions broke even. Relative to unguided Champion the difference was +0.24 points (−1.22 to +1.81).

As a diagnostic, reversing the mapping for the same cross-entropy answers would have scored 56.27%. We did not select an order rule using these outcomes. The true-half control knows the side of the ring. It has no privileged knowledge of which order will win.

Switching between west and east changed the next move on just 57 of 2,048 paired draws. It changed the friendly turn-four sequence on 780 draws and the terminal score on 238. A location can be correct while the order it selects makes little difference or has the wrong effect.

For uncertainty, we kept all four columns and their random draws together within each campaign, site and seat. We resampled eight such groups in each campaign, 20,000 times with seed 2026. The intervals describe variation across these positions conditional on the fitted models. The primary game endpoint compares cross-entropy with the starting projector. The other contrasts are descriptive.

## Independent repeat

On the first panel, even supplying the correct half on every board reduced the game score by 1.34 percentage points (95% interval −2.61 to −0.32). We recorded a follow-up after observing this control and before measuring either trained projector on the test games. We froze the decision rule and weights. Another 128 positions with disjoint seeds and new continuations added 6,144 games.

| Second panel | Col 5 | Col 6 | Col 7 | Col 8 | Total correct | Game score | Change vs start, points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting projector | 32 | 32 | 9 | 27 | 100 | 59.84% | — |
| Cross-entropy | 31 | 29 | 22 | 31 | 113 | 59.42% | −0.42 (−0.98 to +0.22) |
| Visual readout | 32 | 32 | 31 | 32 | 127 | 59.11% | −0.73 (−1.46 to 0.00) |
| True half | 32 | 32 | 32 | 32 | 128 | 59.16% | −0.68 (−1.42 to +0.05) |
| Unguided | — | — | — | — | — | 58.52% | −1.32 (−2.69 to +0.05) |

The second panel screened 1,130 turn-four candidates and skipped 763 earlier endings. **The true-half penalty did not meet the replication criterion.** It pointed in the same direction, but the upper bound crossed zero. The cross-entropy model again gained 13 correct answers on column seven (+40.63 points, +21.88 to +59.38). It also lost three net answers on column six. The same frozen-feature classifier scored 127 of 128 on this panel.

Neither panel demonstrated a game-score gain from learning location. It would be premature to call the original errors strategically beneficial. A useful next experiment would learn the value of each order from separate training continuations, allowing the player to defer when the orders have similar value. Keep the visual readout frozen and compare it with both a model that sees no board and one given the true half. This would test whether the player can learn when the ring matters.

## Reproduce or use the controller

The [turn-four controller](play.py) receives only a rendered board for prediction. Use the selected cross-entropy projector from the local run on the first four archived positions as follows.

```bash
.venv/bin/python -m research.relearn.play --model ce 0 1 2 3
```

The other choices are `start`, `reward`, `blend`, `readout`, `cutoff` and `gap`. The arena’s default policy is unchanged. The [archive](../data/relearn.zip) contains JSON logs and no weights. Keep the tracked `research/data/alignment.zip` in place. With the development dependencies, verify the results on CPU from the repository root.

```bash
set -e
work=$(mktemp -d)
py=.venv/bin/python
unzip -q research/data/relearn.zip -d "$work"
"$py" -m research.relearn.analysis --root "$work/relearn" --verify
"$py" -m research.relearn.publish --root "$work/relearn" --output "$work/page.html"
cmp docs/relearn.html "$work/page.html"
"$py" -m research.relearn.plot --root "$work/relearn" --output "$work/plot.png"
```

This reconstructs the images, validates model identifiers, input hashes, option margins, schedules and checkpoint choices, checks branch structure, and recomputes outcomes and intervals. Recomputing neural predictions requires the trained models. With the original Champion checkpoint, rerun the simulator using `"$py" -m research.relearn.games --root "$work/relearn" --replay` and again with `--replica`.

For fresh training use the [same Qwen revision, dependencies and original projector](../intervention/results.md#reproduction) on Apple Silicon. Start with a fresh results directory. Keep the Metal jobs sequential.

```bash
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
"$py" -m research.relearn.games
"$py" -m research.relearn.games --replica
for stage in learn blend score readout; do
    "$py" -m research.relearn."$stage"
done
"$py" -m research.relearn.score --replica
"$py" -m research.relearn.analysis
"$py" -m research.relearn.publish --output /tmp/relearn.html
"$py" -m pytest -q tests/test_relearn.py
```
