# Thirty checkpoints, five stubborn mistakes

**Every training run missed the same five rings. All five were in column seven, the first column on the right.** In a follow-up on 16 new boards, the starting Qwen3.5-4B projector found the correct half on 4/16 boards in column seven and 13/16 in column eight. Both require the same answer. The difference was 56.25 percentage points (paired 95% interval 25 to 81.25).

![Qwen answers left, left, right when the ring moves across columns six, seven and eight](../data/seventh-column.png)

The primary result was a tie. All 30 trained checkpoints answered every crossing question correctly. Neither gradient selection nor adding language LoRA demonstrated an advantage over random replay. A separate historical control showed that the same evaluation could detect loss and recovery. [Read the column follow-up](#did-the-column-effect-repeat) or inspect the runs below.

[Try the replay selector](https://www.tylermalka.com/clausewitz-rl/selective.html) · [Design recorded before evaluation](https://github.com/EviLore/clausewitz-rl/blob/93dc64aba3031b34dd4690860721090e363e8cdd/research/selective/protocol.md) · [CPU verification bundle](../data/selective.zip) · [Previous experiment](../intervention/results.md)

## A matched test of rehearsal

In the previous study, four replay updates preserved a crossing skill while the model learned to locate a gold ring. We had one training sequence and one set of memories. We wanted to know whether **choosing the memories** would help. We also wanted to know whether allowing some language weights to adapt would change what the model forgot.

We changed the timing of replay to make a controlled comparison. First we trained Qwen3.5-4B on eight new ring pairs. Then we saved the model and started every replay strategy from those exact weights, with fresh Adam state. Each replay branch got four updates. The no-replay control is the checkpoint immediately before those updates. This measures recovery after switching tasks. It cannot establish which method best prevents forgetting during training.

We ran that experiment with three disjoint streams of midgame boards, seeds 71–73. Each stream included one board per starting side per campaign, with campaign order shuffled. Each pair shows two placements of the ring on otherwise identical images. We trained on both placements. The old task asks about the location of a crossing on one central and one split layout. The 16 memories come from the original crossing training data. They cover every combination of four campaigns, two starting sides and two offered flanks.

| Selector | How it spends four slots |
| --- | --- |
| Random | Draw four pairs without replacement. |
| Uncertainty | Take the four pairs whose less certain answer has the lowest absolute log odds before the ring task. |
| Balanced | Randomly assign one start/flank combination to each campaign, using every combination once. |
| Gradient | Choose the four pairs with the largest predicted drop in correct log odds over the eight new updates. |

Within each stream we used a shared random order to replay the selected pairs. The two model variants used the same starting projector, the same board streams, and the same random draws. One trained only the six BF16 tensors in Qwen’s visual projector. The other also trained rank-four LoRA adapters in the last two language blocks, with scale eight, zero dropout and initialization seed 42. Both used Adam at 0.00001 and global gradient clipping at one. The objective maximizes exact expected binary reward over the two options with a KL penalty of 0.10 to the original model on those inputs. The two options trade places in a second prompt. We combine their log odds with opposite signs to remove a fixed preference for the first letter.

## Held-out results

The evaluation panel has eight new world families with two layouts, two start sides and two questions per layout and side. Asking about the center versus the left or right flank keeps the image and correct option index fixed. We also used 16 fresh midgame boards with two ring placements each. Every checkpoint answered the same 64 crossing and 32 ring questions. Training, candidate selection and held-out examples have disjoint prompt-image identities.

| Training | Projector crossings | Projector rings | With LoRA crossings | With LoRA rings |
| --- | ---: | ---: | ---: | ---: |
| Before learning rings | 64 | 27 | 64 | 27 |
| After eight ring pairs | 64 / 64 / 64 | 26 / 26 / 27 | 64 / 64 / 64 | 26 / 27 / 27 |
| Random replay | 64 / 64 / 64 | 26 / 26 / 27 | 64 / 64 / 64 | 25 / 27 / 27 |
| Uncertainty replay | 64 / 64 / 64 | 26 / 26 / 27 | 64 / 64 / 64 | 25 / 26 / 27 |
| Balanced replay | 64 / 64 / 64 | 26 / 26 / 27 | 64 / 64 / 64 | 26 / 26 / 27 |
| Gradient replay | 64 / 64 / 64 | 26 / 26 / 27 | 64 / 64 / 64 | 26 / 26 / 27 |

Each triplet gives the number correct in streams 71, 72 and 73. The initial models were evaluated once each. All 30 fitted checkpoints had distinct weight hashes.

**Gradient selection tied random replay in all three projector streams.** Their paired crossing difference was exactly zero with a collapsed bootstrap interval [0, 0]. There were no old-task errors to recover on this panel. The average projector ring difference was also zero. The prespecified recommendation criteria failed. With LoRA, gradient selection gained one ring answer in the first stream, lost one in the second and tied in the third. Its crossing advantage remained zero.

**No checkpoint fixed a single initial ring mistake.** Looking at answer identities revealed that the same five images were missed every time. Only two other images ever changed status, both from correct to incorrect. All five persistent errors were in column seven, which contained exactly five test rings. We investigated that observation on additional boards below. The crossing and ring results together show why perfect retention is ambiguous here. The model also failed to improve on the new test set.

The reported 95% intervals resample whole families within each campaign 20,000 times after averaging over streams. The ring analysis resamples whole midgame boards. Both keep paired answers together. With only two crossing families per campaign, intervals can be very narrow or collapse when checkpoints give the same answers. They describe variation over this panel conditional on the fitted models. The streams share a starting model, candidate bank and evaluation set. The 30 trained checkpoints are not independent replicates.

## Could gradients identify the memories at risk?

For each memory, take the less certain of its two answers before ring training. Let its signed correct log odds be *m*. We differentiate *m* at the starting checkpoint and project the gradient onto the actual change in trainable weights over the new task. Our predicted drop is the negative of this dot product. A large positive value predicts that learning the new skill will weaken the old answer.

This is inspired by [Aljundi et al., Online Continual Learning with Maximal Interfered Retrieval](https://proceedings.neurips.cc/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html). Their approach retrieves memories expected to suffer under a foreseen update. We used the observed eight-step displacement, a first-order margin approximation and a single replay block. All choices were locked before measuring how much the candidate answers actually changed. This extra measurement lets us separate predicting a vulnerable example from training a model that generalizes better.

| Weights | Stream | Gradient rank correlation | Uncertainty rank correlation | Gradient error | Zero-change error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Projector | 71 | −0.10 | +0.59 | 19.36 | 1.15 |
| Projector | 72 | −0.24 | −0.71 | 4.53 | 2.08 |
| Projector | 73 | +0.39 | −0.21 | 14.89 | 1.43 |
| Projector + LoRA | 71 | +0.01 | +0.56 | 19.56 | 0.71 |
| Projector + LoRA | 72 | −0.14 | −0.58 | 4.86 | 2.23 |
| Projector + LoRA | 73 | +0.39 | −0.08 | 15.13 | 2.14 |

**Every old answer in the memory pool remained correct after ring training in all six runs.** There were no binary failures there for a selector to detect. The gradient forecast had greater mean absolute error than predicting zero change on every stream. Its rank correlation varied from −0.24 to +0.39. The uncertainty ranking also changed sign. Both model variants selected exactly the same four memories for each stream, even under the gradient rule.

The pretraining crossing examples were easy. Even the least confident original answer had a signed margin of 9.375, equivalent to a correct-option probability above 99.99%. The gradient method follows the same initially less certain member of each pair throughout. The highest-risk answer within a pair could change as the model learns.

Spearman correlations rank the same 16 old examples within each stream, with average ranks for ties. A positive correlation means higher scores tended to identify larger measured drops. Mean absolute error compares predicted and measured log-odds changes. We added the comparison to a zero-change forecast after seeing large gradient scores on the first stream. These are exploratory diagnostics on reused training memories.

### Implementation checks

Qwen’s fast Metal inference kernel did not support reverse-mode differentiation. We computed sensitivities on its differentiable training path with dropout disabled. At the same weights, the average absolute difference between the two paths was 0.129 log-odds units across the 16 selected members, with a maximum of 0.313 in each model variant. We recorded both readings and verified that computing gradients left the trainable tensors unchanged. Member selection and measured changes use the inference path. The difference in numerical paths and the size of the parameter movement both limit interpretation of the approximation.

The gradient calculation took about 37 seconds for the projector and 46 seconds with LoRA on the local machine, shared across the three training streams per model. These times cover ranking after loading the checkpoints. They exclude training and are hardware- and load-dependent. Other selectors need only a random draw, stored group identifiers or initial logits. Matching replay updates does not match total computation.

## Could this test detect forgetting?

As a [separate timing control](stress.md), we used the previous 12-pair run that had already lost crossing answers. We evaluated its checkpoint on the same new panel. We also restored the full Adam history by repeating its first twelve updates, verified all six tensors matched the historical checkpoint exactly, and continued with four old pairs. The historical interleaved run used the same examples in the same within-task order.

| Schedule | Crossing answers / 64 | Ring answers / 32 |
| --- | ---: | ---: |
| Historical 12 ring updates, no replay | 58 | 29 |
| Historical interleaving, four old pairs | 64 | 28 |
| Same four pairs at end, continue Adam | 64 | 30 |
| Same four pairs at end, restart Adam | 64 | 28 |
| Random at end, restart Adam | 64 | 28 |
| Uncertainty at end, restart Adam | 64 | 31 |
| Balanced at end, restart Adam | 64 | 29 |
| Gradient at end, restart Adam | 64 | 31 |

The new crossing panel could detect a loss. All seven rehearsal conditions ended with all six errors corrected. Continuing Adam after the historical 12 ring updates retained two more ring answers than interleaving. Restarting Adam before the same four examples erased that difference. The historical four include examples outside the 16-candidate bank. The four selectors used only that bank, each with a fresh optimizer.

The two strongest ring scores in this follow-up came from uncertainty and gradient selection. This single stream was selected specifically because it was known to forget. Neither the inputs nor the statistical comparison justify pooling it into the primary result. The result motivates testing optimizer state and timing as separate factors in a larger study.

## Did the column effect repeat?

We [fixed a follow-up](boundary.md) using the initial projector, without adapting it again. We collected one eligible world per campaign and site combination with friendly pieces in columns six, seven and eight. Within each board we moved the ring between those pieces, leaving every other piece in place. The label changes between six and seven, and stays right between seven and eight. Each column has 16 answers. The two guide variants draw a white line two pixels wide across the entire image. The text stays fixed.

| Marker guide | Column 6 · left | Column 7 · right | Column 8 · right |
| --- | ---: | ---: | ---: |
| None | 16/16 | 4/16 | 13/16 |
| Vertical center line | 16/16 | 6/16 | 14/16 |
| Horizontal center line | 16/16 | 3/16 | 13/16 |

**The column effect repeated.** On plain boards, ten answers changed from wrong to correct between columns seven and eight, and one changed from correct to wrong. The net gain was nine of 16, or 56.25 points (paired 95% interval +25 to +81.25). We resampled complete boards within campaign 20,000 times. The interval met the criterion recorded [before scoring the new images](https://github.com/EviLore/clausewitz-rl/blob/767a08cb7d86f39994d864ba7ebc6ca9d1bf77fc/research/selective/boundary.md). The vertical guide gained 12.5 points in column seven versus plain (0 to +25) and 18.75 versus horizontal (0 to +43.75). Neither comparison establishes a reliable improvement.

We considered 65 candidate positions to find 16 with a piece in all three columns. Because we highlight existing units, their rows and local surroundings can differ. This comparison describes eligible natural positions. It cannot isolate whether the errors arise from visual encoding, the language model’s spatial reasoning, the renderer, or a combination. The initial checkpoint already made these errors before the new training. This distinction matters when diagnosing forgetting.

## What to test next

The next experiment should vary what the model sees at the decision boundary. Balance training across adjacent columns, use mirrored boards and a controlled same-row sweep, and vary the image resolution and board offset. Hold out new maps and one rendering style. Require better accuracy in column seven without losing accuracy on the other columns or on crossings. A game experiment then needs a decision whose outcome depends on that distinction. The current study measures perception and retention only.

## Reproduce the analysis

From the repository root, install the development dependencies and run the following commands. Keep the previous study’s tracked `research/data/intervention.zip` in place for verifying the historical schedules. The commands regenerate observations and check choices against option margins, recover the replay selections from their scores, verify update schedules and checkpoint links, then recompute every interval. The archive includes logs and no weights. Recomputing gradients and neural outputs requires the original models.

```bash
set -e
work=$(mktemp -d)
py=.venv/bin/python
unzip -q research/data/selective.zip -d "$work"
"$py" -m research.selective.analysis --root "$work/selective" --verify
"$py" -m research.selective.stress --root "$work/selective" --verify
"$py" -m research.selective.boundary --root "$work/selective" --action verify
"$py" -m research.selective.publish --root "$work/selective" --output "$work/page.html"
cmp docs/selective.html "$work/page.html"
"$py" -m research.selective.plot --root "$work/selective" --output "$work/figure.png"
cmp research/data/seventh-column.png "$work/figure.png"
```

With the original Champion checkpoint, run `"$py" -m research.selective.panel --replay --root "$work/selective"` and `"$py" -m research.selective.boundary --action replay --root "$work/selective"` to check the two sets of midgame prefixes. For fresh training use an empty output directory and the same local [Qwen revision, vision dependencies and starting projector](../intervention/results.md#reproduction). For the historical stress test, retain the previous study’s original `results/intervention` directory with its exposure and replay checkpoints. Run on Apple Silicon with the MLX jobs in sequence.

```bash
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
"$py" -m research.selective.panel
for stage in learn retrieve score; do
    for mode in projector joint; do
        "$py" -m research.selective."$stage" "$mode"
    done
done
"$py" -m research.selective.analysis
"$py" -m research.selective.stress
"$py" -m research.selective.boundary --action collect
"$py" -m research.selective.boundary --action infer
"$py" -m research.selective.publish --output /tmp/selective.html
"$py" -m pytest -q tests/test_selective.py
```
