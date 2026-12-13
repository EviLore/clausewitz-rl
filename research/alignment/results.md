# Why does Qwen miss column seven?

**The crossing-trained visual projector made Qwen more likely to say left near the center. Moving the two halves apart at inference corrected 23 of 25 column-seven errors on new boards.** The model went from 7/32 to 30/32. Putting exactly the same extra pixels around the outside gave 6/32. Across four central columns, the center gap fixed 32 errors and introduced none.

![The same ring shown with the original board, equal outer padding and a center gutter](../data/alignment.png)

[Inspect all 32 boards](https://www.tylermalka.com/clausewitz-rl/alignment.html) · [Test design](protocol.md) · [Projector comparison](transfer.md) · [Recorded predictions](../data/alignment.zip) · [Previous study](../selective/results.md)

## What failed?

On a 12-column schematic, Qwen3.5-4B chooses which half contains a yellow ring around a blue disc. The correct answer changes from left to right between columns six and seven. In our earlier continual learning experiment, every one of 30 trained checkpoints missed the same five rings. All five were in column seven. The checkpoint already had the problem before ring training or replay.

We reproduced the exact input hashes, option margins and answers from the earlier 16-board follow-up. We then used those boards for development. With the crossing-trained visual projector, the unmodified image gave 16/16 correct in column six and 4/16 in seven. **The failure moved with the image.** Mirroring the 16 column-six examples into seven gave 3/16 correct. Mirroring the 16 column-seven examples into six gave 14/16. We reversed the expected answers for the mirror. Adding explicit column ranges to the question gave 2/16 in seven.

The processor supplied 18 × 18 patches of 16 pixels each for the 288 × 288 board. After spatial merging, that is 9 × 9 visual tokens. Columns six and seven have centers at x = 132 and 156, both in the central 32-pixel region from 128 to 160. This suggested that patch alignment might explain the errors. The table tests that idea. All entries use the same crossing-trained weights. Each cell counts correct answers out of 16.

| Development image | Visual tokens | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Original | 81 | 16 | 4 | 13 |
| 16 px above and below | 90 | 16 | 3 | 14 |
| 16 px on each side | 90 | 16 | 5 | 14 |
| 32 px in the middle | 90 | 16 | 9 | 16 |
| 32 px on each side | 99 | 16 | 6 | 15 |
| **64 px in the middle** | **99** | **16** | **15** | **16** |
| 48 px on each side | 108 | 16 | 5 | 15 |
| 96 px in the middle | 108 | 16 | 15 | 16 |
| Resize to 352 × 352 | 121 | 16 | 3 | 15 |
| Resize to 384 × 384 | 144 | 16 | 7 | 15 |

Putting the centers in different merged regions with 16 pixels of padding per side helped only one additional board. The strongest control compares two images of 352 × 288 pixels. Take the 32 pixels of neutral padding at each edge and move them into the middle. Each half moves one full visual region, preserving the position of each pixel within its patch and merged region. The colors, token count, scale, question and weights stay fixed. The gap makes the boundary explicit and moves the ring away from the middle. This comparison cannot separate those two effects or identify a specific internal circuit.

## Did it work on new boards?

We selected the width that got the most development answers right across all three columns. Both 64 and 96 scored 47/48, so the [predefined tiebreaker](protocol.md) chose 64. We locked that choice before collecting confirmation predictions.

| New positions | 5 (left) | 6 (left) | 7 (right) | 8 (right) | Both 6 and 7 | All four |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 32 | 32 | 7 | 22 | 7 | 7 |
| Outer padding | 32 | 32 | 6 | 23 | 6 | 6 |
| **Center gap** | **32** | **32** | **30** | **31** | **30** | **29** |

Each count is out of 32. The primary column-seven gain was **+71.88 percentage points** (paired 95% interval +56.25 to +87.50). The lower bound was positive and no neighboring column regressed, satisfying both requirements. Against the same-size border the gain was +75 points (+59.38 to +87.50). Total accuracy went from 93/128 to 125/128, a gain of 25 points (+18.75 to +31.25). We resampled eight whole boards per campaign with replacement, 20,000 times with seed 2026, taking the 2.5th and 97.5th percentiles. These intervals describe board variation for fixed weights. The other comparisons are descriptive.

We took one new turn-four position per campaign × site × starting side. The generator screened 325 turn-four candidates, skipping 421 earlier endings. The first eligible position in each of 32 slots had friendly discs in columns five through eight. We marked the lowest-ID friendly disc in each of those columns separately, holding the board fixed. Different columns can have pieces at different heights. These results describe eligible positions. We used both answer orders for every decision. If the A minus B margins are *a* with left first and *b* with right first, the combined score for right is (*b* − *a*) / 2. Positive scores choose right.

## How much does absolute position matter?

We drew a row of identical blue discs in columns five through eight on eight development backgrounds, using rows three through ten. We changed only the marker within each row. These are artificial inputs. Moving the entire board 24 pixels right inside a 320-pixel frame increased column seven's rightward score in seven of eight rows, by 1.91 log-odds units on average. Accuracy rose from 1/8 to 3/8. At the same x = 160, column six on the right-shifted board averaged −6.92 and column seven on the left-shifted board averaged −4.10. This rules out a decision based solely on the ring's x-coordinate. With a 64-pixel center gap the model got 7/8 right in column seven and 8/8 in each of the other three columns.

## Did training change the bias?

We held the model revision, images, language weights and prompts fixed and switched the six BF16 tensors in the visual projector. This [secondary comparison](transfer.md) used the same 32 new positions. It was motivated by a difference on the development boards.

| Projector and image | 5 | 6 | 7 | 8 | Total correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Qwen, plain | 31 | 26 | 20 | 31 | 108/128 |
| Crossing-trained, plain | 32 | 32 | 7 | 22 | 93/128 |
| Original Qwen, gap | 32 | 32 | 29 | 32 | 125/128 |
| Crossing-trained, gap | 32 | 32 | 30 | 31 | 125/128 |

**On plain boards the trained projector shifted all 29 changed answers toward left.** Seven became correct on the left. Twenty-two became wrong on the right. In column seven the training difference was −40.63 points (−56.25 to −25). The mean combined log odds for right shifted from +0.40 to −3.62. This is a direct effect of substituting this projector. It already existed before the 30 subsequent continual learning runs. The original model also made 12 mistakes there, so attributing the entire failure to training would go too far.

The gap improved column seven for the original model by 28.13 points (+9.38 to +46.88). With the gap, the difference between projectors in column seven was +3.13 points (−6.25 to +12.50). They tied in aggregate but disagreed on four individual images. This comparison is specific to one crossing checkpoint.

## Did it fix the original mistakes?

We reloaded the 30 fitted checkpoints by their archived weight hashes and asked all 32 historical ring questions again with the locked gap. The five persistent errors appeared once per checkpoint, giving 150 opportunities for correction on just five distinct images. **126 of those 150 answers became correct.** We also recovered all 20 other errors. Across the 960 decisions, accuracy rose from 790 to 936 correct. No previously correct answer became wrong.

| Historical board | Projector corrected / 15 | With LoRA corrected / 15 |
| --- | ---: | ---: |
| 140900 | 15 | 15 |
| 150800 | 12 | 12 |
| 160600 | 11 | 11 |
| 160800 | 14 | 14 |
| 170600 | 11 | 11 |

Twenty-two checkpoints scored 32/32. All remaining errors came from stream 71. In that stream both model variants scored 29 without replay, 32 with random replay, 29 with uncertainty, 28 with balanced selection and 30 with gradient selection. The paired projector-only and joint checkpoints made identical decisions with the gap across all streams. The same rendering change exposed differences among training streams that the five shared mistakes obscured. We revisited these examples because they failed. The independent 32-board study above is the test of generalization. These related checkpoints and reused images cannot determine which replay method is best.

## What was left?

All three remaining errors occurred when the model chose B in both orders, more strongly when B meant left. They were column seven on boards 241000 and 250010 and column eight on 246000. Listing left first alone got all 128 right. We discovered this after looking at the answers. We kept both prompts for the primary result and [specified a new check](order.md) before scoring 32 more boards.

| Second panel, 64-pixel gap | 5 | 6 | 7 | 8 | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both orders | 32 | 32 | 29 | 32 | 125/128 |
| Left first | 32 | 32 | 31 | 32 | 127/128 |
| Right first | 32 | 32 | 23 | 29 | 116/128 |

Left first had two gains and zero losses versus the combined rule. Its gain of +1.56 points had a paired 95% interval of 0 to +3.91. The lower bound touched zero, so this did **not** meet the threshold for concluding that one order performs better. Of the 11 cases where orders disagreed, two combined answers were wrong. Of the 117 agreements, one was wrong. In the first panel the corresponding counts were 3/12 and 0/116. Order sensitivity flags some difficult cases while missing others.

## Use the fix

The [localization helper](../../clausewitz/llm/spatial.py) takes the existing Qwen policy and a 288 × 288 RGB image. It inserts a 64-pixel neutral strip between the two halves without reading the marker position or any game state. No labels, coordinates, changes to the question or extra learning are needed. The cost goes from 81 to 99 visual tokens per prompt (+22%). Both options still trade places in a second prompt.

```python
from clausewitz.llm.spatial import locate_ring
from research.selective.learn import model

policy, _ = model("projector")
answer = locate_ring(policy, board)
```

With the same local assets, run `python -m research.alignment.locate board.png`. The transform is opt-in for the ring question. It changes apparent distances across the midpoint, so the game renderer, move selection, crossing task and historical evaluations retain their original images. This study measures perception. A claim about game strength would require an end-to-end match comparison.

## Reproduce

Use the development dependencies from the repository root. The CPU verification rebuilds observations from game prefixes, checks both prompt orders and choices against saved margins, repeats the width selection and recomputes the results. Keep the tracked `research/data/selective.zip` available. Neither archive contains model weights.

```bash
set -e
work=$(mktemp -d)
py=.venv/bin/python
unzip -q research/data/alignment.zip -d "$work"
for stage in analysis transfer retest; do
    "$py" -m research.alignment."$stage" --root "$work/alignment" --verify
done
"$py" -m research.alignment.order --action verify --root "$work/alignment"
"$py" -m research.alignment.publish --root "$work/alignment" --output "$work/page.html"
cmp docs/alignment.html "$work/page.html"
"$py" -m research.alignment.plot --root "$work/alignment" --output "$work/figure.png"
```

With the original Champion checkpoint, additionally run `"$py" -m research.alignment.worlds --root "$work/alignment" --replay` to regenerate the prefixes. Repeat with `"$py" -m research.alignment.order --root "$work/alignment" --action replay` for the separate option-order test. For fresh inference use Apple Silicon, the [original Qwen revision and crossing projector](../intervention/results.md#reproduction), and a new results directory. The last historical check uses the 30 saved [selective replay checkpoints](../selective/results.md#reproduce-the-analysis) under `results/selective`. Run the model jobs in sequence.

```bash
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
for stage in worlds probe controls; do "$py" -m research.alignment."$stage"; done
"$py" -m research.alignment.analysis --confirm
"$py" -m research.alignment.transfer
"$py" -m research.alignment.retest
"$py" -m research.alignment.order --action collect
"$py" -m research.alignment.order --action infer
"$py" -m research.alignment.publish --output /tmp/alignment.html
"$py" -m pytest -q tests/test_alignment.py
```
