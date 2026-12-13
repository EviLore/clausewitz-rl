# Does the map tell us which order wins?

**The projector identified all 64 held-out openings. The rule learned from game outcomes scored 61.96% against TacticalBot, versus 62.30% for the best fixed choice selected on training data.** The paired difference was −0.34 percentage points (95% interval −3.56 to +2.69). The fixed rule remains the benchmark. These data still allow a modest benefit or cost.

![Training selection frequencies and the test advantage over the fixed policy](../data/decisions.png)

## What the model learned

We froze the [previous visual projector](../roadmap/results.md) and changed how the player chooses an order. In the earlier experiment the reward was one for identifying the open sector. Here the reward is the terminal game score, with a draw worth half. The projector supplies one bit of information, its prediction of which of two sectors is open. A two-row table chooses the action with the best average training score for that prediction. A second rule ignores the prediction and chooses the action with the best overall training score.

This is a contextual bandit with full feedback. The simulator supplies the outcomes of every available action under paired random seeds. We can directly estimate the value of each action in each state. Qwen's weights stay unchanged. The map still uses the two highlighted river patterns and Champion still sees the structured game state.

| Training condition | Center | Offered flank | Unguided | Default center |
| --- | ---: | ---: | ---: | ---: |
| All boards | 64.65% | 62.30% | 63.67% | **64.84%** |
| Projector predicts center | 66.21% | 61.33% | 64.26% | **66.80%** |
| Projector predicts flank | 63.09% | **63.28%** | 63.09% | 62.89% |

The first two choices use the previous sector-order template. The fourth is the game's default order, which also points to the center but changes posture and priority. The two learned rules therefore disagree only when the projector predicts a flank opening. The training advantage on those boards was just one game point out of 256. The “offered flank” can be left or right, as specified by the prompt.

The [protocol](protocol.md) fixed the comparison and tie-breaking order before simulation. We locked both rules using only the 32 training pairs. An exploratory check resampled those pairs within campaigns 20,000 times. The fixed choice was selected again 44.2% of the time. The same two-row policy emerged just 11.1% of the time. That instability matters when interpreting the test intervals, which condition on a single training sample.

## Held-out games

| Decision rule | Controlled | Ordinary | Combined |
| --- | ---: | ---: | ---: |
| Learned from outcomes with projector | 59.96% | 63.96% | 61.96% |
| Training-selected fixed choice, default center | 60.45% | 64.16% | 62.30% |
| Learned from outcomes with base Qwen | 60.94% | 63.09% | 62.01% |
| Always follow the opening | 59.18% | 62.79% | 60.99% |
| Projector with swapped predictions | 62.21% | 62.60% | 62.40% |
| Unguided Champion | 64.06% | 60.74% | 62.40% |
| Previous center order | 60.06% | 62.60% | 61.33% |
| Previous offered-flank order | 61.72% | 62.40% | 62.06% |

Base Qwen found 44/64 openings. The projector got every one right, so following it exactly reproduced the true-opening rule. Learning from outcomes improved on that rule by 0.98 points (−0.98 to +2.93). Giving the learned policy its own prediction instead of its sibling's changed the result by −0.44 points (−4.20 to +3.17). The earlier advantage against TacticalBot on the [first panel](../roadmap/results.md) did not reliably carry over to these fresh boards. Different samples and decision rules limit direct comparison.

Each column uses the same frozen executor. The 16 controlled pairs change only the opening. The 16 ordinary pairs use independently generated boards from the two river sites. Scores average both layouts and 16 paired draws per layout. Intervals resample whole pairs within campaign and source. We reserved the training-selected fixed policy as the comparator even though unguided Champion narrowly edged it on the test sample. The secondary contrasts are exploratory.

## Did the preferred action actually reverse?

A reversal requires one action to outperform another by at least 12.5 points on one layout, and the opposite preference by the same margin on the other. The four-action screen chooses the strongest such contrast on eight draws and tests the exact same two actions on 16 new draws. It does not require them to be the top two actions on either layout.

| Pairs | Candidate actions | Selected / 16 | Confirmed / selected |
| --- | ---: | ---: | ---: |
| Controlled | Original two | 3 | 1/3 |
| Controlled | All four | 9 | 2/9 |
| Ordinary | Original two | 5 | 0/5 |
| Ordinary | All four | 10 | 1/10 |

Only the controlled pairs isolate the crossing. We added a third check on the two controlled cases that had repeated. We kept the same two candidate actions for each and used another 64 paired draws. The entries below are score differences in percentage points for the proposed action over its alternative, first on the center layout and then on the split layout. Both numbers had to reach +12.50.

| Pair | Screen, 8 draws | Confirmation, 16 draws | Third check, 64 draws |
| --- | ---: | ---: | ---: |
| 102001 | +25.00 / +25.00 | +18.75 / +18.75 | +9.38 / −7.81 |
| 102010 | +25.00 / +25.00 | +12.50 / +31.25 | +1.56 / −0.78 |

Neither survived the larger check. For 102001, the proposed choices were default center and the offered flank. For 102010 they were the offered flank and the previous center order, exactly the reverse of the opening. All four 95% paired intervals in the third check included zero. These are conditional on two handpicked pairs of layouts. Small effects could still exist. This is a reason to require fresh game outcomes before treating an apparent reversal as a useful replay example.

## Does remembering a separate rule for each campaign help?

The four campaigns produced four distinct two-row tables when trained in isolation. A separate table per campaign scored 61.04%, a difference of −0.93 points from pooling all training games (−3.86 to +1.95). Replacing the table each stage using only the newest games scored 62.30%. On the first three campaigns, the average change from first exposure to the end was +1.69 points for replacement (−2.60 to +5.92), +2.34 for pooling (−0.91 to +5.66) and exactly zero by construction for separate storage. The archive contains every stage by campaign matrix.

With only eight training pairs per campaign the apparent disagreements may reflect noisy estimates. This is a test of small decision tables. It provides no evidence that Qwen itself forgets when updated.

## Next experiment

Move the decision to a point during play when the consequences of choices can diverge. Sample legal midgame states independently of who ultimately wins. Compare continuing the current order, changing it and returning control to Champion. Record how often those choices change the executor's next action, then measure the effect on final score with paired draws. That separates weak control over the executor from a weak connection between immediate choices and game outcomes. Reserve new states for confirmation before training another model.

## Reproduction

The [JSON archive](../data/decision-logs.zip) includes training and test outcomes, input hashes, model margins, the training-only policy lock and the derived results. No neural weights are included. Of 8,704 terminal games, the first 8,192 comprise 2,048 training, 2,048 screening and 4,096 independent-seed test outcomes. The exploratory third check adds 512 games confined to two pairs. Each rule in the primary comparison receives 1,024 test scores across 32 pairs. Reuse of the same simulated branches is intentional.

To verify the metrics from the archive on CPU, use the project development environment with Pillow. The verifier regenerates the prompts and marked maps, checks their hashes and model decisions, validates the simulator settings, refits the tables and recomputes the summaries.

```bash
work=$(mktemp -d)
unzip -q research/data/decision-logs.zip -d "$work"
.venv/bin/python -m research.decisions.analysis --root "$work/decisions" --verify
.venv/bin/python -m research.decisions.recheck --root "$work/decisions" --verify
.venv/bin/python -m research.decisions.plot --root "$work/decisions" --output "$work/decisions.png"
```

For a fresh run, follow the [projector setup](../roadmap/results.md#reproduction). Use the original Champion checkpoint, cached Qwen3.5-4B model and seed-42 merger in `results/roadmap/arms/merger/stage4.safetensors`. The following commands assume the repository root. Use a fresh output directory for new experiments. Pass `--replay` to the games command on an existing run to compare every simulated outcome with its log.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=.venv/bin/python
"$py" -m research.decisions.games
"$py" -m research.decisions.perception
"$py" -m research.decisions.analysis --fit-only
"$py" -m research.decisions.analysis
"$py" -m research.decisions.analysis --verify
"$py" -m research.decisions.recheck
"$py" -m research.decisions.plot
.venv/bin/pytest -q
```
