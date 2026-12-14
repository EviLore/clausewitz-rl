# Waterloo · What kind of loss was it?

[Compare two standing armies](../../docs/grand.html?history=1&plan=21&seed=18013&report=1) · [Prevent a collapse](../../docs/grand.html?history=1&plan=21&seed=10001&report=1) · [See a 0–0 defeat](../../docs/grand.html?history=1&plan=22&seed=10006&report=1) · [Methods and data checks](phase3-summary.cjs)

**Holding preserved more of the French army. It never improved the points margin in a matched pair where both games were decided on points.** Every plan lost against ordinary Coalition staff on all 88 seeds. This result applies to the tested scripts on this map. No model was trained. The game and RL reward still use [one victory rule](universal.md).

## What the score hides

When one side breaks, the verdict takes precedence over points. Record when that happened, which armies broke and what strength escaped. A single Coalition army breaking can leave the other one standing. If both sides stand, compare their sustained scores. Keep the score distribution separate from the probability of surviving to a points decision.

| France after the first warning | Collapses | Losses on points | Mean deficit in those losses | One objective could reverse score | Mean French ready share over all 88 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary staff | 26 | 62 | 6.7 | 8 | 30.8% |
| Keep holding | 10 | 78 | 6.9 | 2 | 39.8% |
| Resume immediately | 85 | 3 | 7.0 | 0 | 1.5% |
| Hold 30 minutes, then resume | 78 | 10 | 6.9 | 0 | 4.9% |
| Resume when 55% becomes unreachable | 82 | 6 | 7.0 | 0 | 3.0% |

The [end report](../../docs/grand/debrief.js) computes ready strength as a percentage of strength deployed to date, including zero ready strength for a broken army. Readiness reflects fatigue, morale, supply and disorder. It is not a casualty count. The report also shows supplied ready strength near objectives, counting each formation once, and escaped strength.

- **Seed 10001.** Ordinary France broke at 19:10. Holding left 45.5% ready and scored La Haye Sainte. France still lost 1–8.
- **Seed 18013.** France stayed organized in both games. At the 16:00 warning the plans diverged. Holding lost Hougoumont, changing 2–7 to 1–8. The French ready share fell from 43.7% to 42.9%.
- **Seed 10006.** Immediate resumption ended in a French collapse and a 0–0 score with no closing checks. Across that plan, 19 defeats displayed 0–0. Four games ended before the first check.

A three-point objective transferred from the winner to the loser changes the margin by six. An unscored objective adds only its own value. The report gives the fewest changes that would strictly reverse the result assuming continued organization. It makes no claim about whether the necessary moves were possible. Of 62 ordinary points defeats, eight were 2–7, one was 1–7 and 53 were 1–8. Even in the eight that could reverse on one transfer, France secured neither three-point objective during any of the six checks.

## Same position, different decision

Comparing the averages alone mixes in different survivors. Holding saved 16 armies and broke none that ordinary staff had preserved. Of the 62 pairs where France stood under both plans, the margin was unchanged in 54 and worse in eight. Of 85 games with La Haye Sainte secured at the warning, ordinary staff scored it in 61 and Hold in 76. Plancenoit was secured in 76 at the warning. No French recovery plan scored it at the close.

Ordinary staff issued a new March, Press or Screen order after warning in all 88 games. This measures orders issued, not arrival. In 50 games France returned to steady at least once. Only 19 starts already had a strength ceiling below 55%. All 88 eventually spent at least one wavering turn below that ceiling. For any army without new arrivals, even perfect readiness cannot exceed rounded remaining strength divided by committed strength. Lifting the wavering pause once this happened increased collapses to 82. The warning is often a symptom of earlier losses.

Two exploratory changes assigned the French Guard to Plancenoit while retaining ordinary recovery and the shared order limit. From the opening this changed orders on 88 seeds and all 88 French armies broke. At the warning it changed orders on 49 seeds and 41 of the 88 armies broke. Neither assignment scored Plancenoit. The opening changes the game before the warning and is compared from turn one.

## The Coalition comparison exposed an error

Independent branches changed only Anglo-Allied recovery. Keeping that army on Hold produced zero Anglo-Allied collapses. Immediate resumption produced 57, a 30-minute wait produced 40 and lifting the pause at the strength ceiling produced 23. The Coalition still won every game and scored Plancenoit in all 88 games under each plan. On immediate resumption, 14 games ended 2–4 with France still standing. Breaking one Coalition army does not decide the game.

**Correction to Phase 2.** The older cautious script applied the five-order limit before removing proposals for armies already on Hold. Discarded proposals could crowd out Prussian orders. In [96 reruns](phase3-budget.json) against that opponent, filtering those armies first changed the French record from 14 wins, 18 draws and 64 losses to 96 losses. Both scripts retain the original headquarters exclusion. Ordinary staff did not use this filter. Compare [the archived win](../../docs/grand.html?history=1&plan=10&seed=9014&report=1) with [the corrected loss](../../docs/grand.html?history=1&plan=32&seed=9014&report=1). The old result is evidence of a scripting artifact.

## Reproduce

The study uses seeds 10001–10024, 18001–18032 and 23001–23032. The first 56 repeat Phase 2 controls. These are matched simulations with repeated controls, not independent historical observations. The 96 audit reruns use seeds 9001–9048 twice. The [runner](phase3.cjs) saves the first actionable wavering or critical position separately for each army. It restores that position for each plan, verifies opposing orders through the first difference and checks the repeated controls. The opponent follows the same policy and may respond to changed positions. All plans respect ordinary order capacity. Resume lets staff review wavering commands while retaining critical rest, fatigue and supply checks. Keep holding issues Hold orders as capacity permits. The [browser replay](../../docs/grand/recovery.js) uses the same rules. Select **Revisit warning**, then **Take command** to play a branch without replacing the saved campaign.

Run the summary on existing files, or regenerate them from the repository root.

```sh
cd research/grand
for start in 10001 18001 23001; do
  n=32
  if [ "$start" = 10001 ]; then n=24; fi
  node phase3.cjs France "$start" "$n" > "phase3-france-$start.json"
  node phase3.cjs Anglo-Allied "$start" "$n" > "phase3-allies-$start.json"
  node phase3-allocation.cjs "$start" "$n" > "phase3-allocation-$start.json"
done
node phase3-budget.cjs > phase3-budget.json
node phase3-summary.cjs
node --test phase3.test.cjs
```

**[Phase 4 follow-up](phase4.md).** Branch earlier, before Plancenoit first loses support. Track flag ownership, supplied presence, opposing pressure and command delays separately. Use the same trials on fresh seeds. Check whether any policy can improve both survival and sustained control against ordinary staff before using Waterloo alone to evaluate learning.
