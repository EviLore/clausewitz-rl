# Waterloo · Does the last half hour matter?

**Archived v6 experiments.** See [Phase 2](phase2.md) for the current mechanics. Reproduce this version in Python with `edition="sustained"`.

[Play Waterloo](../../docs/grand.html) · [Compare scoring rules](../../docs/grand/scoring.html) · [Engine](../../docs/grand/cohesion.js) · [Summary script](universal-summary.cjs)

**Ten minutes changed the outcome.** On seed 10001 France has the same opening and faces the same cautious Coalition in all three branches. Open the reports and inspect the six checks for La Haye Sainte.

| French decision | 20:05 | 20:10 | 20:15 | 20:20 | 20:25 | 20:30 | Final points, France first |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Resume at 20:00](../../docs/grand.html?history=1&edition=sustained&plan=18&seed=10001&report=1) | — | F | F | F | F | F | 1–0 |
| [Resume at 20:10](../../docs/grand.html?history=1&edition=sustained&plan=19&seed=10001&report=1) | — | — | — | F | F | F | 0–0 |

[Keep holding](../../docs/grand.html?history=1&edition=sustained&plan=10&seed=10001&report=1) and France loses 0–2. Both active plans finish with the same 6–3 flag advantage. Only the earlier one secures the farm long enough to score. This example was selected after the runs.

## One rule for Waterloo, Austerlitz and Leipzig

1. Play to the scenario deadline or elimination. At adjudication the sole organized side wins. If neither has an unbroken army with remaining strength, draw. In Waterloo an allied army can continue after its partner breaks.
2. When both stand, count an objective once at its printed value if secured on at least four of the last six resolved turns, including the final turn. Interruptions are allowed. Higher total wins. Equal totals draw.
3. To secure a location, own the flag and have positive supplied ready strength nearby, at least half the opposing local amount. The radius is six hexes on a 64×64 field. Strength adds no points and cannot break a tie. The same test applies to both sides.
4. During play the top bar shows flag values. The Army report marks friendly support and the maximum possible checks given remaining turns. Hidden opposition may invalidate a check. The final report reveals actual control for both sides. A game ending before the window has no observations.

Waterloo resolves turns 103–108 from 20:00 to 20:30. [Seed 1815](../../docs/grand.html?history=1&edition=sustained&plan=0&seed=1815&report=1) ends with 0–9 on flags, 0–6 secured at the close and 0–5 sustained. France broke at 20:05, so collapse decided the game.

## Change orders on fresh seeds

For each seed 10001–10048, save the position before turn 85 with both sides using Hold when wavering. Copy the staff's memory of earlier switches with the snapshot. Each branch changes when France is allowed to resume after at least six turns of regrouping. The policy still needs a suitable formation and nearby objective. In the first column the Coalition keeps its cautious policy. In the second it may resume from turn 103. Orders differed from the corresponding Hold control in 46 of 48 seeds for each active branch.

| Earliest French resumption | [Cautious Coalition](universal-window.json), French W/D/L | [Coalition resumes at 20:00](universal-response.json), French W/D/L |
| --- | ---: | ---: |
| Never | 0 / 1 / 47 | 0 / 0 / 48 |
| 18:30 · turn 85 | 27 / 13 / 8 | 12 / 17 / 19 |
| 19:30 · turn 97 | 28 / 13 / 7 | 20 / 17 / 11 |
| 20:00 · turn 103 | 25 / 14 / 9 | 23 / 11 / 14 |
| 20:10 · turn 105 | 3 / 29 / 16 | 2 / 27 / 19 |
| 20:15 · turn 106 | 3 / 29 / 16 | 2 / 27 / 19 |

Turn 105 leaves exactly four checks. A previously unsecured objective must count immediately to qualify. Against each opponent 27 games at that start ended in 0–0 draws. The rule creates a real timing decision and leaves an incentive to deny points late. These are paired trials on 48 initial conditions. The two opponent schedules and six start times reuse the seeds. They do not establish an optimal switch time.

## Change only the scoring rule

[576 games](universal-replay.cjs) ran from turn one against the archived v5 traces. All matched on length, policy switches, break turns, final flags, standing, final secured locations, ready field strength and every available closing control mask. All 576 winners agreed with the [independent offline scorer](scoring-study.cjs). Of 352 games with both sides standing, 70 outcomes changed, including 47 direct reversals.

To compare opponents fairly, use only the two French policies available against every opponent, seeds 9001–9048. Of those 384 games, collapse adjudicated 85. In the other 299, 53 results changed, 35 reversed directly and draws increased from 1 to 17. The [v5 study](scoring.md) counted 31 wins with no secured ground in that subset. The live rule allows zero.

| Coalition | French Hold wins, v5 → live | French Regroup wins, v5 → live | Live draws, Hold / Regroup |
| --- | ---: | ---: | ---: |
| [Ordinary staff](universal-staff.json) | 42 → 9 | 45 → 40 | 3 / 3 |
| [Hold when wavering](universal-protect.json) | 1 → 0 | 33 → 26 | 1 / 11 |
| [Regroup after wavering](universal-recover.json) | 1 → 0 | 1 → 1 | 0 / 0 |
| [Historical orders](universal-historical.json) | 0 → 0 | 0 → 0 | 0 / 0 |

Each cell compares 48 games. Here Regroup resumes as soon as eligible, without a clock gate. In 47 of 48 games where both sides did that, at least one side collapsed. The stronger result from delaying both sides until 20:00 merits testing against opponents with unknown timing. All policies here are scripted. No model was trained.

## Historical checks and balance

- [Historical field check](universal-field.json), seeds 1501–1548. The Coalition won 48/48. In 46/48 the game also kept Hougoumont in Allied hands, recorded the first capture of La Haye Sainte within half an hour of 18:00 and changed control at Plancenoit at least twice. Ordinary staff also produced 48 Coalition wins but met the combined check zero times.
- [Original audit](universal-audit.json) and [second audit](universal-fresh.json), seeds 1001–1024 and 3001–3024. France broke in all 48 historical references. The Guard reached the ridge area 38 times. The audit recorded no qualifying Guard rally or destruction in the late phase, so **0/48** passed the strict sequence. This proxy needs inspection alongside the replay. A general retreat can differ from the specific repulse being tested.
- Of twelve variations, only suppressing Prussian orders changed the winner, giving France 38 wins in 48 runs. Delaying those orders by 30 or 60 minutes produced none. Removing the western diversion reduced French breaks from 48 to one, yet still produced no French wins.
- [Cross-map check](universal-maps.json), ordinary staff on both sides, 64×64, seeds 10001–10024. France went 0/0/24 at Waterloo, 0/0/24 at Austerlitz and 0/4/20 at Leipzig. At least one side collapsed in all 72 games. This tests a specific staff policy. It cannot isolate map imbalance from policy weakness. Austerlitz and Leipzig use equal formation weights and a normalized field width for range. Detailed command reserves and surveyed scale remain specific to Waterloo.

**Next experiment.** Freeze scoring. Instrument when each side loses readiness, then cross cautious and regrouping policies in both seats with hidden resumption times. Measure collapse, 0–0 draws, held objectives and win rates on unused seeds. Review the Guard proxy separately before calibrating the scenario. This gives a baseline for later testing whether a learned policy can adapt across opponents while retaining earlier skills.

## Interface and reproduction

The browser uses a separate v6 save slot. These experiments use `GrandEnv.reset(edition="sustained")`. In a campaign observation `score` remains flag values, `strategy.victory.observations` contains friendly support, and `strategy.result` is withheld until termination. At termination use `strategy.result.sides[i].score` for sustained points and `winner` for the outcome. Reward stays zero until the end, then +1/0/−1 from the selected seat. Saved simulator state is privileged. Use `edition="logistics"` only to replicate the archived v5 weighted rule. Existing v5 snapshots restore with those rules.

From the repository root, print the summary from the checked-in records with `node research/grand/universal-summary.cjs`. To regenerate the records locally, run the following commands.

```sh
cd research/grand
node waterloo.cjs --universal > universal-field.json
node waterloo-audit.cjs --universal > universal-audit.json
node waterloo-audit.cjs --universal --fresh > universal-fresh.json
for opponent in staff protect recover historical; do
  node universal-replay.cjs "$opponent" > "universal-$opponent.json"
done
node universal-maps.cjs > universal-maps.json
node universal-window.cjs > universal-window.json
node universal-window.cjs --response > universal-response.json
node universal-summary.cjs
```
