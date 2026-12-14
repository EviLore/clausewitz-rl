# Waterloo · Why France broke and what happened to the Guard

[Watch the Guard fall back](../../docs/grand.html?history=1&plan=0&seed=1005&report=1) · [Compare a blocked fallback](../../docs/grand.html?history=1&plan=0&seed=1815&report=1) · [Phase 1](universal.md) · [Reproduce the comparisons](phase2-summary.cjs)

**France can now survive a full day under ordinary staff and still lose on ground.** On the 24 original Waterloo seeds, French collapses fell from 24 to 7. All 24 remained Coalition wins. On 32 additional seeds, eight French armies broke and the Coalition won all 32. The new rules also produce a local Guard fallback in 27 of 48 historical runs. The entire historical sequence remains harder to reproduce.

The 1,834 recorded games below include repeated seeds, multiple policies and repeated controls. They are scripted simulations. No learned policy was trained. The rules for victory, the French and Coalition rosters, reinforcement schedule, historical orders, army collapse thresholds and terminal RL rewards stayed fixed.

## Why ordinary staff failed

The old staff decided when to rest using average corps fatigue minus a morale credit. High morale could keep tired formations pressing through an army-wide warning. Once a corps rested briefly it could resume immediately. A second problem persisted when both sides stopped. Adjacent formations on Hold still inflicted losses on each other every turn.

In [v6](phase2-waterloo-old.json), the French first reached critical cohesion around turn 77 on average. They still had 55.9% of their original strength. Mean formation fatigue was 66, morale was 87.6 and no French formations were out of supply at that first critical reading. In an average game, at least one French formation had a Press order on 32.1 resolved turns from the first warning until collapse or the deadline. That figure is 5.0 under the new rules. This measure includes persistent orders and any later resumption.

| Ordinary staff on both sides, seeds 10001–10024 | French collapses | French wins |
| --- | ---: | ---: |
| [Previous game and staff](phase2-waterloo-old.json) | 24 | 0 |
| [New staff alone](phase2-waterloo-staff.json) | 14 | 0 |
| [New local mechanics alone](phase2-waterloo-mechanics.json) | 24 | 0 |
| [Both changes](phase2-waterloo-live.json) | 7 | 0 |
| [Both changes on 32 additional seeds](phase2-waterloo-check.json) | 8 | 0 |

Both seats receive the same staff changes. The comparison measures the effect on a matchup. It cannot attribute that effect to one seat in isolation. The old staff actually reached critical cohesion earlier with the new local mechanics alone, around turn 61. Command decisions matter to this fix.

- **Staff recovery.** A wavering or critical army prioritizes Hold. A corps averaging 65 fatigue rallies until it falls to 30 or below. A disconnected formation on half stock or less can prompt a return toward a supply source. Automatic advice respects pending orders, Reserve and Withdraw. A player can override rest with an explicit main effort. At Waterloo the staff checks friendly coverage before leaving an unthreatened assignment to support another flag.
- **Passive contact.** Two sides on Hold, Reserve or Rally can stay adjacent without automatically trading losses. Either side can renew a contest.
- **Diagnostics.** Expand *At collapse* in the Army or Field report. The game preserves deployed, remaining and ready strength, shock and the counts of tired, shaken, disordered and unsupplied formations immediately before retreat. These groups overlap. Python exposes the reading through `strategy.armies[i].readiness`, restricted to friendly armies during play.

## The Guard

On [v6 seed 1815](../../docs/grand.html?history=1&edition=sustained&plan=0&seed=1815&report=1), fresh Guard formations crossed most of the field before entering contact. They were exhausted but still had ample morale when France broke at 20:05. The old local fallback required morale below 12. The army could therefore route as a whole without any of the four advancing Guard counters suffering a local reversal.

The [engine](../../docs/grand/engine.js) now checks all formations on both sides against the same pre-loss neighborhood. A formation on Press must take a hit, reach at least 85 fatigue including that hit, have morale minus the hit below its resulting fatigue, and face more adjacent ready strength than itself and its adjacent friends combined. It then becomes disordered and tries to move one hex closer by route cost to its command base. When blocked, it rallies in place. These thresholds are gameplay assumptions. They have no Guard, faction, time or location condition.

The [replay observer](../../docs/grand/waterloo.js) follows the four counters assigned to the final advance. For a confirmed fallback, the **same** counter must reach the crest or a neighboring hex and subsequently experience a forced displacement, possibly on that turn, strictly before army collapse. A voluntary Rally, a different counter falling back, being blocked and general retreat do not qualify. This establishes a local reversal. It cannot establish a repulse of the entire Guard.

| Historical orders | Local fallback | French army breaks | Coalition wins |
| --- | ---: | ---: | ---: |
| [Phase 1, original audit](universal.md) | 0/48 under the earlier rally or dispersal check | 48/48 | 48/48 |
| [Disable exhaustion check only](phase2-noCheck.json) | 0/48 | 47/48 | 48/48 |
| [Allow continued passive losses](phase2-noTruce.json) | 14/48 | 48/48 | 48/48 |
| [Full v7](phase2-historical-live.json) | 27/48 | 41/48 | 48/48 |
| [Full v7, additional seeds](phase2-historical-check.json) | 21/32 | 24/32 | 32/32 |

V6 did not record forced displacement separately, so its earlier result uses the original proxy. The two v7 comparisons use the new observer. On seed 1005 the group reaches the ridge area at 19:45, a counter falls back at 20:00 and France breaks at 20:15. On the default seed 1815 the observer records a blocked setback and France breaks at 20:30. Neither outcome is forced.

## How close is the simulation?

- The [first](phase2-audit.json) and [second](phase2-fresh.json) audits cover seeds 1001–1024 and 3001–3024. The Guard reaches the ridge area before collapse in all 48. Twelve games have a blocked setback but no qualifying fallback. **14 of 48 pass every historical check**, up from zero under the earlier audit. Of the 13 fallback games missing another check, 12 miss the general retreat and one misses the capture window at La Haye Sainte.
- Across all 48, the retreat check fails in 16 games. Seven French armies never break and nine break in the last two turns. The audit still requires at least half the French counters present at both 19:30 and the close to finish at least three rows farther south. This is a genuine remaining timing discrepancy.
- On the [separate field sample](phase2-field.json), seeds 1501–1548, historical orders keep Hougoumont 48 times, change Plancenoit at least twice 48 times and capture La Haye Sainte within half an hour of 18:00 in 45 games. The combined check passes 45 times, down from 46. Ordinary staff wins as Coalition 48 times but passes the combined historical check zero times.
- Of twelve variations to historical orders, only suppressing Prussian orders changes any winners, yielding 29 French wins in 48 games. Skipping the first French centre order prevents all 48 French collapses while losing every game. Survival and victory are separate outcomes.

## Transfer and decision quality

Austerlitz and Leipzig used an immediate supply cutoff at 46% of the shorter map dimension. At turn ten the French averaged 27.8 and 15.7 unsupplied formations respectively. Both maps now use the same 60% range, carried supply, refill and rear command rules as Waterloo. No formation has exhausted its 12-turn reserve by turn ten. The supply-only comparison changes the whole logistics package together. Map geometry and force weights on these two maps remain approximate.

| Map | V6 French collapses | Supply changes alone | Full changes | New seeds, French W/D/L |
| --- | ---: | ---: | ---: | ---: |
| Austerlitz | 24/24 | [2/24](phase2-austerlitz-supply.json) | [0/24](phase2-austerlitz-live.json) | [20/2/10](phase2-austerlitz-check.json) |
| Leipzig | 24/24 | [3/24](phase2-leipzig-supply.json) | [5/24](phase2-leipzig-live.json) | [16/1/15](phase2-leipzig-check.json) |

**Correction.** The [Phase 3 audit](phase3.md) found that the cautious opponent could discard Prussian orders. Its 14 French wins and 18 draws disappeared when the order budget was corrected. The following numbers describe the archived policies.

The [384 previous matchups](phase2-paired.json) now yield just 14 French wins, all against the cautious opponent. Hold and Regroup each win seven times there. Neither wins against ordinary Coalition staff. The earlier advantage of regrouping does not survive these changes. The policies use the new shared staff where applicable, so these are replays of decision rules, not identical action sequences.

The [existing eastern opening](phase2-opening.json) still wins 32/32 against the historical timetable on seeds 18001–18032. That falls to 4/32 against the existing scripted response and 0/32 against ordinary staff. Compare seed 18001 against the [timetable](../../docs/grand.html?history=1&plan=3&seed=18001&report=1), [response](../../docs/grand.html?history=1&plan=4&seed=18001&report=1) and [staff](../../docs/grand.html?history=1&plan=5&seed=18001&report=1).

**Follow-up completed in [Phase 3](phase3.md).** Test whether the new staff gives up too much ground while recovering. Branch the same positions at first warning, vary recovery decisions for one side at a time and measure objective retention, resumed activity and collapse against a fixed opponent. Keep the victory rule and collapse thresholds frozen. The staff results still make Waterloo a poor stand-alone benchmark for balanced self-play.

## Reproduction

Use `node research/grand/phase2-summary.cjs` to verify the recorded comparisons. Run the following from the repository root to regenerate them. New games default to v7. V6 saves restore under their original rules and the browser uses a separate v7 slot. In Python select `edition="sustained"` for archived v6 studies. The additional seeds were evaluated after the mechanic choices using the same scenario and opponent scripts.

```sh
cd research/grand
node waterloo.cjs --phase2 > phase2-field.json
node waterloo-audit.cjs --phase2 > phase2-audit.json
node waterloo-audit.cjs --phase2 --fresh > phase2-fresh.json
for site in waterloo austerlitz leipzig historical; do
  for kind in live old; do
    node phase2.cjs "$site" "$kind" > "phase2-$site-$kind.json"
  done
  node phase2.cjs "$site" live 32 18001 > "phase2-$site-check.json"
done
for site in waterloo austerlitz leipzig; do
  node phase2.cjs "$site" mechanics > "phase2-$site-mechanics.json"
done
for site in austerlitz leipzig; do
  node phase2.cjs "$site" supply > "phase2-$site-supply.json"
done
node phase2.cjs waterloo staff > phase2-waterloo-staff.json
node phase2.cjs historical noCheck > phase2-noCheck.json
node phase2.cjs historical noTruce > phase2-noTruce.json
node phase2.cjs paired > phase2-paired.json
node phase2.cjs opening > phase2-opening.json
node phase2-summary.cjs
```
