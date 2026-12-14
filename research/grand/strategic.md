# Waterloo · Can one decision change the battle?

**Archived v4 rules.** The [logistics study](logistics.md) covers the current game. Browser links now replay the current rules. Use the commands below or the Python strategic edition to reproduce this page.

[Play](../../docs/grand.html) · [Compare orders](../../docs/grand.html?history=1) · [Rules](../../docs/grand/cohesion.js) · [Previous audit](waterloo.md)

**Yes, but the clearest French win exposes a weakness in the supply model.** On 24 new seeds, redirecting Reille’s existing orders to Mont-Saint-Jean gave France 17 wins. A Coalition response reversed 15 of those wins. Giving the Coalition a backup supply point in a separate diagnostic erased all 17.

## Play the comparison

Open **Timeline**, jump to **Close of play**, then open **Report**. Under **Compare orders**, switch plans and replay to the same time. You can also stop earlier, inspect **Army cohesion**, switch sides or take command. The historical account stays fixed. The game recomputes each branch from the opening.

| Plan on seed 1815 | French outcome | What happened |
| --- | --- | --- |
| [Historical orders](../../docs/grand.html?history=1&plan=0&seed=1815) | Loss | France broke at 20:05. Of 28 surviving French counters on the field at both 19:30 and 20:30, 23 moved at least three rows south. |
| [Reille redirected](../../docs/grand.html?history=1&plan=1&seed=1815) | Win, 9.9 to 8.6 | The Anglo-Allied army broke at 14:05. Prussia remained organized. Both sides secured four points. French field strength decided the result. |
| [Wellington responds](../../docs/grand.html?history=1&plan=2&seed=1815) | Loss | The Coalition recovered its supply base. France broke at 20:00. |

The experiments pair the same seed across plans. Scripted orders are attempted when legal. A different course of play can change subsequent random draws and make later orders unavailable. These are simulated games against specific policies. They cannot estimate what Napoleon’s chances were.

## A decision and a reply

The first sweep changed only the destination of Reille’s scheduled orders, preserving timing and detachments. Each row includes 48 games on seeds 1001–1024 and 3001–3024. [Destination results](strategic-redirect.json)

| Destination | France remained organized | French wins |
| --- | ---: | ---: |
| Hougoumont, reference | 0 | 0 |
| La Haye Sainte | 11 | 0 |
| Papelotte | 0 | 0 |
| Mont-Saint-Jean | 48 | 44 |
| Plancenoit | 29 | 0 |

We selected Mont-Saint-Jean **after** seeing those results. We then ran three plans on a separate set of seeds. The response uses public ownership. While France owns the flag, Wellington’s reserve receives an order to recover it when available and when its current orders point elsewhere. This can supersede its later scripted orders. No extra dispatches are granted. [All paired games](strategic-response.json)

| Seeds | Historical French wins | Redirect | Redirect with response |
| --- | ---: | ---: | ---: |
| 1001–1024 | 0 | 20 | 1 |
| 3001–3024 | 0 | 24 | 3 |
| **4001–4024, new** | **0** | **17** | **2** |

**The failure mode.** Mont-Saint-Jean is both a three-point objective and the sole Anglo-Allied supply source before Prussian entry. Enemy occupation blocks the source. On the 24 new seeds the redirect against the fixed script broke the Anglo-Allied army 23 times. Those armies still had at least 62,875 of 68,000 strength on the field. They had experienced 10–15 turns with every deployed formation cut off through the time of collapse. A flag changing hands and an occupied supply source are distinct events.

**Isolate the cause.** In a [diagnostic variant](strategic-fallback.json) a road hex two rows north can supply the Coalition only while France physically occupies the HQ. The objective, courier distances, script and scoring stay fixed. All 24 reference records matched. In the redirect branch the Coalition recovered Mont-Saint-Jean in 24 of 24, Anglo-Allied breaks fell from 23 to zero, and French wins fell from 17 to zero. The reply branch also produced zero French wins. This diagnostic remains outside the playable rules.

**How scoring matters.** In all 17 new-seed French wins, secured points tied and field strength decided the result. France trailed on raw flags in 15 of them. Rescoring the same terminal states with one point per 10,000 or 2,500 strength gives 17 or 18 French wins respectively, using the rounded field values in the data. This checks sensitivity to the coefficient. Removing field strength entirely would leave those 17 games tied on secured points.

## Repeating the earlier decision audit

The [archived control rules](waterloo-audit.json) changed winners in **0 of 240** paired trials. On the same seeds the new rules changed **15 of 240** outcomes. All 15 were French wins with Prussian orders withheld. On the replication set that change produced 11 French wins and two draws. Prussian units still enter the field.

The table pools the [original seeds](strategic.json) and [replication seeds](strategic-fresh.json). Each row has 48 comparisons against a Coalition win with French collapse. The last two rows are additional probes using the regular scheduled execution option.

| Change from the reference | France avoided collapse | Result changed |
| --- | ---: | ---: |
| Omit the western diversion | 47 | 0 |
| Omit the first centre order | 7 | 0 |
| Omit Uxbridge’s orders | 2 | 0 |
| Omit Kellermann’s and Milhaud’s orders | 6 | 0 |
| Omit the renewed centre order | 0 | 0 |
| Omit Prussian orders | 45 | 28 |
| Omit the eastern Guard order | 8 | 0 |
| Omit the last Guard order | 0 | 0 |
| Omit the final Allied advance | 1 | 0 |
| Commit the whole second wave | 0 | 0 |
| Delay Prussian orders 30 minutes | 0 | 0 |
| Delay Prussian orders 60 minutes | 0 | 0 |

The original ten changes altered strategic scores in 470 of 480 pairs. Raw flag totals still favored the Coalition throughout. The hour delay erased the three-transfer Plancenoit sequence in all 48 games without changing the winner. The score can move even when the player cannot change the result.

## Does the historical defeat emerge?

- The retreat measure improved from 0/24 to 24/24 on the original seeds and repeated in 24/24 additional games. It counts a majority of French counters still on the map at both endpoints moving at least three rows south from 19:30 to 20:30. Escaped survivors are recorded separately.
- Median French collapse was 19:55. The final Guard group reached the ridge area in 40/48 runs and arrived strictly before the collapse turn in only 36/48. The earlier rally or dispersal check fell from 9/24 to 0/24 and remained zero on replication. The retreat rule can preempt the local setback it was meant to help explain. Zero runs passed all twelve checks.
- On [seeds 1501–1548](strategic-field.json), the historical script reproduced the four broad checks in 46/48 games. Ordinary staff did so in 0/48. Both produced 48 Coalition wins and 48 French breaks. The broad checks require Hougoumont held, a first La Haye Sainte transfer within half an hour of 18:00, at least two transfers at Plancenoit and a Coalition win.

**Next experiment.** Give formations a short supply reserve that drains while disconnected and replenishes on reconnection. Compare that against the current and fallback rules on the same decision pairs, then reserve new seeds for evaluation. Track time to disruption, recovery, the Guard sequence and whether multiple choices on each side can still change the winner. Training on the current reward risks teaching a single supply exploit.

## Rules and reproducibility

Waterloo uses separate French, Anglo-Allied and Prussian cohesion. Only arrived strength enters each denominator. Remaining strength is discounted for morale, fatigue and supply. Formations in disorder contribute zero until recovered. Local setbacks lower nearby friendly morale and add temporary shock to the affected army. Shock decays 30% per turn. Subtract shock from the ready percentage, round to the nearest whole number and apply a floor of zero.

An army wavers at 50%, recovers at 55% and breaks permanently after two consecutive resolved turns at or below 40%. Its surviving counters retreat, stop taking orders and cannot claim objectives. The game continues through withdrawal until elimination or turn 108. The only side with an organized army left wins. Neither side standing gives a draw.

If both stand, each owned objective scores only with positive supplied ready strength within six hexes at 64×64 and at least half the opposing local amount. Add one point per 5,000 supplied ready strength near any objective, counting each formation once. Round the total to tenths. All coefficients are provisional game parameters. No timed event sets the winner.

The Python environment shares the browser engine. Use `env.reset(edition="strategic")` for this version, `"control"` for the prior Waterloo audit and `"pilot"` for the original Decision Lab. Raw flags remain in `obs["score"]`. The terminal breakdown is in `obs["strategy"]["result"]`. Opposing army totals are withheld during play. Victory determines the terminal reward. The browser keeps the new save in a separate v4 slot.

Run from the repository root in this order. The last two scripts check earlier runs for agreement. Output contains repeated controls and shared seeds. Do not treat every row as an independent sample.

```sh
node --test tests/grand.test.cjs
node research/grand/waterloo-audit.cjs --strategic > research/grand/strategic.json
node research/grand/waterloo-audit.cjs --strategic --fresh > research/grand/strategic-fresh.json
node research/grand/waterloo.cjs --strategic > research/grand/strategic-field.json
node research/grand/waterloo-redirect.cjs > research/grand/strategic-redirect.json
node research/grand/waterloo-response.cjs > research/grand/strategic-response.json
node research/grand/waterloo-response.cjs --fallback > research/grand/strategic-fallback.json
```
