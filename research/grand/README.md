# Clausewitz II · What is an order worth if you cannot revise it?

**Archived pilot.** These numerical results, maps and rules belong to the first edition. The game now uses [universal victory](universal.md) with [Phase 2 recovery and local setbacks](phase2.md). The benchmark, branch experiment and in-game Decision Lab still select the original edition explicitly.

[Play](../../docs/grand.html) · [Try the decision experiment](../../docs/grand.html#lesson) · [Engine](../../docs/grand/engine.js) · [Python interface](../../clausewitz/grand.py) · [Earlier research questions](../review/literature.md)

On turn 18 at Waterloo, France trails by 50 points five turns after **every** tested opening order under regular staff review. Yet some orders win the game. Two of them switch places when we change how often the player can revise the plan.

| Waterloo, seed 9, France | Lead after five turns with regular review | Final margin, staff reviews every turn | Final margin, staff reviews every sixth turn |
| --- | ---: | ---: | ---: |
| I Corps rallies | −50 | −44 | +185 |
| I Corps presses La Haye Sainte | −50 | +261 | −22 |

This is a deliberately selected example from [the paired trials](branches.json). Run it in the **Decision Lab** from the campaign menu. It simulates all twelve futures locally without touching your campaign. A positive margin means the selected side finished ahead on points. Wins also account for elimination.

The experiment shows why we should store the follow-up policy with a replay label. If a learner later gains or loses the ability to follow through, a past label might become misleading. This pilot changes the frequency of scripted decisions. Whether learning itself produces reliable reversals is an open question.

## What makes this a Clausewitz game?

[On War, Book I, chapters 1 and 5–7, and Book III, chapters 3–5](https://www.gutenberg.org/files/1946/1946-h/1946-h.htm) connects purpose, exertion, uncertain information, friction and morale. These game rules are interpretations. The numeric settings are design choices.

| Idea | What a player experiences | What a learner can be tested on |
| --- | --- | --- |
| Purpose | Five locations pay points each turn. Their values vary. A claim persists until another side occupies the hex. | Does the agent optimize eventual victory when a point lead is tempting? |
| Uncertain information | Players see terrain, public flags, their own formations and a dated record of contacts. A fresh observation of an empty tile clears its report. Older reports expire after four turns. | Can memory improve decisions after contact disappears? Compare a recurrent policy with a single frame and an age-shuffled control. |
| Friction | Five dispatches cover up to eight corps. Standing orders persist. Mist, missing staff or a wholly unsupplied corps delays an advance by a turn. | Does the player price delay into a decision? Measure order revisions before and after delivery. |
| Moral forces and exhaustion | Strength, morale and fatigue are distinct. Poor supply erodes morale. A retreat can override an order. Rallying costs time. | Can the agent anticipate a collapse before strength runs out? |
| Concentration and culmination | A corps can travel on one order. Detached orders, blocked paths, fatigue and limited supply make sustained movement costly. | At the same action budget, does a learned controller time interventions better than staff? |

The distinction worth studying is between **issuing a plan and retaining the ability to change it**. The decision frequency experiment makes that question observable. A stronger test would independently vary information age, order delay and review frequency, holding the player, side and terrain fixed.

## Borrowed design lessons

| Reference | Design lesson and implementation |
| --- | --- |
| [Scourge of War Remastered](https://store.steampowered.com/app/2205330?l=english) | Keep the player in a command role while many subordinate formations move. Here the player writes orders, can delegate vacant slots and sees both armies resolve a turn. A seeded initiative order breaks movement conflicts. Contact losses are accumulated before application. |
| [Field of Glory II deployment and group commands](https://store.steampowered.com/news/posts/?appids=660160&enddate=1517843230) | Give a group its own identity. Roman numerals, the roster and selection outlines show which formations will respond. Individuals can detach. A later corps order reunites them. |
| [Unity of Command II](https://store.steampowered.com/app/809230/Unity_of_Command_II/) | Give logistics a legible geographic footprint. A supply overlay marks visible ground and an orange dot marks a cut-off formation. Headquarters and owned locations supply a bounded region through connected passable cells. |

Each full corps has two Line formations for steady resolve, one Light for sight, one Horse for speed, one Guard for high resolve and one Staff for reliable dispatch. March, Press, Screen, Hold and Rally have different consequences for movement, exertion, observation and recovery. Contact resolves abstractly. This initial roster leaves room for new support roles if they create decisions the five orders cannot express.

[Waterloo](https://www.nam.ac.uk/explore/battle-waterloo) emphasizes staggered arrivals. [Austerlitz](https://www.napoleon.org/en/magazine/places/austerlitz-2/) combines a high-value plateau, ponds and twelve opening turns of mist. [Leipzig](https://www.napoleon-series.org/military-info/battles/1813/CentralGermany/leipzig/c_leipzigoob8.html) puts a city among river crossings. The sketches use place names and broad themes. Terrain, sides, order of battle, reinforcement times and scoring are stylized. These are three original scenarios. The 25 earlier layouts belong to the original research arena.

## What the first runs establish

[Baseline](baseline.json) uses both scripted staffs on 64 × 64 with seeds 1–12 for each site. Each controls 36 initial formations with 12 more due in two waves. The staff assigns corps to objectives and responds to ownership and fatigue. It has no learned parameters and does not read hidden enemy positions.

| Site | Turn cap | Median turns (range) | Median recaptures | Median last ownership change | France wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Waterloo | 120 | 99 (83–120) | 13.5 | 92 | 10/12 |
| Austerlitz | 112 | 101.5 (84–111) | 12.5 | 91.5 | 2/12 |
| Leipzig | 144 | 108.5 (99–120) | 13 | 102.5 | 9/12 |

The overall median is 106 turns. Recaptures exclude initial neutral claims. Late changes show there is activity late in a game, though a change can happen after the outcome is effectively settled. The seat imbalance is substantial. These data do not separate layout, reinforcement schedule and bot preferences. Always play both sides and publish per-site results.

[Branch protocol](branches.cjs) starts from the same 17 turns of staff play on each site and seed. From each seat, try Rally or Press toward one of five objectives for the first surviving corps. All other friendly orders persist on turn 18. From turn 19 onward, staff may revise every turn or every sixth turn. Opposing staff acts every turn. Each run shares a starting state and turn-based random seed. Different events can consume draws in different orders.

| Site | Seat-specific positions | Pairs with distinct terminal results under both schedules | Pairs that reverse | Positions with any reversal |
| --- | ---: | ---: | ---: | ---: |
| Waterloo | 24 | 50 | 22 | 7 |
| Austerlitz | 24 | 43 | 15 | 8 |
| Leipzig | 24 | 25 | 10 | 5 |
| Total | 72 | 118 | 47 | 20 |

Six orders times two schedules times 72 positions gives **864 full continuations**. Of 1,080 candidate pairs, 962 tied under at least one schedule. The 47 reversals amount to 4.35% of all pairs. The much larger conditional fraction, 47/118, answers a different question. Under regular review, the five-turn margin and terminal result both distinguished 82 pairs, and disagreed on 39. Orders can converge to identical trajectories. Pairs share states, each seed supplies both sides and the same seeds were used for development. No independent-sample significance claim follows. Replication needs fresh seeds and multiple continuations per state before using these outcomes as training labels.

## Learning targets and prior work

1. **Long horizons.** [Odysseus, §§4 and 6](https://arxiv.org/pdf/2605.00347) studies more than 100 decisions in Super Mario Land, reports gains from a lightweight turn-level critic with PPO, and samples levels inversely to their recent mean trajectory lengths. For this game, predict terminal return once per order bundle. Compare PPO against a critic-free estimator with matched model calls and simulation turns. Count actual revisions, passes and policy invocations separately. An automatic turn of standing orders may require no new reasoning. Compare a fixed mixture with inverse-length sampling and report the resulting transitions per site.
2. **Reward validity.** [Rome Wasn’t Built in One Turn](https://arxiv.org/abs/2610.41264) investigates disagreements between short-term scores and eventual outcomes in strategy games. Our bridge returns +1 for a win, −1 for a loss, zero for draws and intermediate steps. Keep five-turn score, supply and morale forecasts as diagnostics or auxiliary targets. Compare score-shaped training on the same terminal evaluation.
3. **Continual replay.** [Reanalyse](https://arxiv.org/abs/2104.06294) establishes the precedent of revisiting past data with improved targets. Here, store a versioned snapshot, legal proposals, the initial action, observation, continuation checkpoint and outcome separately. Re-run old and new checkpoints on matched branches. Test selective refresh against frozen labels, uniform refresh and ordinary replay with equal simulator budgets. Require that reversals persist on independent draws. Cluster uncertainty by map and seed. Distinguish gained from lost ability to complete a plan.
4. **Vision and control.** First train a structured reference with a recipient, order mode, optional spatial destination and stop decision. Compare an overview plus local crops against information-matched structured input. Hold camera policy and candidate budgets fixed. Remove stale contacts, swap symbol palettes and hide place labels separately. A Qwen LoRA and projector experiment becomes meaningful once it beats staff on held-out paired seats and the visual controls establish which pixels matter.

The original Champion uses [144 spatial positions](../../clausewitz/rl/models.py) and the [old visual encoder](../../clausewitz/llm/vision.py) renders that grid. Neither is a validated 64 × 64 opponent. First establish a trained opponent with the same order interface. Evaluate after each of the three campaigns using held-out seeds, rotate curriculum order, and report the full task-by-checkpoint matrix, forgetting, terminal return, draws and computation. Keep the old suite as a reproducibility check. No neural model was trained for these measurements.

## Reproduce

Use a source checkout and Node 22 or newer. The JavaScript engine has no runtime packages. From the repository root run

```sh
node --test tests/grand.test.cjs
node research/grand/benchmark.cjs 12 64 > /tmp/grand-baseline.json
node research/grand/branches.cjs 12 > /tmp/grand-branches.json
.venv/bin/python -m pytest tests/test_grand.py -q
```

The JSON branch array lists site, seed, side, corps ID and results in Rally then map objective order. Each row contains the every-turn and every-sixth-turn outcomes. The [lab](../../docs/grand/probe.js) and headless runner use the same function.

```python
from clausewitz.grand import GrandEnv

with GrandEnv() as env:
    obs = env.reset(site="waterloo", seed=9, edition="pilot")
    for _ in range(17):
        obs, _, _ = env.step("staff")
    snapshot = env.save()
    order = {"c": obs["corps"][0]["id"], "mode": "press", "target": obs["goals"][1]["i"]}
    obs, reward, done = env.step([order])
    while not done:
        obs, reward, done = env.step("staff")
    print(reward, obs["score"])
    env.restore(snapshot)
```

Only send the acting seat’s observation and public `env.terrain` to the learner. Saves contain privileged state. Use `env.view(1)` for a second agent and pass its orders through `opponent=`. An empty list preserves standing orders. Unit overrides add a `unit` ID. Hex IDs run from zero in row-major order on a pointy-top odd-row offset grid. The UI displays one-based column and row.

The engine stores six or fewer neighbors per hex, caches up to 48 reverse path fields shared by destination and weather, and computes supply with multi-source breadth-first search. The browser paints the terrain once per game. The headless process needs no canvas. Square presets span 24–128, and the engine accepts independent dimensions within that range. Smaller presets reduce the roster. The Python interface uses one persistent Node process per environment and serializes observations each turn. Benchmark end-to-end throughput before scaling large batches.
