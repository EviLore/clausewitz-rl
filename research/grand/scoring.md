# Waterloo · What should count as victory?

[Interactive scoring lab](../../docs/grand/scoring.html) · [Recorded results](scoring-results.json) · [Logistics experiments](logistics.md) · [Live rules](../../docs/grand/cohesion.js)

**Sustained control is live.** Preserve the existing collapse result. When both sides finish organized, score an objective at its printed value only if secured at the close and on at least four of the last six turns, including that last turn. Equal qualifying totals draw. No separate points for field strength. It already helps a side secure the objective.

This study evaluated v5 traces offline. The [live engine replication](universal.md) follows the same orders and tests new decisions under the chosen rule. We compared rules for a single battle with a deadline. A campaign with multiple battles may need a different measure of success.

## Two positions that expose the choice

- [Seed 9001, Hold against staff](../../docs/grand.html?history=1&edition=sustained&plan=9&seed=9001&report=1). France secures nothing in the final half hour. The Coalition secures La Haye Sainte on all six turns. France wins 6.7–5.6 under v5 because of its nearby ready strength. The live result is 0–1.
- [Seed 9002, Regroup against staff](../../docs/grand.html?history=1&edition=sustained&plan=11&seed=9002&report=1). France secures Hougoumont and La Haye Sainte throughout the final half hour. The Coalition secures Papelotte for the first four observations and Mont-Saint-Jean for the final two. A final snapshot awards the Coalition 3–2. The live rule awards France 2–0. The cost is clear. A valuable late gain can arrive too late to count.

Here, *secured* uses the existing test. A side must own the flag, have positive supplied ready strength nearby and have at least half the opposing local strength. At 64×64 the radius is six hexes. Both Mont-Saint-Jean and Plancenoit are worth three points. Each other location is worth one. Each five-minute turn contributes one observation.

## What the strongest precedents offer

These are selected for the problems they address. The analogies are design proposals. None establishes an optimal Waterloo scoring formula.

| Design precedent | What it rewards | Application and risk |
| --- | --- | --- |
| [Brass: Birmingham, publisher rules](https://files.roxley.com/Brass-Birmingham-Rulebook-2018.11.20-highlights.pdf#page=8) | Flipped industries qualify for scoring at era boundaries. | Require evidence that an objective was actually secured. Fixed checkpoints can encourage temporary positioning. |
| [Tigris & Euphrates, p. 14](https://cdn.1j1ju.com/medias/04/4a/fe-tigris-euphrates-rulebook.pdf#page=14) | A player’s weakest category determines the first comparison. | A strength surplus should have limited ability to offset no territorial success. A literal minimum would require calibrating incompatible units. |
| [Agricola, scoring sheet](https://www.lookout-spiele.de/upload/en_agricolare.html_Rules_Agricola-RE_EN.pdf#page=5) | Neglected farm space incurs penalties. | Penalizing neglect is a softer option. An additive penalty can still be overwhelmed by a large strength term. |
| [Ark Nova, publisher rules](https://capstone-games.com/wp-content/uploads/2021/10/Ark-Nova-Rulebook.pdf#page=19) | The interaction between appeal and conservation triggers the endgame. Final scoring resolves the winner. | Keep game termination and adjudication separate. Waterloo already has a meaningful clock, so use a progress display without another early stop. |
| [Twilight Struggle `10](https://www.gmtgames.com/nnts/TS_Rules-2015.pdf#page=10) | Regional presence, domination and control have distinct requirements. Automatic victories coexist with final scoring. | Make ownership, secured presence and sustained control visible as distinct states. |
| [Cuba Libre ``7.2–7.3](https://www.gmtgames.com/cuba/CL-RULES-2015.pdf#page=11) | Factions have distinct conditions. The final comparison can use each faction’s margin relative to its own threshold. | A future scenario could give France a positive objective and the Coalition a preservation objective. Freeze thresholds before testing to avoid fitting the historical outcome. |
| [Eagles: Waterloo `4.3](https://columbiagames.com/resources/3801/eagles-rules.pdf#page=1) | An eligible, uncontested occupation can end play immediately. | A direct Waterloo precedent for qualifying possession. Instant victory is risky here given the previous single-hex supply failure. |
| Hearts of Iron IV · [capitulation weighting](https://store.steampowered.com/news/posts/?appids=394360&enddate=1706198513&feed=steam_community_announcements) and [peace participation](https://store.steampowered.com/news/posts/?appids=394360&enddate=1661871033&feed=steam_community_announcements) | Locations affect capitulation. Contributions also matter in the subsequent peace process. | Keep the ability to continue and credit for contributing separate. One allied army can break while the coalition remains in play. |
| Europa Universalis IV · [manual `6.2](https://cdn.akamai.steamstatic.com/steam/apps/236850/manuals/EuropaUniversalisIV_Manual.pdf#page=66) and [war-goal discussion](https://steamcommunity.com/app/236850/discussions/0/604166031174485158/) | War goals can generate score over time. War score supports a settlement. | Time held matters. Awarding every minute of the whole day would privilege the starting position. Use a limited window and a fixed ceiling per location. |

## What changed on the same boards?

We replayed 576 archived games and verified their terminal sides, winners, flags, switch times and army break times. The balanced comparison uses **384 games** across 48 seeds, two French policies and four Coalition policies. The other 192 games cover two additional French policies against only two of those opponents. They are included in the full results.

Collapse resolved 85 of the balanced games. All candidates keep that outcome. The table covers **299 games where both sides remained organized**. No game in that subset ended with both sides securing zero, so the zero–zero case also has a synthetic test. Changed outcomes include wins turning into draws. A last-turn change counts how often replacing the final secure-control observation with the preceding one changes the candidate verdict, holding other inputs fixed. It does not simulate a different final order.

| Rule | Changed outcomes | Wins securing nothing at close | Draws | Last-turn changes |
| --- | ---: | ---: | ---: | ---: |
| V5 weighted sum | 0 | 31 | 1 | 1 |
| Raw flag values | 79 | 18 | 0 | — |
| Require one secured objective, then v5 score | 31 | 0 | 1 | 1 |
| Final secured points | 57 | 0 | 17 | 6 |
| Final secured points, field strength breaks positive ties | 40 | 0 | 0 | 6 |
| Sum secured points every turn | 75 | 28 | 0 | 0 |
| Sum at 14:30, 17:30 and 20:30 | 60 | 0 | 15 | 3 |
| Sum over final hour | 54 | 3 | 16 | 1 |
| Final possession and 3 of 6 | 55 | 0 | 17 | 4 |
| **Final possession and 4 of 6** | **53** | **0** | **17** | **1** |
| Final possession and 5 of 6 | 51 | 0 | 16 | 0 |
| Final possession and 6 of 6 | 49 | 0 | 17 | 0 |
| 4 of 6, field strength breaks positive ties | 36 | 0 | 0 | 1 |

**Why four?** It is the smallest strict majority of six observations. It tolerates two interruptions and reduces last-turn sensitivity relative to a snapshot. The minimum-one rule still gave eight wins to the side behind on secured points. Four of six gave four such wins, explained by the duration requirement. Stricter five- and six-turn requirements gave five and six respectively. The threshold is a provisional game parameter.

**The cost of draws is concentrated.** Of the 53 changes, 35 directly reverse a winner. Eleven of the 17 draws occur when France regroups against a Coalition that holds. Field strength as a positive-tie breaker eliminates every draw in this sample. It also returns influence to a metric that can reward concentrations around objectives held by the opponent. A local tie-break restricted to qualifying locations would require new logs.

| Coalition | French wins with Hold, v5 → live | French wins with Regroup, v5 → live | Live draws, Hold / Regroup |
| --- | ---: | ---: | ---: |
| Ordinary staff | 42 → 9 | 45 → 40 | 3 / 3 |
| Hold on warning | 1 → 0 | 33 → 26 | 1 / 11 |
| Regroup on warning | 1 → 0 | 1 → 1 | 0 / 0 |
| Historical orders | 0 → 0 | 0 → 0 | 0 / 0 |

Each cell uses 48 games including collapses. The drop from 42 to 9 makes the apparent strength of indefinite Hold highly dependent on scoring. The all-day accumulation rule erases all 33 French wins against the Coalition’s Hold policy. A rule can reward one opening position for hours even when the other side recovers. Changing the score cannot fix a policy that collapses in 47 of 48 games against an opponent that also regroups.

## What should the agent learn?

| Research system | Learning signal | Clausewitz experiment |
| --- | --- | --- |
| [FIDE chess rules](https://handbook.fide.com/chapter/e012023) and [AlphaZero](https://arxiv.org/pdf/1712.01815#page=3) | The game defines a win, draw or loss. The value head predicts the outcome. The policy learns from search visit distributions. | Keep terminal returns +1/0/−1 as the reference. A game result labels the sequence. Individual decisions still need evaluation. |
| [KataGo `4.1](https://arxiv.org/pdf/1902.10565#page=7) | Predicting ownership and score adds spatially detailed targets. | Have separate heads forecast final qualification for each objective, final margin and own collapse. Test whether they improve held-out wins. |
| [OpenAI Five ``3.2 and reward appendix](https://arxiv.org/pdf/1912.06680#page=5) | Intermediate game events supplement winning. Team signals incorporate opposing progress. | Test shaped rewards separately. Symmetric rewards can still incentivize cycling or gathering strength without winning ground. |
| [AlphaStar paper](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf#page=15) and [DeepMind’s league explanation](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/) | Win/loss, human-derived auxiliary rewards and regularization support learning. A league includes opponents trained to expose weaknesses. | Freeze multiple opponents, retain past checkpoints, and measure cross-play after every continual learning stage. Add opponents that try late captures, indefinite Hold and repeated transfers. |

The [Python worker](../../docs/grand/worker.cjs) already returns zero before termination. Keep that baseline. Train any extra predictions on outcomes available after the game. The policy gets only its public view and friendly information. A public progress display that reveals enemy local strength could leak hidden state, so show own eligibility estimates and reveal full adjudication in the final report.

If sparse rewards make progress difficult, compare the terminal baseline to a potential difference of the form `γΦ(next) − Φ(now)` with the same discount as the learner and zero terminal potential. For a fixed initial state the discounted additions telescope to a constant. [Ng, Harada and Russell](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf) give the underlying policy-invariance result for MDPs. This is no guarantee of successful learning in partially observed self-play. Track whether reward information leaks otherwise hidden observations.

## Follow-up

The [live experiment](universal.md) keeps one game and varies the time each side may resume play. It includes turn 105, the first of the last four turns. The alternative scoring rules remain offline comparisons.

## Reproduction

Run from the project root. The four trace files use run-length encoding. Each record stores consecutive turn count, French objective bit mask and Coalition mask in scenario order. The browser extract is generated from the same verdicts.

```sh
for opponent in staff protect recover historical; do
  node research/grand/scoring-traces.cjs "$opponent" > "research/grand/scoring-$opponent.json"
done
node research/grand/scoring-study.cjs > research/grand/scoring-results.json
node research/grand/scoring-export.cjs > docs/grand/scoring-data.js
node --test tests/grand.test.cjs research/grand/scoring.test.cjs
```
