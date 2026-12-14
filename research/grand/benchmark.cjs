// Run with node research/grand/benchmark.cjs [games per site] [width].
const { Campaign } = require("../../docs/grand/engine.js");
const { sites } = require("../../docs/grand/atlas.js");
const runs = +(process.argv[2] ?? 12);
const width = +(process.argv[3] ?? 64);
const rows = [];
for (const site of Object.keys(sites)) {
  for (let seed = 1; seed <= runs; seed++) {
    const g = new Campaign({ edition: "pilot", site, width, seed });
    let changes = 0,
      dispatches = 0,
      delays = 0,
      first = null,
      last = 0;
    while (!g.done) {
      const owners = g.goals.map((o) => o.owner);
      g.delegate(0);
      g.delegate(1);
      for (const o of g.plans.flat()) {
        dispatches++;
        delays += g.delay(o);
      }
      const turn = g.turn;
      g.step();
      for (const [i, goal] of g.goals.entries()) {
        if (goal.owner !== owners[i]) {
          if (owners[i] !== -1) changes++;
          first ??= turn;
          last = turn;
        }
      }
    }
    rows.push({
      site,
      width,
      seed,
      turns: g.turn,
      winner: g.winner,
      points: g.score,
      first,
      last,
      changes,
      dispatches,
      delays,
    });
  }
}
console.log(JSON.stringify(rows, null, 2));
