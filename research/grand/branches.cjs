// Paired command probe on a fixed early-game prefix. No neural checkpoints.
// Each continuation uses the same side, map, weather, opponent and seed.
// Test whether the preferred order changes if subsequent decisions are slower.
const makeProbe = require("../../docs/grand/probe.js");
const { sites } = require("../../docs/grand/atlas.js");
const rows = [];
for (const site of Object.keys(sites)) {
  for (let seed = 1; seed <= Number(process.argv[2] || 12); seed++) {
    for (const side of [0, 1]) {
      const { c, options, run } = makeProbe(site, seed, side);
      const results = options.map(run);
      const sign = (a, b, k, t) => Math.sign(results[a][k][t] - results[b][k][t]);
      let comparable = 0,
        reversals = 0,
        earlyPairs = 0,
        traps = 0;
      for (let a = 0; a < options.length; a++)
        for (let b = 0; b < a; b++) {
          const fast = sign(a, b, 0, "reward"),
            slow = sign(a, b, 1, "reward"),
            early = sign(a, b, 0, "early");
          if (fast && slow) {
            comparable++;
            if (fast !== slow) reversals++;
          }
          if (fast && early) {
            earlyPairs++;
            if (fast !== early) traps++;
          }
        }
      rows.push({ site, seed, side, corps: c.id, comparable, reversals, earlyPairs, traps, results });
    }
  }
}
console.log(JSON.stringify(rows));
