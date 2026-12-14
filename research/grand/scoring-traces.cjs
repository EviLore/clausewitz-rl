// Record post-turn secure control, keeping the campaign and policies unchanged.
// Each side's mask uses bit j for goal j in the Waterloo scenario.
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { Waterloo } = require("../../docs/grand/atlas.js");
const Cohesion = require("../../docs/grand/cohesion.js");
const opponent = process.argv[2];
assert.ok(["historical", "staff", "protect", "recover"].includes(opponent));
const original = require("./logistics-recovery-" + opponent + ".json");
const rows = original.map((r) => {
  const g = new Campaign({ seed: r.seed, edition: "logistics" }),
    switches = {},
    runs = [];
  const mask = (s) =>
    g.goals.reduce((value, o, i) => (s.secured.includes(o.name) ? value | (1 << i) : value), 0);
  while (!g.done) {
    Waterloo.staffTrial(g, r.policy, opponent, switches);
    g.step();
    const [a, b] = Cohesion.calculate(g).map(mask);
    const prev = runs.at(-1);
    if (prev && prev[1] === a && prev[2] === b) prev[0]++;
    else runs.push([1, a, b]);
  }
  assert.deepEqual(g.result.sides, r.sides);
  assert.equal(g.winner, r.winner);
  assert.deepEqual(g.score, r.raw);
  assert.deepEqual(switches, r.switches);
  assert.deepEqual(
    Object.values(g.armies).map((a) => a.brokenAt),
    r.broken,
  );
  return { seed: r.seed, policy: r.policy, runs };
});
console.log("[\n" + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]");
