const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { debrief } = require("../../docs/grand/debrief.js");
const R = require("../../docs/grand/recovery.js");
function allocation(seed, plan) {
  const g = new Campaign({ seed });
  let first = null,
    start = null;
  while (!g.done) {
    if (R.warned(g.armies.France)) start ??= g.turn;
    const ordinary = first === null ? g.advise(0) : null;
    R.play(g, "France", plan, start);
    if (ordinary) {
      const simplify = ({ c, mode, target = -1 }) => [c, mode, target];
      if (JSON.stringify(g.plans[0].map(simplify)) !== JSON.stringify(ordinary.map(simplify))) {
        first = g.turn;
        if (plan === "warning") assert.ok(start !== null && first >= start);
      }
    }
    g.step();
  }
  return {
    start,
    first,
    breakAt: g.armies.France.brokenAt,
    turn: g.turn,
    winner: g.winner,
    detail: debrief(g),
    score: g.result.sides.map((r) => r.score),
    qualified: g.result.sides[0].qualified.map((name) => g.goals.findIndex((o) => o.name === name)),
  };
}
function trial(seed) {
  return {
    seed,
    branches: Object.fromEntries(
      Object.keys(R.assignments).map((plan) => [plan, allocation(seed, plan)]),
    ),
  };
}
if (require.main === module) {
  const [first, count] = process.argv.slice(2);
  const rows = Array.from({ length: +count }, (_, i) => trial(+first + i));
  console.log("[\n" + rows.map((x) => JSON.stringify(x)).join(",\n") + "\n]");
}
module.exports = { trial };
