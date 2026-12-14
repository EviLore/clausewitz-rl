// Revisit the earlier cautious opponent. Change only the filtering of armies
// that switched plans, preserving both sides' existing headquarters exclusion.
const { Campaign } = require("../../docs/grand/engine.js");
const { Waterloo } = require("../../docs/grand/atlas.js");
const old = require("./phase2-paired.json");
function replay({ seed, policy, opponent }, filterFirst = true) {
  const g = new Campaign({ seed }),
    switches = {};
  while (!g.done) {
    Waterloo.staffTrial(g, policy, opponent, switches, filterFirst);
    g.step();
  }
  return { seed, policy, opponent, winner: g.winner, score: g.result.sides.map((s) => s.score) };
}
if (require.main === module) {
  const rows = old.filter((r) => r.opponent === "protect").map((r) => replay(r));
  console.log("[\n" + rows.map((x) => JSON.stringify(x)).join(",\n") + "\n]");
}
module.exports = { replay };
