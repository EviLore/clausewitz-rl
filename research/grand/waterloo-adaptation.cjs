// New seed block after the opening sweep and the timing pilot. The switch
// depends only on each army's own status. No lookahead or opponent state.
const { Campaign } = require("../../docs/grand/engine.js");
const { Waterloo } = require("../../docs/grand/atlas.js");
const assert = require("node:assert/strict");
function play(seed, policy, opponent) {
  const g = new Campaign({ seed, edition: "logistics" }),
    switches = {};
  let hq = 0,
    entry = 0,
    empty = 0,
    frenchOrders = 0;
  while (!g.done) {
    Waterloo.staffTrial(g, policy, opponent, switches);
    if (policy !== "staff") assert.ok(g.plans[0].every((o) => o.target !== g.hq[1]));
    frenchOrders += g.plans[0].length;
    g.step();
    hq += Number(g.commands[1].status !== "normal");
    entry += Number(
      g.corps.some(
        (c) => c.army === "Prussia" && c.due <= g.turn && g.units[g.occ[c.origin]]?.side === 0,
      ),
    );
    empty += Number(g.team(1).some((u) => !u.routed && !u.supplied));
  }
  return {
    seed,
    policy,
    opponent,
    switches,
    frenchOrders,
    hq,
    entry,
    empty,
    raw: g.score,
    broken: Object.values(g.armies).map((a) => a.brokenAt),
    ...g.result,
  };
}
const rows = [];
const opponent = process.argv[2];
assert.ok(["staff", "historical", "protect", "recover"].includes(opponent));
const followup = process.argv.includes("--followup");
const policies = process.argv.includes("--pair")
  ? ["protect", "recover"]
  : followup
    ? ["restricted", "timed", "protect", "recover"]
    : ["staff", "restricted", "timed", "protect"];
for (let seed = followup ? 9001 : 8001; seed <= (followup ? 9048 : 8024); seed++)
  for (const policy of policies) rows.push(play(seed, policy, opponent));
console.log("[\n" + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]");
