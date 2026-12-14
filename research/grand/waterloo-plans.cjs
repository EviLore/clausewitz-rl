// A one-seed opening search, then a fixed comparison on untouched seeds.
// Each digit selects a public objective for one corps. No HQ targets.
const { Campaign } = require("../../docs/grand/engine.js");
const { Waterloo } = require("../../docs/grand/atlas.js");
const assert = require("node:assert/strict");
const candidates = [
  "11111111",
  "22222222",
  "44444444",
  "00000000",
  "11411414",
  "11444114",
  "11411411",
  "11444444",
  "11411444",
  "21411424",
  "21444444",
  "22422444",
  "12441414",
  "12411444",
  "22411444",
  "21411444",
  "11422444",
  "11412412",
  "21422442",
  "21412444",
  "12412444",
  "12422442",
  "11411422",
  "12411422",
  "11411412",
  "11444414",
  "22444444",
  "22444422",
  "11444111",
  "11444144",
  "41411411",
  "41441411",
];
function play(seed, code, opponent) {
  const g = new Campaign({ seed, edition: "logistics" });
  let responses = 0,
    orders = 0,
    disrupted = 0,
    entryBlocked = 0,
    isolated = 0;
  while (!g.done) {
    responses += Number(Waterloo.trialOrders(g, code, opponent));
    orders += g.plans[0].length;
    for (const side of [0, 1]) assert.ok(g.plans[side].length <= g.capacity);
    g.step();
    if (g.commands[1].status !== "normal") disrupted++;
    if (
      g.corps.some(
        (c) => c.army === "Prussia" && c.due <= g.turn && g.units[g.occ[c.origin]]?.side === 0,
      )
    )
      entryBlocked++;
    if (g.team(1).some((u) => !u.routed && !u.supplied)) isolated++;
  }
  if (code !== "historical") assert.equal(orders, 8);
  const [a, b] = g.result.sides;
  return {
    seed,
    code,
    opponent,
    orders,
    responses,
    disrupted,
    entryBlocked,
    isolated,
    winner: g.winner,
    margin: +(a.score - b.score).toFixed(1),
    raw: g.score,
    secured: [a.control, b.control],
    field: [a.field, b.field],
    owners: g.goals.map((o) => o.owner),
    broken: Object.values(g.armies).map((a) => a.brokenAt),
  };
}
const rows = [];
if (process.argv.includes("--search")) {
  for (const code of candidates) rows.push(play(5001, code, "historical"));
  assert.equal([...rows].sort((a, b) => b.margin - a.margin)[0].code, Waterloo.easternPlan);
} else {
  const search = require("./logistics-search.json");
  assert.equal([...search].sort((a, b) => b.margin - a.margin)[0].code, Waterloo.easternPlan);
  for (let seed = 6001; seed <= 6024; seed++)
    for (const opponent of ["historical", "response", "staff"])
      for (const code of ["historical", "44444444", "22222222", Waterloo.easternPlan])
        rows.push(play(seed, code, opponent));
}
console.log("[\n" + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]");
