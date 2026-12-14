// Matched trajectories. Observers read the full state only after orders have been submitted.
const { Campaign } = require("../../docs/grand/engine.js");
const { Waterloo } = require("../../docs/grand/atlas.js");
const assert = require("node:assert/strict");
const [batch, kind = "live", n, firstSeed] = process.argv.slice(2);
assert.ok(["historical", "waterloo", "austerlitz", "leipzig", "paired", "opening"].includes(batch));
assert.ok(["old", "live", "supply", "mechanics", "staff", "noCheck", "noTruce"].includes(kind));
function play(seed, policy, opponent) {
  const historical = batch === "historical";
  const site = historical || ["opening", "paired"].includes(batch) ? "waterloo" : batch;
  const g = new Campaign({
    site,
    seed,
    edition: kind === "old" || kind === "staff" ? "sustained" : "campaign",
  });
  if (kind === "mechanics" || kind === "supply")
    g.advise = (s, focus) => Campaign.prototype.advise.call(g, s, focus, false);
  if (kind === "supply") g.localRecovery = false;
  if (kind === "noCheck") g.checked = () => false;
  if (kind === "noTruce") g.passive = () => false;
  if (kind === "staff") {
    // On Waterloo v6 and v7 have identical logistics.
    assert.equal(site, "waterloo");
    g.advise = (s, focus) => Campaign.prototype.advise.call(g, s, focus, true);
  }
  const army = g.armies.France,
    state = {};
  const observer = historical ? Waterloo.guardTrace(g.map, g.corps) : null;
  let warning = null,
    critical = null,
    unsupplied10,
    pressure = 0,
    postWarning = 0;
  while (!g.done) {
    const t = g.turn;
    if (batch === "opening") Waterloo.trialOrders(g, Waterloo.easternPlan, opponent);
    else Waterloo.staffTrial(g, policy, opponent, state);
    g.step();
    if (t === 10) unsupplied10 = g.team(0).filter((u) => !u.supplied).length;
    if (!warning && ["critical", "wavering"].includes(army.status)) warning = t;
    if (
      warning &&
      !army.brokenAt &&
      g.team(0).some((u) => (u.order || g.corps[u.c].order).mode === "press")
    )
      postWarning++;
    if (army.status === "critical" && !critical) {
      const us = g.team(0),
        mean = (k) => Math.round(us.reduce((n, u) => n + u[k], 0) / us.length);
      critical = {
        t,
        hp: Math.round((100 * army.remaining) / army.committed),
        morale: mean("morale"),
        fatigue: mean("fatigue"),
        unsupplied: us.filter((u) => !u.supplied).length,
        disorder: us.filter((u) => u.disorder).length,
        shock: +army.shock.toFixed(1),
      };
    }
    for (const u of g.units) {
      const event = u.setback?.turn === t ? u.setback : null;
      if (event?.reason === "pressure") pressure++;
    }
    observer?.observe(t, g.units, army.brokenAt);
  }
  return {
    seed,
    ...(["opening", "paired"].includes(batch) ? { policy, opponent } : {}),
    turn: g.turn,
    winner: g.winner,
    standing: g.result.sides.map((s) => s.standing),
    broken: Object.values(g.armies).map((a) => a.brokenAt),
    score: g.result.sides.map((s) => s.score),
    warning,
    critical,
    unsupplied10,
    pressure,
    postWarning,
    ...observer?.trace,
  };
}
let rows = [];
if (batch === "opening") {
  for (const opponent of ["historical", "response", "staff"])
    for (let j = 0; j < Number(n ?? 32); j++) rows.push(play(18001 + j, "split", opponent));
} else if (batch === "paired") {
  for (const opponent of ["staff", "protect", "recover", "historical"])
    for (const policy of ["protect", "recover"])
      for (let j = 0; j < Number(n ?? 48); j++) rows.push(play(9001 + j, policy, opponent));
} else if (batch === "historical") {
  for (const first of firstSeed ? [Number(firstSeed)] : [1001, 3001])
    for (let j = 0; j < Number(n ?? 24); j++) rows.push(play(first + j, "historical", "historical"));
} else
  for (let j = 0; j < Number(n ?? 24); j++)
    rows.push(play(Number(firstSeed ?? 10001) + j, "staff", "staff"));
console.log("[\n" + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]");
