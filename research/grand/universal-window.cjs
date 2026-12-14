// Matched branches from one saved position per seed. Only France changes policy.
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { Waterloo } = require("../../docs/grand/atlas.js");
// With --response the Coalition can also resume, starting at the first check.
const response = process.argv.includes("--response");
const rows = [];
for (let seed = 10001; seed <= 10048; seed++) {
  const opening = new Campaign({ edition: "sustained", seed }),
    switches = {};
  const { start, window, required } = opening.strategy(0).victory;
  const last = start + window - required;
  while (opening.turn < start - 18) {
    assert.ok(!opening.done);
    Waterloo.staffTrial(opening, "protect", "protect", switches);
    opening.step();
  }
  const saved = opening.save();
  const baseline = [];
  for (const resume of [null, start - 18, start - 6, start, last, last + 1]) {
    const g = Campaign.restore(saved),
      state = { ...switches };
    let changed = null;
    while (!g.done) {
      Waterloo.staffTrial(
        g,
        resume !== null && g.turn >= resume ? "recover" : "protect",
        response && g.turn >= start ? "recover" : "protect",
        state,
      );
      const orders = JSON.stringify(g.plans[0]);
      if (resume === null) baseline[g.turn] = orders;
      else if (baseline[g.turn] !== orders) changed ??= g.turn;
      g.step();
    }
    rows.push({
      seed,
      resume,
      changed,
      winner: g.winner,
      score: g.result.sides.map((s) => s.score),
      collapse: g.result.sides.some((s) => !s.standing),
    });
  }
}
console.log("[\n" + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]");
