// Run the live engine from turn 1. The previous offline scorer is an
// independent oracle, never consulted for selecting an action.
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { Waterloo } = require("../../docs/grand/atlas.js");
const { loadGames } = require("./scoring-study.cjs");
const opponent = process.argv[2];
assert.ok(["staff", "protect", "recover", "historical"].includes(opponent));
const rows = loadGames(opponent).map((r) => {
  const g = new Campaign({ edition: "sustained", seed: r.seed }),
    switches = {};
  while (!g.done) {
    Waterloo.staffTrial(g, r.policy, r.opponent, switches);
    g.step();
  }
  assert.equal(g.turn, r.history.length);
  assert.deepEqual(switches, r.switches);
  assert.deepEqual(g.score, r.raw);
  assert.deepEqual(
    Object.values(g.armies).map((a) => a.brokenAt),
    r.broken,
  );
  for (const [s, side] of g.result.sides.entries()) {
    for (const key of ["standing", "control", "field", "secured"])
      assert.deepEqual(side[key], r.sides[s][key]);
  }
  for (const { turn, secured } of g.result.observations) {
    const masks = [0, 1].map((side) =>
      secured.reduce((v, owner, i) => (owner === side ? v | (1 << i) : v), 0),
    );
    assert.deepEqual(masks, r.history[turn - 1]);
  }
  assert.equal(g.winner, r.winners.four);
  return {
    seed: r.seed,
    policy: r.policy,
    opponent,
    old: r.winner,
    winner: g.winner,
    collapse: g.result.sides.some((s) => !s.standing),
    score: g.result.sides.map((s) => s.score),
  };
});
console.log("[\n" + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]");
