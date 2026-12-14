// node research/grand/phase3.cjs France 10001 24
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const C = require("../../docs/grand/cohesion.js");
const { debrief } = require("../../docs/grand/debrief.js");
const R = require("../../docs/grand/recovery.js");
const goals = (g, s) =>
  C.calculate(g)[s].secured.map((name) => g.goals.findIndex((o) => o.name === name));
function fork(seed, army) {
  const g = new Campaign({ seed });
  while (!g.done && !R.warned(g.armies[army])) {
    g.delegate(0);
    g.delegate(1);
    g.step();
  }
  return g;
}
function run(saved, army, plan, ref) {
  const g = Campaign.restore(saved),
    start = g.turn,
    s = g.armies[army].side;
  let first = null,
    unreachable = 0,
    resumed = null,
    steady = null;
  const actions = [];
  while (!g.done) {
    const a = g.armies[army],
      t = g.turn;
    if (a.status === "wavering" && R.ceiling(a) < C.rules.recover) unreachable++;
    if (a.status === "steady") steady ??= t;
    R.play(g, army, plan, start);
    const own = g.plans[s].filter((o) => g.corps[o.c].army === army);
    if (own.some((o) => o.mode === "press" || o.mode === "march" || o.mode === "screen")) resumed ??= t;
    actions.push(g.plans.map((orders) => JSON.stringify(orders)));
    if (ref && first === null && actions.at(-1)[s] !== ref[t - start][s]) first = t;
    if (ref && (first === null || first === t))
      assert.equal(actions.at(-1)[1 - s], ref[t - start][1 - s]);

    g.step();
  }
  const a = g.armies[army];

  return {
    actions,
    result: {
      first,
      unreachable,
      resumed,
      steady,
      breakAt: a.brokenAt,
      turn: g.turn,
      winner: g.winner,
      detail: debrief(g),
      score: g.result.sides.map((r) => r.score),
      qualified: g.result.sides[s].qualified.map((name) => g.goals.findIndex((o) => o.name === name)),
    },
  };
}

function trial(seed, army) {
  const g = fork(seed, army),
    a = g.armies[army],
    s = a.side;
  const row = {
    seed,
    army,
    side: s,
    start: g.done ? null : g.turn,
    ceiling: R.ceiling(a),
    held: goals(g, s),
    branches: {},
  };
  const saved = g.save();
  let ref;
  for (const plan of Object.keys(R.plans)) {
    const { actions, result } = run(saved, army, plan, ref);
    ref ??= actions;
    row.branches[plan] = result;
  }
  if (army === "France" && ((seed >= 10001 && seed <= 10024) || (seed >= 18001 && seed <= 18032))) {
    const old = require("./phase2-waterloo-" + (seed < 18000 ? "live" : "check") + ".json").find(
      (x) => x.seed === seed,
    );
    const b = row.branches.staff;
    assert.equal(row.start, old.warning === null ? null : old.warning + 1);
    assert.deepEqual(
      [b.score, b.winner, b.breakAt, b.turn],
      [old.score, old.winner, old.broken[0], old.turn],
    );
  }
  return row;
}
if (require.main === module) {
  const [army, first, count] = process.argv.slice(2);
  assert.ok(["France", "Anglo-Allied"].includes(army));
  const rows = Array.from({ length: +count }, (_, i) => trial(+first + i, army));
  console.log("[\n" + rows.map((x) => JSON.stringify(x)).join(",\n") + "\n]");
}
module.exports = { fork, run, trial };
