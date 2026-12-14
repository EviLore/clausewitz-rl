const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { debrief } = require("../../docs/grand/debrief.js");
const P = require("../../docs/grand/plancenoit.js");
const C = require("../../docs/grand/cohesion.js");
function run(saved, plan, reference, { instant = false } = {}) {
  const g = Campaign.restore(saved),
    samples = [],
    actions = [];
  // Research-only ablation. Apply to the French village orders on the
  // switch turn only. Other targets and all Coalition couriers are unchanged.
  if (instant) {
    assert.equal(plan, "later");
    const delay = g.delay.bind(g);
    g.delay = (o) =>
      g.turn === P.plans.later.start && g.corps[o.c].side === 0 && o.target === g.goals[4].i
        ? 0
        : delay(o);
  }
  let warning = null,
    first = null,
    delayed = 0,
    issued = 0,
    firstDelay = null;
  while (!g.done) {
    if (g.armies.France.status !== "steady") warning ??= g.turn;
    P.orders(g, plan);
    g.delegate(1);
    const orders = g.plans.map((os) => JSON.stringify(os));
    if (reference && first === null) {
      const old = reference[g.turn - 1];
      assert.equal(orders[1], old[1]);
      if (orders[0] !== old[0]) first = g.turn;
    }
    actions.push(orders);
    for (const o of g.plans[0])
      if (o.target === g.goals[4].i) {
        issued++;
        if (g.delay(o)) {
          delayed++;
          firstDelay ??= g.turn;
        }
      }
    g.step();
    const x = P.sample(g);
    assert.equal(!x.cause, C.calculate(g)[0].secured.includes(g.goals[4].name));
    samples.push(x);
  }
  const d = debrief(g),
    s = g.result.sides;
  const result = {
    first,
    warning,
    issued,
    delayed,
    firstDelay,
    ...P.events(samples),
    breakAt: g.armies.France.brokenAt,
    score: s.map((r) => r.score),
    margin: d.margin,
    ready: d.forces[0].readyPct,
    checks: d.counts[0][4],
    qualified: s[0].qualified.map((o) => g.goals.findIndex((x) => x.name === o)),
    winner: g.winner,
  };
  return { result, actions };
}
function trial(seed, plans = Object.keys(P.plans)) {
  const saved = new Campaign({ seed }).save(),
    branches = {};
  let reference;
  for (const plan of plans) {
    const { result, actions } = run(saved, plan, reference);
    reference ??= actions;
    branches[plan] = result;
  }
  return { seed, branches };
}
function ablation(seed) {
  const saved = new Campaign({ seed }).save();
  const ordinary = run(saved, "later");
  const instant = run(saved, "later", undefined, { instant: true });
  assert.deepEqual(
    instant.actions.slice(0, P.plans.later.start),
    ordinary.actions.slice(0, P.plans.later.start),
  );
  return { seed, branches: { later: ordinary.result, instant: instant.result } };
}
if (require.main === module) {
  const [start, count, mode] = process.argv.slice(2);
  const rows = Array.from({ length: +count }, (_, i) =>
    mode === "delay"
      ? ablation(+start + i)
      : trial(+start + i, mode === "audit" ? ["staff"] : undefined),
  );
  console.log("[\n" + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]");
}
module.exports = { trial, run, ablation };
