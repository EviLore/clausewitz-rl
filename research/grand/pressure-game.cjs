// One irreversible move to the farm, either immediately or after holding
// the ridge for another cycle. Only the waiting path has a later report.
const { createHash } = require("node:crypto");
const { Campaign } = require("../../docs/grand/engine.js");
const { fork } = require("./continuations.cjs");
const { orders } = require("./assignment-game.cjs");
const { seat, coalition } = require("./position-game.cjs");
const { observe } = require("./window-game.cjs");

const ALL = Object.freeze([3, 4, 5, 6, 7]);
const STRESS = {
  ridge: { from: null, until: null, corps: [] },
  full: { from: 43, until: null, corps: ALL },
  temporary: { from: 43, until: 48, corps: ALL },
  small: { from: 43, until: null, corps: [3, 4] },
};

function attacking(plan, t) {
  return plan.from !== null && t >= plan.from && (plan.until === null || t < plan.until);
}
function priority(view, plan) {
  const rear = coalition(view, "rear", 33);
  if (!attacking(plan, view.turn)) return rear;
  const press = coalition(view, "press", 33);
  if (plan.corps.length === ALL.length) return press;
  const ids = new Set(view.corps.filter((c) => plan.corps.includes(c.number)).map((c) => c.id));
  return {
    manual: [...press.manual.filter((o) => ids.has(o.c)), ...rear.manual.filter((o) => !ids.has(o.c))],
    // Only pressing corps override staff advice. As in the rear policy,
    // the staff can still rest or redirect the other corps.
    assigned: press.assigned.filter((c) => ids.has(c)),
  };
}

function advance(g, counts, id, plan, until = Infinity, trace) {
  while (!g.done && g.turn < until) {
    const t = g.turn,
      view = trace ? g.view(0) : seat(g, 0);
    if (trace) {
      trace.hash.update(JSON.stringify(view));
      if ([43, 47, 56].includes(t)) {
        trace.views[t] = observe(view);
        trace.hashes[t] = trace.hash.copy().digest("hex");
      }
    }
    const french = orders(view, id);
    counts.orders += french.length;
    counts.empty += Number(!french.length);
    for (const o of french) g.plan(0, o);
    if (t < 33) g.delegate(1);
    else {
      const { manual, assigned } = priority(seat(g, 1), plan);
      for (const o of manual) g.plan(1, o);
      for (const o of g.advise(1)) if (!assigned.includes(o.c)) g.plan(1, o);
    }
    g.step();
    if (trace) {
      // Audit only, never passed to a French decision.
      const active = g.corps.filter((c) => c.side === 1 && plan.corps.includes(c.number));
      const pressing = active.filter((c) => c.order.mode === "press" && c.order.target === g.goals[1].i);
      // A press issued on the last attack turn can arrive one turn late.
      // Count it if it actually stood after dispatch, without extending orders.
      if (attacking(plan, t) || t === plan.until)
        for (const c of pressing) trace.engaged.add(c.number);
      if (plan.until !== null && t >= plan.until)
        for (const c of active)
          if (trace.engaged.has(c.number) && c.order.target === g.goals[3].i)
            trace.returned.add(c.number);
    }
  }
}
function finish(saved, seed, counts, id, plan) {
  const g = fork(saved, seed);
  advance(g, counts, id, plan);
  const [a, b] = g.result.sides;
  return { winner: g.winner, margin: a.score - b.score, lostOrg: !a.standing, turns: g.turn, ...counts };
}

function simulate(job, plans = STRESS, includeFarm38 = true) {
  const { seed, futureSeed } = job;
  if (![seed, futureSeed].every((s) => Number.isInteger(s) && s >= 0 && s <= 0xffffffff))
    throw Error("Invalid stream");
  for (const { from, until, corps } of Object.values(plans)) {
    if (
      !Array.isArray(corps) ||
      new Set(corps).size !== corps.length ||
      !corps.every((n) => ALL.includes(n)) ||
      (from === null
        ? corps.length || until !== null
        : !Number.isInteger(from) || from <= 38 || from > 56 || !corps.length) ||
      (until !== null && (!Number.isInteger(until) || until <= from || until > 108))
    )
      throw Error("Invalid pressure schedule");
  }
  const g = new Campaign({ site: "waterloo", seed }),
    counts = { orders: 0, empty: 0 };
  advance(g, counts, 0, STRESS.ridge, 29);
  const common = fork(g.save(), futureSeed);
  advance(common, counts, 1, STRESS.ridge, 38);
  const start = common.save(),
    branches = {};
  for (const [opponent, plan] of Object.entries(plans)) {
    const wait = fork(start, futureSeed),
      totals = { ...counts };
    const trace = {
      hash: createHash("sha256"),
      views: {},
      hashes: {},
      engaged: new Set(),
      returned: new Set(),
    };
    advance(wait, totals, 4, plan, 47, trace);
    const outcomes = {};
    if (includeFarm38) outcomes.farm38 = finish(start, futureSeed, { ...counts }, 0, plan);
    outcomes.farm47 = finish(wait.save(), futureSeed, { ...totals }, 0, plan);
    advance(wait, totals, 4, plan, 56, trace);
    const review = wait.save();
    // At 56 the view precedes both players' decisions, including a simultaneous release.
    const view = wait.view(0);
    trace.views[56] = observe(view);
    trace.hashes[56] = trace.hash.update(JSON.stringify(view)).digest("hex");
    outcomes.farm56 = finish(review, futureSeed, { ...totals }, 0, plan);
    outcomes.ridge = finish(review, futureSeed, { ...totals }, 4, plan);
    branches[opponent] = {
      views: trace.views,
      hashes: trace.hashes,
      engaged: [...trace.engaged].sort(),
      returned: [...trace.returned].sort(),
      outcomes,
    };
  }
  return { ...job, branches };
}
module.exports = { ALL, STRESS, priority, simulate, advance };
