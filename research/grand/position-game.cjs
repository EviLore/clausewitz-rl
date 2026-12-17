// The two French starts are unchanged. Only the Coalition's public policy varies.
const { createHash } = require("node:crypto");
const { Campaign } = require("../../docs/grand/engine.js");
const { fork } = require("./continuations.cjs");
const { START, CORRECT, orders } = require("./assignment-game.cjs");
const { priorities, reviewFeatures } = require("./review-game.cjs");

const FAMILIAR = Object.freeze(["staff", "rear", "east"]);
const NOVEL = Object.freeze(["press", "reserve", "feint"]);
const DATES = Object.freeze([33, 29]);

// Match the original staff interface. Only the two sides' own units and
// orders, public objectives and reported contacts are needed between reviews.
function seat(g, side) {
  return {
    side,
    turn: g.turn,
    units: g.team(side).map(({ c, i }) => ({ c, i })),
    strategy: {
      armies: Object.values(g.armies)
        .filter((a) => a.side === side)
        .map(({ name, brokenAt }) => ({ name, brokenAt })),
    },
    corps: g.corps
      .filter((c) => c.side === side)
      .map(({ id, number, army, pending, order }) => ({ id, number, army, pending, order })),
    goals: g.goals.map(({ i, owner }) => ({ i, owner })),
    contacts: Object.values(g.memory[side]),
  };
}

function coalition(view, opponent, switchTurn) {
  const elapsed = view.turn - switchTurn;
  if (elapsed < 0 || opponent === "staff") return { manual: [], assigned: [] };
  if (opponent === "feint" && elapsed < 6) opponent = "rear";
  if (opponent === "rear" || opponent === "east")
    return { manual: priorities(view, opponent), assigned: [] };
  if (!NOVEL.includes(opponent)) throw Error("Unknown opponent");
  const farm = view.goals[1];
  const keep = opponent === "reserve" && farm.owner === view.side;
  const mode = keep ? "reserve" : "press",
    target = keep ? -1 : farm.i;
  const active = new Set(view.units.map((u) => u.c));
  const broken = new Set(view.strategy.armies.filter((a) => a.brokenAt != null).map((a) => a.name));
  const manual = [],
    assigned = [];
  for (const c of view.corps) {
    if (c.number < 3 || c.number > 7 || !active.has(c.id) || broken.has(c.army)) continue;
    assigned.push(c.id);
    if (!c.pending && (c.order.mode !== mode || c.order.target !== target))
      manual.push({ c: c.id, mode, target });
  }
  return { manual, assigned };
}

// Record the information that a French policy could retain, separately
// from the private Coalition intervention audit.
function observe(view) {
  return {
    contacts: view.contacts.filter((c) => c.turn === view.turn).length,
    pending: view.corps.filter((c) => c.pending).length,
    due: view.corps.filter((c) => c.pending && c.pending.at === view.turn).length,
  };
}

function advance(g, job, counts, id, until = Infinity, trace) {
  while (!g.done && g.turn < until) {
    const view = trace ? g.view(0) : seat(g, 0);
    if (trace) {
      trace.hash.update(JSON.stringify(view));
      trace.history.push(observe(view));
    }
    const french = orders(view, id);
    counts.orders += french.length;
    counts.empty += Number(french.length === 0);
    for (const o of french) g.plan(0, o);
    let manual = [];
    if (job.opponent !== "staff" && g.turn >= job.switchTurn) {
      const plan = coalition(seat(g, 1), job.opponent, job.switchTurn);
      manual = plan.manual;
      for (const o of manual) g.plan(1, o);
      // Keep unchanged assigned corps on task even between new orders.
      for (const o of g.advise(1)) if (!plan.assigned.includes(o.c)) g.plan(1, o);
    } else g.delegate(1);
    g.step();
    if (trace) {
      trace.issued += manual.length;
      for (const o of manual) trace.waiting.set(o.c, o);
      for (const [c, o] of trace.waiting) {
        const actual = g.corps[c].order;
        if (actual.mode === o.mode && actual.target === o.target) {
          trace.arrived++;
          trace.waiting.delete(c);
        }
      }
    }
  }
}

function finish(game, job, counts, second) {
  advance(game, job, counts, second);
  const [a, b] = game.result.sides;
  return {
    winner: game.winner,
    margin: a.score - b.score,
    lostOrg: !a.standing,
    turns: game.turn,
    ...counts,
  };
}

function simulate(job) {
  if (
    ![job.seed, job.futureSeed].every((s) => Number.isInteger(s) && s >= 0 && s <= 0xffffffff) ||
    ![...FAMILIAR, ...NOVEL].includes(job.opponent) ||
    !DATES.includes(job.switchTurn)
  )
    throw Error("Invalid position job");
  const g = new Campaign({ site: "waterloo", seed: job.seed });
  const counts = { orders: 0, empty: 0 };
  advance(g, job, counts, 0, START);
  const initial = g.save(),
    early = reviewFeatures(g.view(0)),
    branches = {};
  for (const first of [0, 1]) {
    const game = fork(initial, job.futureSeed),
      totals = { ...counts };
    const trace = { history: [], issued: 0, arrived: 0, waiting: new Map(), hash: createHash("sha256") };
    advance(game, job, totals, first, CORRECT, trace);
    const view = game.view(0),
      late = reviewFeatures(view);
    trace.history.push(observe(view));
    const viewHash = trace.hash.update(JSON.stringify(view)).digest("hex");
    const snapshot = game.save(),
      outcomes = {};
    for (const second of [0, 4])
      outcomes[second] = finish(fork(snapshot, job.futureSeed), job, { ...totals }, second);
    const { history, issued, arrived } = trace;
    branches[first] = { late, history, viewHash, issued, arrived, outcomes };
  }
  return { ...job, early, branches };
}
module.exports = { FAMILIAR, NOVEL, DATES, seat, coalition, observe, simulate };
