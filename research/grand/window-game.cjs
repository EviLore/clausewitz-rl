// Keep the existing Waterloo scripts and vary the incumbent destination.
// Each later observation is reached by continuing that same incumbent.
const { Campaign } = require("../../docs/grand/engine.js");
const { DECISION_TURN, frenchOrders, publicFeatures } = require("./adaptive.cjs");
const { FEATURES, PLANS, priorities } = require("./review-game.cjs");
const { fork } = require("./continuations.cjs");

function observe(view) {
  const offset = view.turn - DECISION_TURN;
  const features = publicFeatures({
    ...view,
    turn: DECISION_TURN,
    contacts: view.contacts.map((c) => ({ ...c, turn: c.turn - offset })),
  });
  return Object.fromEntries(FEATURES.map((k) => [k, features["t" + DECISION_TURN + "_" + k]]));
}

// Only the own-seat fields consulted by the order scripts. At each review
// the selector gets the ten fields derived from the engine's full view.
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
    contacts: side === 1 ? Object.values(g.memory[side]) : [],
  };
}

function advance(g, job, counts, plan, until = Infinity) {
  while (!g.done && g.turn < until) {
    const orders = frenchOrders(seat(g, 0), plan);
    counts.orders += orders.length;
    counts.empty += Number(!orders.length);
    for (const o of orders) g.plan(0, o);
    if (job.opponent !== "staff" && g.turn >= job.switchTurn)
      for (const o of priorities(seat(g, 1), job.opponent)) g.plan(1, o);
    g.delegate(1);
    g.step();
  }
}

function finish(g, job, counts, plan) {
  advance(g, job, counts, plan);
  const [a, b] = g.result.sides;
  return {
    winner: g.winner,
    margin: a.score - b.score,
    lostOrg: !a.standing,
    // Numbered by the public order of the five goals. Record sustained
    // qualification on BOTH sides, including games decided by collapse.
    goals: g.goals.map((o) =>
      a.qualified.includes(o.name) ? 0 : b.qualified.includes(o.name) ? 1 : -1,
    ),
    turns: g.turn,
    ...counts,
  };
}

function start(job) {
  const { seed, futureSeed, incumbent, opponent, switchTurn, turns } = job;
  if (
    ![seed, futureSeed].every((s) => Number.isInteger(s) && s >= 0 && s <= 0xffffffff) ||
    !PLANS.includes(incumbent) ||
    !["staff", "rear", "east"].includes(opponent) ||
    !Number.isInteger(switchTurn) ||
    switchTurn < 1 ||
    switchTurn > 108 ||
    !Array.isArray(turns) ||
    turns.length < 2 ||
    !turns.every(
      (t, i) =>
        Number.isInteger(t) && t >= 29 && t <= 101 && (t - 29) % 9 === 0 && (!i || t > turns[i - 1]),
    )
  )
    throw Error("Invalid decision window");
  const g = new Campaign({ site: "waterloo", seed }),
    counts = { orders: 0, empty: 0 };
  advance(g, job, counts, incumbent, turns[0]);
  return { game: seed === futureSeed ? g : fork(g.save(), futureSeed), counts };
}

function review(game, job, counts, t) {
  advance(game, job, counts, job.incumbent, t);
  if (game.done) throw Error("Campaign ended before review");
  return observe(game.view(0));
}

function simulate(job) {
  const { game, counts } = start(job);
  const views = [],
    alternatives = [];
  for (const t of job.turns) {
    views.push(review(game, job, counts, t));
    const snapshot = game.save();
    alternatives.push(
      PLANS.filter((p) => p !== job.incumbent).map((p) =>
        finish(fork(snapshot, job.futureSeed), job, { ...counts }, p),
      ),
    );
  }
  const stay = finish(game, job, counts, job.incumbent);
  return { ...job, views, stay, alternatives };
}

function outcome(row, i, plan) {
  const plans = PLANS.filter((p) => p !== row.incumbent);
  if (!PLANS.includes(plan) || !row.alternatives[i]) throw Error("Unknown action");
  return plan === row.incumbent ? row.stay : row.alternatives[i][plans.indexOf(plan)];
}

function live(job, decide) {
  const { game, counts } = start(job);
  for (const t of job.turns) {
    const p = decide(t, Object.freeze(review(game, job, counts, t)));
    if (p === "wait" && t !== job.turns.at(-1)) continue;
    if (!PLANS.includes(p)) throw Error("Illegal live decision");
    return { turn: t, plan: p, outcome: finish(game, job, counts, p) };
  }
}
module.exports = { simulate, live, observe, outcome, PLANS };
