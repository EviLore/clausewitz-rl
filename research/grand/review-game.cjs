// One irreversible choice of destination, with the option of keeping the farm
// cycle for another nine real turns before choosing. No payoff for time itself.
const { Campaign } = require("../../docs/grand/engine.js");
const { Grid } = require("../../docs/grand/atlas.js");
const { DECISION_TURN, PLAN_IDS: PLANS, frenchOrders, publicFeatures } = require("./adaptive.cjs");
const { fork } = require("./continuations.cjs");

const REVIEW_TURNS = Object.freeze([DECISION_TURN, 38, 47]);
const OPPONENTS = Object.freeze(["staff", "rear", "east", "reinforce", "screen"]);
const ACTIONS = Object.freeze(["farm", ...REVIEW_TURNS.flatMap((t) => ["ridge" + t, "east" + t])]);
const FEATURES = Object.freeze([
  "cohesion",
  "contacts",
  "horse",
  "stale",
  "farm_owned",
  "farm_near",
  "ridge_owned",
  "ridge_near",
  "east_owned",
  "east_near",
]);
const grid = new Grid(64);

function reviewFeatures(view) {
  if (!REVIEW_TURNS.includes(view.turn)) throw Error("Not a review turn");
  // Reuse v1's single-turn projection at every review. Shift the entire time
  // origin, including contact dates, so report age is invariant.
  const offset = view.turn - DECISION_TURN;
  const fields = publicFeatures({
    ...view,
    turn: DECISION_TURN,
    contacts: view.contacts.map((c) => ({ ...c, turn: c.turn - offset })),
  });
  return Object.fromEntries(FEATURES.map((key) => [key, fields["t" + DECISION_TURN + "_" + key]]));
}

// Coalition decisions can read only the Coalition view. As in adaptive.cjs,
// the built-in staff may fill all remaining slots on the current turn.
function priorities(view, opponent) {
  const lead = new Map();
  for (const u of view.units) if (!lead.has(u.c)) lead.set(u.c, u.i);
  const broken = new Set(view.strategy.armies.filter((a) => a.brokenAt != null).map((a) => a.name));
  const mobile = view.corps.filter(
    (c) => c.number >= 3 && c.number <= 7 && !c.pending && !broken.has(c.army) && lead.has(c.id),
  );
  const orders = [];
  function send(c, mode, target) {
    if (c.order.target !== target) orders.push({ c: c.id, mode, target });
  }
  if (opponent === "rear" || opponent === "east") {
    for (const c of mobile) {
      const goal = opponent === "rear" ? 3 : c.number <= 5 ? 2 : 1;
      send(c, "march", view.goals[goal].i);
    }
    return orders;
  }
  const fresh = view.contacts.filter((c) => c.turn === view.turn);
  if (opponent === "reinforce") {
    let dest,
      most = 0;
    for (const goal of view.goals) {
      if (goal.owner !== view.side) continue;
      const pressure = fresh.filter((c) => grid.dist(c.i, goal.i) <= 6).length;
      if (pressure > most) {
        most = pressure;
        dest = goal.i;
      }
    }
    if (most) {
      const distance = (c) => grid.dist(lead.get(c.id), dest);
      mobile.sort((a, b) => distance(a) - distance(b));
      for (const c of mobile.slice(0, 3)) send(c, "march", dest);
    }
  } else if (opponent === "screen") {
    for (const c of mobile) {
      if (c.number !== 5 && c.number !== 6) continue;
      let dest,
        best = 13;
      for (const report of fresh) {
        const d = grid.dist(lead.get(c.id), report.i);
        if (d < best) {
          best = d;
          dest = report.i;
        }
      }
      if (best <= 12) send(c, "screen", dest);
    }
  }
  return orders;
}

// The policy gets the same subset of its view on non-review turns without
// serializing the visibility raster and event log on each simulator step.
function seat(game, side) {
  return {
    side,
    turn: game.turn,
    units: game.team(side).map((u) => ({ c: u.c, i: u.i })),
    strategy: {
      armies: Object.values(game.armies)
        .filter((a) => a.side === side)
        .map((a) => ({ name: a.name, brokenAt: a.brokenAt })),
    },
    corps: game.corps
      .filter((c) => c.side === side)
      .map(({ id, number, army, pending, order }) => ({ id, number, army, pending, order })),
    goals: game.goals.map(({ i, owner }) => ({ i, owner })),
    contacts: side === 1 ? Object.values(game.memory[side]) : [],
  };
}

function advance(game, job, counts, plan, stop = Infinity) {
  while (!game.done && game.turn < stop) {
    const orders = frenchOrders(seat(game, 0), plan);
    counts.orders += orders.length;
    counts.empty += Number(orders.length === 0);
    for (const order of orders) game.plan(0, order);
    if (job.opponent !== "staff" && game.turn >= job.switchTurn) {
      for (const order of priorities(seat(game, 1), job.opponent)) game.plan(1, order);
    }
    game.delegate(1);
    game.step();
  }
}

function opening({ seed, opponent = "staff", switchTurn = 1, futureSeed = seed }) {
  if (![seed, futureSeed].every((s) => Number.isInteger(s) && s >= 0 && s <= 0xffffffff))
    throw Error("Invalid seed");
  if (!OPPONENTS.includes(opponent)) throw Error("Unknown opponent");
  if (!Number.isInteger(switchTurn) || switchTurn < 1 || switchTurn > REVIEW_TURNS.at(-1))
    throw Error("Invalid switch turn");
  const job = { seed, opponent, switchTurn, futureSeed };
  const game = new Campaign({ seed, site: "waterloo" });
  const counts = { orders: 0, empty: 0 };
  advance(game, job, counts, "farm", DECISION_TURN);
  return { job, counts, game: futureSeed === seed ? game : fork(game.save(), futureSeed) };
}

function finish(game, job, counts, plan) {
  advance(game, job, counts, plan);
  const [france, coalition] = game.result.sides;
  return {
    winner: game.winner,
    score: game.winner === 0 ? 1 : game.winner === -1 ? 0.5 : 0,
    margin: france.score - coalition.score,
    lostOrg: !france.standing,
    turns: game.turn,
    ...counts,
  };
}

function observe(game, job, counts, turn) {
  advance(game, job, counts, "farm", turn);
  if (game.done) throw Error("Campaign ended before the review");
  return reviewFeatures(game.view(0));
}

// Continuing the farm at any review gives exactly the same terminal path.
// Branch off the waiting path only for revisions, retaining the same future.
function playAll(options) {
  const { game, job, counts } = opening(options);
  const views = [],
    outcomes = [];
  for (const turn of REVIEW_TURNS) {
    views.push(observe(game, job, counts, turn));
    const saved = game.save();
    for (const plan of PLANS.slice(1)) {
      outcomes.push(finish(fork(saved, job.futureSeed), job, { ...counts }, plan));
    }
  }
  outcomes.unshift(finish(game, job, counts, "farm"));
  return { ...job, views, outcomes };
}

// The callback cannot see outcomes, the hidden policy, or a later observation.
// Waiting is legal only if a later review exists.
function playLive(options, decide) {
  const { game, job, counts } = opening(options);
  const views = [];
  for (const turn of REVIEW_TURNS) {
    views.push(Object.freeze(observe(game, job, counts, turn)));
    const plan = decide(turn, views.slice());
    if (plan === "wait" && turn !== REVIEW_TURNS.at(-1)) continue;
    if (!PLANS.includes(plan)) throw Error("Invalid decision at turn " + turn);
    const action = plan === "farm" ? plan : plan + turn;
    return { action, outcome: finish(game, job, counts, plan) };
  }
}

module.exports = {
  REVIEW_TURNS,
  PLANS,
  OPPONENTS,
  ACTIONS,
  FEATURES,
  playAll,
  playLive,
  priorities,
  reviewFeatures,
};
