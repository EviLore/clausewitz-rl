// Waterloo, campaign rules. All French plans share the Phase 5 opening, budget
// and Press/Hold schedule. Only I and Guard's objective after the rest varies.
const { Campaign } = require("../../docs/grand/engine.js");
const { Grid } = require("../../docs/grand/atlas.js");
const { mode } = require("../../docs/grand/cycles.js");
const { challenger } = require("../../docs/grand/cycle-followup.js");
const { fork } = require("./continuations.cjs");

const DECISION_TURN = challenger[2] + challenger[7].wait; // First Press after the rest.
const GOALS = { farm: 1, ridge: 3, east: 2 };
const PLAN_IDS = Object.freeze(Object.keys(GOALS));
const OPPONENT_IDS = Object.freeze(["staff", "rear", "east"]);
const HELDOUT_OPPONENT_IDS = Object.freeze(["review3", "pivot_rear", "pivot_east"]);
const grid = new Grid(64);

// The priorities apply to the five Anglo-Allied mobile corps in roster order.
// Garrison and reinforcement orders continue to come from ordinary staff.
const PRIORITIES = { rear: [3, 3, 3, 3, 3], east: [2, 2, 2, 1, 1] };

function frenchOrders(view, plan) {
  if (!PLAN_IDS.includes(plan)) throw Error("Unknown French plan");
  const orders = [];
  const active = new Set(view.units.map((u) => u.c));
  const broken = new Set(view.strategy.armies.filter((a) => a.brokenAt != null).map((a) => a.name));
  for (const c of view.corps) {
    if (orders.length >= 4) break;
    if (c.pending || broken.has(c.army) || !active.has(c.id)) continue;
    const next = mode(challenger, c.number, view.turn);
    const goal = view.turn < DECISION_TURN ? GOALS.farm : GOALS[plan];
    const target = next === "hold" ? -1 : view.goals[next === "march" ? 4 : goal].i;
    if (c.order.mode !== next || c.order.target !== target) orders.push({ c: c.id, mode: next, target });
  }
  return orders;
}

function coalition(game, opponent, switchTurn) {
  if (opponent === "review3" && (game.turn - 1) % 3 !== 0) return;
  // No announcement is added to the French view when priorities change.
  const key = opponent.startsWith("pivot_") && game.turn >= switchTurn ? opponent.slice(6) : opponent;
  const priorities = PRIORITIES[key];
  if (priorities) {
    const view = game.view(1);
    const active = new Set(view.units.map((u) => u.c));
    const broken = new Set(view.strategy.armies.filter((a) => a.brokenAt != null).map((a) => a.name));
    for (const c of view.corps) {
      const goal = priorities[c.number - 3];
      if (goal == null || c.pending || broken.has(c.army) || !active.has(c.id)) continue;
      const target = view.goals[goal].i;
      // Redirect a corps when its standing target differs. Staff can revise
      // matching orders on the same turn, exactly like a player's Delegate.
      if (c.order.target !== target) game.plan(1, { c: c.id, mode: "march", target });
    }
  }
  game.delegate(1);
}

// Only this numeric projection of past and current French views may be passed
// to a selector. Job metadata, opponent ID and terminal outcomes are labels.
function publicFeatures(view) {
  if (view.done || view.side !== 0 || view.turn > DECISION_TURN)
    throw Error("Expected a live French opening");
  const fresh = view.contacts.filter((c) => c.turn === view.turn);
  const fields = {
    cohesion: view.strategy.armies[0].cohesion,
    contacts: fresh.length,
    horse: fresh.filter((c) => c.type === "horse").length,
    stale: view.contacts.length - fresh.length,
  };
  for (const [name, goal] of Object.entries(GOALS)) {
    const dest = view.goals[goal];
    fields[name + "_owned"] = Number(dest.owner === 0);
    fields[name + "_near"] = fresh.filter((c) => grid.dist(c.i, dest.i) <= 6).length;
  }
  return Object.fromEntries(Object.entries(fields).map(([k, v]) => ["t" + view.turn + "_" + k, v]));
}

function advance(game, view, opponent, plan, counts, switchTurn) {
  const orders = frenchOrders(view, plan);
  counts.orders += orders.length;
  counts.empty += Number(!orders.length);
  for (const o of orders) game.plan(0, o);
  coalition(game, opponent, switchTurn);
  game.step();
}

function playAll({
  seed,
  opponent = "staff",
  plans = PLAN_IDS,
  futureSeed,
  futureSeeds,
  switchTurn = 9,
}) {
  if (!Number.isInteger(switchTurn) || switchTurn < 1 || switchTurn > DECISION_TURN)
    throw Error("Invalid switch turn");
  if (![...OPPONENT_IDS, ...HELDOUT_OPPONENT_IDS].includes(opponent)) throw Error("Unknown opponent");
  if (!Number.isInteger(seed)) throw Error("A game seed is required");
  if (futureSeed !== undefined && futureSeeds !== undefined)
    throw Error("Supply only one future seed option");
  const draws = futureSeeds === undefined ? [futureSeed === undefined ? seed : futureSeed] : futureSeeds;
  if (
    !Array.isArray(draws) ||
    !draws.length ||
    new Set(draws).size !== draws.length ||
    !draws.every((v) => Number.isInteger(v) && v >= 0 && v <= 0xffffffff)
  )
    throw Error("Invalid future seeds");
  if (
    !Array.isArray(plans) ||
    !plans.length ||
    new Set(plans).size !== plans.length ||
    !plans.every((p) => PLAN_IDS.includes(p))
  )
    throw Error("Invalid French plans");

  const game = new Campaign({ seed, site: "waterloo" });
  const features = {},
    prefix = { orders: 0, empty: 0 };
  while (game.turn < DECISION_TURN) {
    if (game.done) throw Error("Campaign ended before the common choice");
    const view = game.view(0);
    if (game.turn === 5 || game.turn === 13) Object.assign(features, publicFeatures(view));
    advance(game, view, opponent, "farm", prefix, switchTurn);
  }
  Object.assign(features, publicFeatures(game.view(0)));
  const snapshot = game.save();
  return draws.flatMap((futureSeed) =>
    plans.map((plan) => {
      const branch = fork(snapshot, futureSeed);
      const counts = { ...prefix };
      while (!branch.done) advance(branch, branch.view(0), opponent, plan, counts, switchTurn);
      const [france, coalition] = branch.result.sides;
      return {
        seed,
        opponent,
        plan,
        futureSeed,
        turn: DECISION_TURN,
        features: { ...features },
        winner: branch.winner,
        score: branch.winner === 0 ? 1 : branch.winner === -1 ? 0.5 : 0,
        margin: france.score - coalition.score,
        standing: france.standing,
        turns: branch.turn,
        ...counts,
      };
    }),
  );
}

function play({ seed, opponent, plan, futureSeed, switchTurn }) {
  return playAll({ seed, opponent, plans: [plan], futureSeed, switchTurn })[0];
}

module.exports = {
  DECISION_TURN,
  PLAN_IDS,
  OPPONENT_IDS,
  HELDOUT_OPPONENT_IDS,
  play,
  playAll,
  frenchOrders,
  publicFeatures,
};
