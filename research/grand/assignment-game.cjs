// One independent destination each for I Corps and Guard. Both assignments
// may be revised once, at the start of the next Press phase.
const { Campaign } = require("../../docs/grand/engine.js");
const { mode } = require("../../docs/grand/cycles.js");
const { challenger } = require("../../docs/grand/cycle-followup.js");
const { DECISION_TURN: START } = require("./adaptive.cjs");
const { priorities, reviewFeatures, OPPONENTS } = require("./review-game.cjs");
const { fork } = require("./continuations.cjs");

const CORRECT = 38;
const GOALS = [1, 3, 2]; // farm, ridge, east
const IDS = Object.freeze(Array.from({ length: 9 }, (_, i) => i));
function orders(view, id) {
  if (!IDS.includes(id)) throw Error("Invalid assignment");
  const active = new Set(view.units.map((u) => u.c));
  const broken = new Set(view.strategy.armies.filter((a) => a.brokenAt != null).map((a) => a.name));
  const out = [];
  for (const c of view.corps) {
    if (out.length >= 4) break;
    if (c.pending || broken.has(c.army) || !active.has(c.id)) continue;
    const next = mode(challenger, c.number, view.turn);
    const index = c.number === 5 ? id % 3 : Math.floor(id / 3);
    const goal = view.turn < START ? 1 : GOALS[index];
    const target = next === "hold" ? -1 : view.goals[next === "march" ? 4 : goal].i;
    if (c.order.mode !== next || c.order.target !== target) out.push({ c: c.id, mode: next, target });
  }
  return out;
}

// Project the fields read by the scripts without copying the visibility
// raster at every step. Review decisions use only the actual French view.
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
    contacts: side ? Object.values(g.memory[side]) : [],
  };
}

function advance(g, job, counts, id, until = Infinity) {
  while (!g.done && g.turn < until) {
    const french = orders(seat(g, 0), id);
    counts.orders += french.length;
    counts.empty += Number(!french.length);
    for (const o of french) g.plan(0, o);
    if (job.opponent !== "staff" && g.turn >= job.switchTurn)
      for (const o of priorities(seat(g, 1), job.opponent)) g.plan(1, o);
    g.delegate(1);
    g.step();
  }
}

function opening(job) {
  const { seed, futureSeed, opponent, switchTurn } = job;
  if (
    ![seed, futureSeed].every((s) => Number.isInteger(s) && s >= 0 && s <= 0xffffffff) ||
    !OPPONENTS.includes(opponent) ||
    !Number.isInteger(switchTurn) ||
    switchTurn < START ||
    switchTurn > CORRECT
  )
    throw Error("Invalid assignment job");
  const g = new Campaign({ site: "waterloo", seed });
  const counts = { orders: 0, empty: 0 };
  advance(g, job, counts, 0, START);
  return { g, counts, early: reviewFeatures(g.view(0)) };
}

function finish(g, job, counts, second) {
  advance(g, job, counts, second);
  const [a, b] = g.result.sides;
  return { winner: g.winner, margin: a.score - b.score, lostOrg: !a.standing, turns: g.turn, ...counts };
}

// On evaluation games compute only the branches used by frozen policies,
// including controls. A request is a set of second assignments for each
// first assignment. No labels are available to that request function.
function simulate(job, firstIds = IDS, request = () => IDS) {
  if (
    !firstIds.length ||
    !firstIds.every((i) => IDS.includes(i)) ||
    new Set(firstIds).size !== firstIds.length
  )
    throw Error("Invalid first choices");
  const { g, counts, early } = opening(job);
  const initial = g.save();
  const branches = {};
  for (const first of firstIds) {
    const game = fork(initial, job.futureSeed),
      totals = { ...counts };
    advance(game, job, totals, first, CORRECT);
    const late = Object.freeze(reviewFeatures(game.view(0)));
    const seconds = [...new Set(request(first, Object.freeze(early), late))].sort((a, b) => a - b);
    if (!seconds.length || !seconds.every((i) => IDS.includes(i))) throw Error("Invalid second choices");
    const snapshot = game.save();
    const outcomes = {};
    for (const second of seconds)
      outcomes[second] = finish(fork(snapshot, job.futureSeed), job, { ...totals }, second);
    branches[first] = { late, outcomes };
  }
  return { ...job, early, branches };
}

function live(job, first, correct) {
  const { g, counts, early } = opening(job);
  const game = fork(g.save(), job.futureSeed);
  advance(game, job, counts, first, CORRECT);
  const late = reviewFeatures(game.view(0));
  const second = correct(Object.freeze(early), Object.freeze(late));
  return { first, second, early, late, outcome: finish(game, job, counts, second) };
}

module.exports = { START, CORRECT, IDS, orders, simulate, live };
