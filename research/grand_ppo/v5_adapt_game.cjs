// The selector sees 56 French public reports. Opponent labels, saved games,
// continuation seeds, delivery audits and terminal outcomes stay in the evaluator.
"use strict";
const { createHash } = require("node:crypto");
const { Campaign } = require("../../docs/grand/engine.js");
const { fork } = require("../grand/continuations.cjs");
const { seat } = require("../grand/position-game.cjs");
const { ALL, STRESS, advance, priority } = require("../grand/pressure-game.cjs");
const { FEATURES } = require("../grand/review-game.cjs");
const { observe } = require("../grand/window-game.cjs");

const REVIEW = 56;

function validate(seed, futureSeed, plans, clock) {
  if (![seed, futureSeed].every((s) => Number.isInteger(s) && s >= 0 && s <= 0xffffffff))
    throw Error("Invalid stream");
  if (!plans || typeof plans !== "object" || Array.isArray(plans) || !Object.keys(plans).length)
    throw Error("Missing opponent plans");
  for (const plan of Object.values(plans)) {
    if (!plan || typeof plan !== "object") throw Error("Invalid pressure schedule");
    const { from, until, corps } = plan;
    if (
      !Array.isArray(corps) ||
      new Set(corps).size !== corps.length ||
      !corps.every((n) => ALL.includes(n)) ||
      (from === null
        ? corps.length || until !== null
        : !Number.isInteger(from) || from <= 38 || from > REVIEW || !corps.length) ||
      (until !== null && (!Number.isInteger(until) || until <= from || until > 108))
    )
      throw Error("Invalid pressure schedule");
  }
  if (!Array.isArray(clock) || clock.length !== 108) throw Error("Expected 108 clock bundles");
  for (const bundle of clock) {
    if (!Array.isArray(bundle) || bundle.length > 4) throw Error("Invalid clock bundle");
    const seen = new Set();
    for (const o of bundle) {
      if (
        !o ||
        Object.keys(o).some((k) => !["c", "mode", "target"].includes(k)) ||
        !Number.isInteger(o.c) || o.c < 0 || o.c >= 8 || seen.has(o.c) ||
        !["hold", "press", "march"].includes(o.mode) ||
        (o.mode === "hold"
          ? o.target !== undefined && o.target !== -1
          : !Number.isInteger(o.target) || o.target < 0 || o.target >= 4096)
      )
        throw Error("Invalid clock order");
      seen.add(o.c);
    }
  }
}

function report(view) {
  const fields = observe(view);
  return FEATURES.map((name) => fields[name]);
}

function hashView(view) {
  return createHash("sha256").update(JSON.stringify(view)).digest("hex");
}

function collect(game, counts, history, id, plan, stop, trace) {
  while (!game.done && game.turn < stop) {
    history.push(report(game.view(0)));
    advance(game, counts, id, plan, game.turn + 1, trace);
  }
  if (game.done || game.turn !== stop) throw Error("Campaign ended before the shared decision");
}

function result(game, orders) {
  const [a, b] = game.result.sides;
  return {
    turns: game.turn, winner: game.winner, standing: a.standing, oppStanding: b.standing,
    own: a.score, opp: b.score, orders,
  };
}

function finish(snapshot, futureSeed, handoff, counts, plan, id) {
  const game = fork(snapshot, futureSeed);
  if (hashView(game.view(0)) !== handoff) throw Error("Branch differs at the public decision");
  const totals = { ...counts };
  advance(game, totals, id, plan);
  return result(game, totals.orders);
}

// Replay the original clock from turn 1. Its opening is different, so it
// needs its own prefix and is never a candidate at the shared decision.
function clockAdvance(game, clock, plan, count, until = Infinity) {
  while (!game.done && game.turn < until) {
    const bundle = clock[game.turn - 1];
    if (bundle.length) {
      const view = seat(game, 0);
      const active = new Set(view.units.map((u) => u.c));
      const broken = new Set(view.strategy.armies.filter((a) => a.brokenAt != null).map((a) => a.name));
      for (const c of view.corps) if (broken.has(c.army)) active.delete(c.id);
      for (const o of bundle) {
        if (!active.has(o.c)) continue;
        game.plan(0, o);
        count++;
      }
    }
    if (game.turn < 33) game.delegate(1);
    else {
      const { manual, assigned } = priority(seat(game, 1), plan);
      for (const o of manual) game.plan(1, o);
      for (const o of game.advise(1)) if (!assigned.includes(o.c)) game.plan(1, o);
    }
    game.step();
  }
  return count;
}

function play(seed, futureSeed, plans, clock) {
  validate(seed, futureSeed, plans, clock);
  const initial = new Campaign({ site: "waterloo", seed });
  const counts = { orders: 0, empty: 0 };
  const prefix = [];
  collect(initial, counts, prefix, 0, STRESS.ridge, 29);
  const common = fork(initial.save(), futureSeed);
  collect(common, counts, prefix, 1, STRESS.ridge, 38);
  const start = common.save();

  const clockInitial = new Campaign({ site: "waterloo", seed });
  const early = clockAdvance(clockInitial, clock, STRESS.ridge, 0, 29);
  const clockCommon = fork(clockInitial.save(), futureSeed);
  const clockCount = clockAdvance(clockCommon, clock, STRESS.ridge, early, 38);
  const clockStart = clockCommon.save();

  const branches = Object.create(null);
  for (const [name, plan] of Object.entries(plans)) {
    const game = fork(start, futureSeed);
    const totals = { ...counts };
    const history = prefix.slice();
    // Keep the pressure study's audit to the same pre-decision horizon.
    const trace = { hash: createHash("sha256"), views: {}, hashes: {}, engaged: new Set(), returned: new Set() };
    collect(game, totals, history, 4, plan, REVIEW, trace);
    const view = game.view(0);
    history.push(report(view));
    const handoff = hashView(view);
    const snapshot = game.save();
    const clockGame = fork(clockStart, futureSeed);
    const issued = clockAdvance(clockGame, clock, plan, clockCount);
    branches[name] = {
      history,
      handoff,
      engaged: [...trace.engaged].sort(),
      returned: [...trace.returned].sort(),
      farm: finish(snapshot, futureSeed, handoff, totals, plan, 0),
      ridge: finish(snapshot, futureSeed, handoff, totals, plan, 4),
      clock: result(clockGame, issued),
    };
  }
  return { seed, futureSeed, branches };
}

module.exports = { play };
