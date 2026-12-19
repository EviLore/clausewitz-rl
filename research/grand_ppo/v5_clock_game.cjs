// Record public teacher orders or replay a fixed French order sequence.
"use strict";
const { Campaign } = require("../../docs/grand/engine.js");

function checkBundle(bundle) {
  if (!Array.isArray(bundle) || bundle.length > 4) throw Error("Expected at most four orders per turn");
  const seen = new Set();
  for (const order of bundle) {
    if (
      !order ||
      typeof order !== "object" ||
      Array.isArray(order) ||
      "at" in order ||
      "unit" in order ||
      Object.keys(order).some((key) => !["c", "mode", "target"].includes(key))
    )
      throw Error("Invalid order fields");
    const { c, mode, target } = order;
    // The eight French corps in the Waterloo roster have IDs 0 through 7.
    if (!Number.isInteger(c) || c < 0 || c >= 8) throw Error("Invalid French corps");
    if (seen.has(c)) throw Error("Duplicate corps order");
    seen.add(c);
    if (!["hold", "press", "march"].includes(mode)) throw Error("Unknown order mode");
    if (mode === "hold") {
      if (target !== undefined && target !== -1) throw Error("Unexpected hold target");
    } else if (!Number.isInteger(target) || target < 0 || target >= 64 * 64) {
      throw Error("Invalid target");
    }
  }
}

function checkPolicy(policy) {
  if (!policy || typeof policy !== "object" || Array.isArray(policy) || Object.keys(policy).length !== 1)
    throw Error("Expected exactly one teacher or schedule");
  if (Object.hasOwn(policy, "teacher")) {
    const p = policy.teacher;
    if (!Array.isArray(p) || p.length !== 2) throw Error("Expected a pair of teacher indices");
    for (const i of p)
      if (!Number.isInteger(i) || i < 0 || i > 5) throw Error("Invalid teacher index");
  } else if (Object.hasOwn(policy, "schedule")) {
    if (!Array.isArray(policy.schedule) || policy.schedule.length !== 108)
      throw Error("Expected a 108-turn schedule");
    for (const bundle of policy.schedule) checkBundle(bundle);
  } else throw Error("Unknown policy");
}

// No redraws, rescheduling or suppression of unchanged or pending orders.
function available(view, bundle) {
  const active = new Set(view.units.map((u) => u.c));
  const broken = new Set(view.strategy.armies.filter((a) => a.brokenAt != null).map((a) => a.name));
  for (const c of view.corps) if (broken.has(c.army)) active.delete(c.id);
  return bundle.filter((o) => active.has(o.c));
}

function play(seed, opponent, policy) {
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw Error("Invalid seed");
  if (opponent !== "staff" && opponent !== "late") throw Error("Unknown opponent");
  checkPolicy(policy);
  const teacher = Object.hasOwn(policy, "teacher") ? require("./v5_joint_game.cjs").orders : null;
  const g = new Campaign({ site: "waterloo", width: 64, edition: "campaign", seed });
  const actions = [];
  let skipped = 0,
    issued = 0;
  while (!g.done) {
    let bundle;
    if (teacher) {
      bundle = teacher(g.view(0), ...policy.teacher);
      checkBundle(bundle);
      actions.push(bundle);
    } else {
      const planned = policy.schedule[g.turn - 1];
      bundle = planned.length ? available(g.view(0), planned) : planned;
      skipped += planned.length - bundle.length;
    }
    for (const order of bundle) g.plan(0, order);
    issued += bundle.length;
    if (opponent === "staff" || g.turn > 1) g.delegate(1);
    g.step();
  }
  const [a, b] = g.result.sides;
  return {
    seed,
    opponent,
    turns: g.turn,
    own: a.score,
    opp: b.score,
    standing: a.standing,
    oppStanding: b.standing,
    winner: g.winner,
    skipped,
    issued,
    ...(teacher ? { actions } : {}),
  };
}

module.exports = { play };
