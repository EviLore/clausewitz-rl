// Same two-turn opening and four-order limit as v5_openings.py.
"use strict";
const { createHash } = require("node:crypto");
const { Campaign } = require("../../docs/grand/engine.js");

const haltTurn = [Infinity, 6, 8, 12, 14, 16];
const pressTurns = [0, 0, 9, 4, 5, 6];

function checkPlan(farm, defense) {
  if (!Number.isInteger(farm) || farm < 0 || farm >= pressTurns.length)
    throw Error("Invalid farm index");
  if (!Number.isInteger(defense) || defense < 0 || defense >= haltTurn.length)
    throw Error("Invalid defense index");
}

function scheduled(t, farm, defense) {
  return t === 2 || t === 3 || (farm !== 0 && t >= 10) || t >= haltTurn[defense];
}

function orders(view, farm, defense) {
  checkPlan(farm, defense);
  const t = view.turn;
  if (!scheduled(t, farm, defense)) return [];
  const active = new Set(view.units.map((u) => u.c));
  const broken = new Set(view.strategy.armies.filter((a) => a.brokenAt != null).map((a) => a.name));
  const out = [];
  for (const c of view.corps) {
    if (!active.has(c.id) || broken.has(c.army)) continue;
    const atFarm = c.number === 0 || c.number === 5;
    let mode;
    if (t <= 3) {
      const first = atFarm || c.number === 1 || c.number === 2;
      if (t !== (first ? 2 : 3)) continue;
      mode = atFarm ? "press" : "march";
    } else {
      if (c.pending) continue;
      if (atFarm ? farm === 0 || t < 10 : t < haltTurn[defense]) continue;
      mode = atFarm && t >= 29 && (t - 29) % 9 < pressTurns[farm] ? "press" : "hold";
      if (c.order.mode === mode) continue;
    }
    const order = { c: c.id, mode };
    if (mode !== "hold") order.target = view.goals[atFarm ? 1 : 4].i;
    out.push(order);
    // Revisit deferred corps on the next turn, including the second defense halt.
    if (out.length === 4) break;
  }
  return out;
}

// Project only the fields read from g.view(0), avoiding a full visibility raster per turn.
function frenchView(g) {
  return {
    turn: g.turn,
    units: g.team(0).map(({ c }) => ({ c })),
    strategy: {
      armies: Object.values(g.armies)
        .filter((a) => a.side === 0)
        .map(({ name, brokenAt }) => ({ name, brokenAt })),
    },
    corps: g.corps
      .filter((c) => c.side === 0)
      .map(({ id, number, army, pending, order }) => ({
        id,
        number,
        army,
        pending: Boolean(pending),
        order: { mode: order.mode },
      })),
    goals: g.goals.map(({ i }) => ({ i })),
  };
}

function play(seed, opponent, farm, defense) {
  checkPlan(farm, defense);
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw Error("Invalid seed");
  if (opponent !== "staff" && opponent !== "late") throw Error("Unknown opponent");
  const g = new Campaign({ site: "waterloo", width: 64, edition: "campaign", seed });
  let openingOrders = 0,
    laterOrders = 0,
    handoff;
  while (!g.done) {
    if (g.turn === 4)
      handoff = createHash("sha256").update(JSON.stringify(g.view(0))).digest("hex");
    if (scheduled(g.turn, farm, defense)) {
      const plan = orders(frenchView(g), farm, defense);
      for (const order of plan) g.plan(0, order);
      if (g.turn <= 3) openingOrders += plan.length;
      else laterOrders += plan.length;
    }
    if (opponent === "staff" || g.turn > 1) g.delegate(1);
    g.step();
  }
  const [a, b] = g.result.sides;
  return {
    seed,
    opponent,
    farm,
    defense,
    turns: g.turn,
    openingOrders,
    laterOrders,
    own: a.score,
    opp: b.score,
    standing: a.standing,
    oppStanding: b.standing,
    winner: g.winner,
    handoff,
  };
}

module.exports = { play, orders };
