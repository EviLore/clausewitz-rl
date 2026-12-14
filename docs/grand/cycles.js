// Same legal high-level orders for the browser and offline policy search.
// A schedule is [farm roster, first rest turn, restart, period, active turns].
(function (root) {
  "use strict";
  function mode(plan, number, t, cohesion = 100, ownsFarm = false) {
    const [farm, rest, restart, period, duty] = plan;
    if (plan[7]?.wait) {
      if (t <= plan[7].wait) return "hold";
      t -= plan[7].wait;
    }
    if (!farm.includes(String(number))) return t < 11 ? "march" : "hold";
    if (plan[5] && cohesion <= plan[5] && (!plan[6] || ownsFarm)) return "hold";
    // Optional experimental variants redistribute Press duration across
    // consecutive cycles without changing the total number of scheduled turns.
    const index = Math.floor((t - restart) / period);
    const active = plan[7]?.durations?.[index] ?? duty;
    return t < rest || (t >= restart && (t - restart) % period < active) ? "press" : "hold";
  }
  function orders(g, plan) {
    for (const c of g.corps) {
      if (g.plans[0].length >= g.capacity) break;
      if (c.side !== 0 || c.pending || g.broken(c) || !g.members(c.id).length) continue;
      const next = mode(plan, c.number, g.turn, g.armies.France.cohesion, g.goals[1].owner === 0);
      const template = plan[7]?.refresh;
      // Reissuing an unchanged order also clears individual orders on arrival.
      const refresh =
        template &&
        g.turn >= template[2] &&
        mode(template, c.number, g.turn) !== mode(template, c.number, g.turn - 1);
      if (c.order.mode !== next || refresh)
        g.plan(0, { c: c.id, mode: next, target: g.goals[next === "march" ? 4 : 1].i });
    }
  }
  const api = { mode, orders };
  if (typeof module === "undefined") root.Cycles = api;
  else module.exports = api;
})(globalThis);
