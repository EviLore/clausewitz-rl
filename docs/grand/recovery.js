// Waterloo warning study. The simulator supplies only staff proposals, public
// flags and the affected army's own readiness to the decision rule.
(function (root) {
  "use strict";
  const { rules } = typeof module === "undefined" ? root.Cohesion : require("./cohesion.js");
  const plans = {
    staff: "Ordinary staff",
    hold: "Keep holding",
    immediate: "Resume immediately",
    delay: "Resume after 30 minutes",
    ceiling: "Resume if 55% is unreachable",
  };
  // Upper bound until the next deployment. Readiness cannot exceed remaining
  // strength and shock cannot be negative. Both strengths are rounded by assess.
  function ceiling(a) {
    return a.committed ? Math.round((100 * a.remaining) / a.committed) : 0;
  }
  const warned = (a) => a.status === "wavering" || a.status === "critical";
  function orders(g, army, plan, start) {
    const a = g.armies[army],
      s = a.side;
    if (!Object.hasOwn(plans, plan)) throw Error("Unknown recovery plan");
    if (plan === "hold" || (plan === "delay" && g.turn < start + 6)) {
      for (const c of g.corps) {
        if (c.army !== army || g.broken(c) || g.plans[s].length === g.capacity) continue;
        const us = g.members(c.id);
        if (us.length && (c.order.mode !== "hold" || c.pending || us.some((u) => u.pending || u.order)))
          g.plan(s, { c: c.id, mode: "hold" });
      }
      for (const o of g.advise(s, null, true, { skipArmies: new Set([army]) })) g.plan(s, o);
      return;
    }
    const resume =
      plan === "immediate" ||
      (plan === "delay" && g.turn >= start + 6) ||
      (plan === "ceiling" && ceiling(a) < rules.recover);
    for (const o of g.advise(s, null, true, { resumeArmy: resume ? army : null })) g.plan(s, o);
  }
  function assignGuard(g) {
    const corps = g.corps.find((c) => c.army === "France" && c.name === "Guard").id;
    const goal = g.goals.findIndex((o) => o.name === "Plancenoit");
    for (const o of g.advise(0, null, true, { assignment: { corps, goal } })) g.plan(0, o);
  }
  const assignments = {
    opening: "Guard to Plancenoit from the opening",
    warning: "Guard to Plancenoit at first warning",
  };
  function play(g, army, plan, start) {
    if (plan === "opening" || (plan === "warning" && start != null)) {
      assignGuard(g);
      g.delegate(1);
    } else if (start == null || plan === "warning") {
      g.delegate(0);
      g.delegate(1);
    } else {
      orders(g, army, plan, start);
      g.delegate(1 - g.armies[army].side);
    }
  }
  const api = { play, assignments, orders, plans, ceiling, warned };
  if (typeof module === "undefined") root.Recovery = api;
  else module.exports = api;
})(globalThis);
