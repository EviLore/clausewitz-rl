// Waterloo experiments. Only the orders function is used before a decision.
// The observer reads both sides for retrospective analysis after play.
(function (root) {
  "use strict";
  const C = typeof module === "undefined" ? root.Cohesion : require("./cohesion.js");
  const plans = {
    staff: { label: "Ordinary staff" },
    single: { label: "One objective", code: "44444444" },
    split: { label: "Plancenoit and Hougoumont", code: "44444000" },
    later: { label: "Switch at 14:00", code: "44444000", start: 31 },
    together: { label: "Plancenoit and La Haye Sainte", code: "11441444" },
    early: { label: "La Haye Sainte at 11:40", code: "11441444", second: 3 },
    stagger: { label: "La Haye Sainte at 14:45", code: "11441444", second: 40 },
  };
  function orders(g, plan) {
    const spec = plans[plan];
    if (!spec) throw Error("Unknown Plancenoit plan");
    const start = spec.start ?? 1;
    if (!spec.code || g.turn < start) {
      g.delegate(0);
      return;
    }
    for (const c of g.corps) {
      if (g.plans[0].length >= g.capacity) break;
      if (c.side !== 0 || g.broken(c) || !g.members(c.id).length) continue;
      const j = Number(spec.code[c.number]),
        o = g.goals[j];
      const first = j === 4 ? start : (spec.second ?? start);
      // At most five orders per turn. The sixth through eighth commands
      // receive theirs the following turn if all eight start together.
      const rank = spec.code
        .slice(0, c.number)
        .split("")
        .filter((k) => (k === "4" ? start : (spec.second ?? start)) === first).length;
      const issued = first + Math.floor(rank / g.capacity);
      if (g.turn === issued) g.plan(0, { c: c.id, mode: "press", target: o.i });
      else if (
        g.turn >= first + 11 &&
        c.order.mode !== "hold" &&
        (o.owner === 0 || g.armies.France.status !== "steady")
      )
        g.plan(0, { c: c.id, mode: "hold" });
    }
  }
  function sample(g, state = g) {
    const p = state.goals[4],
      radius = C.radius(g),
      local = [0, 0];
    let present = 0,
      supplied = 0;
    for (const u of state.units) {
      if (u.i < 0 || g.map.dist(u.i, p.i) > radius) continue;
      if (!u.side) {
        present++;
        if (u.supplied) supplied++;
      }
      if (u.supplied) local[u.side] += C.ready(u);
    }
    const [f, c] = local;
    const enough = f > 0 && f * 2 >= c;
    const cause =
      p.owner !== 0
        ? "flag"
        : !f
          ? !present
            ? "absent"
            : !supplied
              ? "supply"
              : "readiness"
          : f * 2 < c
            ? "pressure"
            : null;
    return {
      turn: state.turn + Number(state.done),
      owner: p.owner,
      challenge: p.challenge,
      enough,
      local: local.map(Math.round),
      present,
      supplied,
      cause,
    };
  }
  function events(samples) {
    const first = samples.find((x) => !x.cause),
      loss = first && samples.find((x) => x.turn > first.turn && x.cause);
    return {
      secured: first?.turn ?? null,
      challenged: samples.find((x) => x.challenge > 0)?.turn ?? null,
      pressure: samples.find((x) => x.local[1] > 0)?.turn ?? null,
      loss: loss ?? null,
      flag: samples.find((x) => x.owner === 1)?.turn ?? null,
      empty: first ? (samples.find((x) => x.turn > first.turn && !x.local[0])?.turn ?? null) : null,
    };
  }
  const api = { plans, orders, sample, events };
  if (typeof module === "undefined") root.Plancenoit = api;
  else module.exports = api;
})(globalThis);
