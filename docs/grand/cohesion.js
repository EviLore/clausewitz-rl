// Campaign rules. All coefficients are game parameters. Names, timetable,
// seed and historical outcomes do not enter the thresholds or adjudication.
(function (root) {
  "use strict";
  const Logistics = typeof module === "undefined" ? root.Logistics : require("./logistics.js");
  const rules = Object.freeze({
    warning: 50,
    recover: 55,
    breakAt: 40,
    criticalTurns: 2,
    influenceMetres: 525,
    strengthPerPoint: 5000,
    localShock: 6,
  });
  const victory = Object.freeze({ window: 6, required: 4 });
  // Unsurveyed maps use the normalized 5.6 km field convention from the atlas.
  const pitch = (g) => g.map.geo?.pitch ?? 5600 / g.map.w;
  const radius = (g) => Math.max(1, Math.round(rules.influenceMetres / pitch(g)));
  function ready(u) {
    if (u.i < 0 || u.hp <= 0 || u.disorder || u.routed) return 0;
    return (
      ((u.men * u.hp) / 100) *
      (0.55 + (0.45 * u.morale) / 100) *
      (1 - (0.35 * u.fatigue) / 100) *
      (!u.supplied
        ? 0.65
        : u.connected === false
          ? 0.65 + (0.35 * u.stock) / Logistics.rules.capacity
          : 1)
    );
  }
  function setup(g) {
    const armies = {};
    for (const c of g.corps) {
      armies[c.army] ??= {
        name: c.army,
        side: c.side,
        status: "expected",
        critical: 0,
        brokenAt: null,
        shock: 0,
      };
    }
    return armies;
  }
  // Shock is accumulated from a snapshot, never recursively within a single turn.
  function propagate(g, breaks) {
    const penalty = new Map();
    for (const { i, c, men } of breaks) {
      const a = g.armies[c.army];
      if (a.brokenAt) continue;
      a.shock += Math.min(3, (50 * men) / Math.max(1, a.committed));
      for (const j of g.map.disk(i, 2)) {
        const v = g.units[g.occ[j]];
        if (v && v.side === c.side && !v.routed)
          penalty.set(v, Math.min(18, (penalty.get(v) || 0) + rules.localShock));
      }
    }
    for (const [v, n] of penalty) v.morale = Math.max(0, v.morale - n);
  }
  // Recompute derived values on deployment, but advance the latch exactly once
  // per resolved turn. Undeployed groups cannot sustain the army in advance.
  function assess(g, tick) {
    for (const a of Object.values(g.armies)) {
      const commands = g.corps.filter((c) => c.army === a.name && c.due <= g.turn);
      const units = commands.flatMap((c) => c.ids.map((id) => g.units[id]));
      a.committed = units.reduce((n, u) => n + u.men, 0);
      a.remaining = Math.round(units.reduce((n, u) => n + (u.i >= 0 ? (u.men * u.hp) / 100 : 0), 0));
      a.escaped = Math.round(units.reduce((n, u) => n + (u.escaped ? (u.men * u.hp) / 100 : 0), 0));
      a.ready = Math.round(units.reduce((n, u) => n + ready(u), 0));
      a.cohesion = a.committed ? Math.max(0, Math.round((100 * a.ready) / a.committed - a.shock)) : 0;
      if (!a.committed || a.brokenAt) continue;
      // Preserve the last pre-route reading. Once the army breaks, ready()
      // drops to zero and retreat would otherwise erase the cause.
      if (g.recovery) {
        const present = units.filter((u) => u.i >= 0 && u.hp > 0);
        a.readiness = {
          cohesion: a.cohesion,
          ready: a.ready,
          remaining: a.remaining,
          committed: a.committed,
          shock: +a.shock.toFixed(1),
          present: present.length,
          tired: present.filter((u) => u.fatigue >= 65).length,
          shaken: present.filter((u) => u.morale < 50).length,
          disorder: present.filter((u) => u.disorder).length,
          empty: present.filter((u) => !u.supplied).length,
        };
      }
      if (a.status === "expected") a.status = "steady";
      if (!tick) continue;
      const was = a.status;
      a.critical = a.cohesion <= rules.breakAt ? a.critical + 1 : 0;
      if (a.critical >= rules.criticalTurns) {
        a.status = "broken";
        a.brokenAt = g.turn;
        a.ready = 0;
        a.cohesion = 0;
        for (const c of commands) {
          c.pending = null;
          for (const u of g.members(c.id)) {
            u.routed = true;
            u.pending = null;
            delete u.detour;
          }
        }
      } else if (a.critical) a.status = "critical";
      else if (a.cohesion <= rules.warning || (was !== "steady" && a.cohesion < rules.recover))
        a.status = "wavering";
      else a.status = "steady";
      if (a.status !== was)
        g.event(
          a.name +
            " · " +
            (a.brokenAt
              ? "army broke and began to retreat"
              : a.status + " at " + a.cohesion + "% cohesion"),
          a.side,
        );
    }
  }
  // A routed counter leaves through its own rear edge. It cannot take a flag
  // or accept new orders. Record surviving strength separately from dispersals.
  function retire(g, u) {
    const m = g.map,
      c = g.corps[u.c],
      east = c.army === "Prussia";
    const distance = (i) => (east ? m.w - 1 - (i % m.w) : u.side ? m.row(i) : m.h - 1 - m.row(i));
    for (let k = 0; k < Math.max(1, Math.round(175 / pitch(g))); k++) {
      if (distance(u.i) === 0) {
        u.escaped = true;
        g.relocate(u, -1);
        return;
      }
      const next = m.ns[u.i]
        .filter((j) => m.tiles[j].cost && g.occ[j] === -1 && distance(j) < distance(u.i))
        .sort(
          (a, b) => m.price(a, g.rain) - m.price(b, g.rain) || m.dist(a, c.origin) - m.dist(b, c.origin),
        )[0];
      if (next === undefined) break;
      g.relocate(u, next);
    }
  }
  // Each formation contributes only once to field strength even if two areas overlap.
  function calculate(g, claims) {
    const range = radius(g);
    const areas = g.goals.map(() => [0, 0]);
    const fields = [0, 1].map((side) => {
      const field = g.team(side).reduce((sum, u) => {
        if (!u.supplied || !ready(u)) return sum;
        let present = false;
        g.goals.forEach((o, k) => {
          if (g.map.dist(u.i, o.i) <= range) {
            areas[k][side] += ready(u);
            present = true;
          }
        });
        return sum + (present ? ready(u) : 0);
      }, 0);
      return field;
    });
    // This upper bound uses public ownership and own strength only.
    if (claims) g.goals.forEach((o, k) => claims.push(areas[k][o.owner] > 0 ? o.owner : -1));
    // Compare local presence only after both sides have been counted.
    const sides = fields.map((field, side) => {
      const secured = g.goals.filter(
        (o, k) => o.owner === side && areas[k][side] > 0 && areas[k][side] * 2 >= areas[k][1 - side],
      );
      const control = secured.reduce((n, o) => n + o.value, 0);
      const points = g.window
        ? qualify(g.goals, g.window, side)
        : { score: Math.round((control + field / rules.strengthPerPoint) * 10) / 10 };
      const standing = Object.values(g.armies).some(
        (a) => a.side === side && !a.brokenAt && a.remaining > 0,
      );
      return {
        standing,
        field: Math.round(field),
        secured: secured.map((o) => o.name),
        control,
        ...points,
      };
    });
    return sides;
  }
  // Record only completed turns of the final scoring window. Calls to view,
  // save and restore must never count as additional observations.
  function record(g) {
    if (g.turn <= g.map.spec.limit - victory.window) return;
    const claims = [];
    const sides = calculate(g, claims);
    const secured = g.goals.map((o) => sides.findIndex((s) => s.secured.includes(o.name)));
    g.window.push({ turn: g.turn, secured, claims });
  }
  function progress(g, side) {
    return {
      ...victory,
      start: g.map.spec.limit - victory.window + 1,
      radius: radius(g),
      observations: g.window.map((row) => ({
        turn: row.turn,
        supported: row.claims.map((s) => s === side),
      })),
    };
  }
  function qualify(goals, observations, side) {
    const counts = goals.map((_, j) => observations.filter((r) => r.secured[j] === side).length);
    const qualified = goals.filter(
      (_, j) => counts[j] >= victory.required && observations.at(-1).secured[j] === side,
    );
    return {
      counts,
      qualified: qualified.map((o) => o.name),
      score: qualified.reduce((n, o) => n + o.value, 0),
    };
  }
  function verdict(g) {
    const [a, b] = calculate(g);
    let winner, reason;
    if (!a.standing && !b.standing) {
      winner = -1;
      reason = "Both sides broke";
    } else if (!a.standing || !b.standing) {
      winner = a.standing ? 0 : 1;
      reason = "Only one side remained organized";
    } else {
      winner = a.score === b.score ? -1 : Number(b.score > a.score);
      reason = g.window
        ? winner === -1
          ? "Equal sustained control"
          : "Sustained control"
        : winner === -1
          ? "Equal strategic scores"
          : "Secured ground and organized field strength";
    }
    return {
      sides: [a, b],
      winner,
      reason,
      ...(g.window ? { observations: g.window.map(({ turn, secured }) => ({ turn, secured })) } : {}),
    };
  }
  const api = {
    victory,
    record,
    qualify,
    progress,
    radius,
    rules,
    ready,
    setup,
    propagate,
    assess,
    retire,
    calculate,
    verdict,
  };
  if (typeof module !== "undefined") module.exports = api;
  else root.Cohesion = api;
})(globalThis);
