// The operations clock advances once after each resolved turn. Computing
// supply overlays and replaying saves must never refill a formation.
(function (root) {
  "use strict";
  const rules = Object.freeze({ capacity: 12, refill: 2, relocateTurns: 4, restoreTurns: 2 });
  function setup(g) {
    const m = g.map;
    for (const u of g.units) u.stock = rules.capacity;
    return g.hq.map((hq, side) => {
      // Nearest usable road to a point about halfway to the rear boundary.
      const rear = side ? 0 : m.h - 1;
      const target = m.id(hq % m.w, Math.round((rear + m.row(hq)) / 2));
      const candidates = m.tiles.flatMap((tile, i) =>
        tile.cost && Math.abs(m.row(i) - rear) < Math.abs(m.row(hq) - rear) ? [i] : [],
      );
      const price = (i) => m.dist(target, i) + (m.tiles[i].road ? 0 : 2);
      const backup = candidates.sort((a, b) => price(a) - price(b) || a - b)[0];
      if (backup === undefined) throw Error("Missing rear supply point");
      return { side, hq, backup, status: "normal", elapsed: 0, clear: 0 };
    });
  }
  function blocked(g, s, i) {
    const u = g.units[g.occ[i]];
    return !!u && u.side !== s;
  }
  function update(g) {
    for (const h of g.commands) {
      const old = h.status;
      if (!blocked(g, h.side, h.hq) && old === "normal") continue;
      h.elapsed++;
      h.clear = blocked(g, h.side, h.hq) ? 0 : h.clear + 1;
      if (h.clear >= rules.restoreTurns) {
        h.status = "normal";
        h.elapsed = h.clear = 0;
      } else if (h.elapsed <= rules.relocateTurns) h.status = "disrupted";
      else h.status = blocked(g, h.side, h.backup) ? "isolated" : "relocated";
      if (old !== h.status)
        g.event("Headquarters · " + (h.status === "normal" ? "restored" : h.status), h.side);
    }
  }
  function base(h) {
    return h.status === "normal" ? h.hq : h.status === "relocated" ? h.backup : null;
  }
  function courier(g, c) {
    if (c.army !== "Prussia") return base(g.commands[c.side]);
    // Entry groups keep their own command network even if their ally loses HQ.
    if (!blocked(g, c.side, c.origin)) return c.origin;
    return (
      g.corps.find((v) => v.army === c.army && v.due <= g.turn && !blocked(g, c.side, v.origin))
        ?.origin ?? null
    );
  }
  function provision(u, connected, tick) {
    u.connected = connected;
    if (tick && !u.routed) {
      u.stock = connected ? Math.min(rules.capacity, u.stock + rules.refill) : Math.max(0, u.stock - 1);
    }
    u.supplied = connected || u.stock > 0;
  }
  const api = { rules, setup, update, base, courier, provision };
  if (typeof module !== "undefined") module.exports = api;
  else root.Logistics = api;
})(globalThis);
