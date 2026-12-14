// Read-only diagnostics for completed campaigns with sustained control.
// Never read by an order policy, adjudicator or reward function.
(function (root) {
  "use strict";
  function debrief(g) {
    if (!g.done || !g.window || !g.result) throw Error("Complete a sustained-control game first");
    const { sides } = g.result;
    const standing = sides.every((r) => r.standing);
    const forces = sides.map((r, side) => {
      const armies = Object.values(g.armies).filter((a) => a.side === side);
      const sum = (k) => armies.reduce((x, a) => x + (a[k] || 0), 0);
      const ready = sum("ready"),
        deployed = sum("committed");
      return {
        deployed,
        ready,
        escaped: sum("escaped"),
        field: r.field,
        readyPct: deployed ? Math.round((1000 * ready) / deployed) / 10 : null,
        broken: armies.filter((a) => a.brokenAt).map((a) => a.name),
      };
    });
    // Accounting bound. Transferring a scored objective removes its value
    // from the other side as well as awarding it to the new side.
    let changes = null;
    const margin = standing ? sides[0].score - sides[1].score : null;
    if (standing && g.winner !== -1) {
      const loser = 1 - g.winner;
      const gains = g.goals
        .filter((o) => !sides[loser].qualified.includes(o.name))
        .map((o) => o.value * (sides[g.winner].qualified.includes(o.name) ? 2 : 1))
        .sort((a, b) => b - a);
      let gap = Math.abs(margin);
      for (let i = 0; i < gains.length; i++) {
        gap -= gains[i];
        if (gap < 0) {
          changes = i + 1;
          break;
        }
      }
    }
    return { margin, changes, forces, checks: g.window.length, counts: sides.map((r) => r.counts) };
  }
  const api = { debrief };
  if (typeof module === "undefined") root.GrandDebrief = api;
  else module.exports = api;
})(globalThis);
