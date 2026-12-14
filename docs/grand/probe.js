// The interactive command lesson and the headless study share this experiment.
(function (root) {
  "use strict";
  const { Campaign } = typeof module !== "undefined" ? require("./engine.js") : root.GrandGame;
  function roll(snapshot, side, order, interval) {
    const g = Campaign.restore(snapshot);
    const margin = () => g.score[side] - g.score[1 - side];
    const start = g.turn;
    g.plan(side, order);
    let early;
    while (!g.done) {
      if (g.turn > start && (g.turn - start - 1) % interval === 0) g.delegate(side);
      g.delegate(1 - side);
      g.step();
      if (g.turn === start + 5) early = margin();
    }
    return { early, margin: margin(), reward: g.winner === -1 ? 0 : g.winner === side ? 1 : -1 };
  }

  function makeProbe(site, seed, side) {
    const g = new Campaign({ edition: "pilot", site, seed });
    while (g.turn < 18) {
      g.delegate(0);
      g.delegate(1);
      g.step();
    }
    const c = g.corps.find((c) => c.side === side && g.members(c.id).length);
    const snapshot = g.save();
    const options = [
      { c: c.id, mode: "rally" },
      ...g.goals.map((goal) => ({ c: c.id, mode: "press", target: goal.i })),
    ];

    return { g, c, options, run: (o) => [1, 6].map((interval) => roll(snapshot, side, o, interval)) };
  }
  if (typeof module !== "undefined") module.exports = makeProbe;
  else root.makeProbe = makeProbe;
})(globalThis);
