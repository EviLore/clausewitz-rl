// Usage: node research/grand/waterloo.cjs > research/grand/waterloo.json
// Keep calibration and subsequent checks separate. No orders have access to RNG.
const phase2 = process.argv.includes("--phase2");
const universal = phase2 || process.argv.includes("--universal");
const logistics = universal || process.argv.includes("--logistics");
const strategic = logistics || process.argv.includes("--strategic");
const { Campaign } = require("../../docs/grand/engine.js");
const { Waterloo } = require("../../docs/grand/atlas.js");
function geometry(width) {
  const { map: m } = new Campaign({ width });
  const errors = {};
  for (const [name, ll] of Object.entries(Waterloo.landmarks)) {
    const [x, y] = Waterloo.local(ll),
      [u, v] = m.geo.metres(m.geo.sites[name]);
    errors[name] = +Math.hypot(x - u, y - v).toFixed(2);
  }
  return { width, metresPerHex: m.geo.pitch, maxSnapMetres: Math.max(...Object.values(errors)), errors };
}
function play(seed, historical) {
  const g = new Campaign({
    seed,
    edition: phase2
      ? "campaign"
      : universal
        ? "sustained"
        : logistics
          ? "logistics"
          : strategic
            ? "strategic"
            : "control",
  });
  const changes = g.goals.map(() => []);
  while (!g.done) {
    const t = g.turn,
      owners = g.goals.map((o) => o.owner);
    for (const side of [0, 1]) historical ? g.historicalOrders(side) : g.delegate(side);
    g.step();
    g.goals.forEach((o, j) => {
      if (o.owner !== owners[j]) changes[j].push(t);
    });
  }
  return {
    seed,
    changes,
    score: g.score,
    winner: g.winner,
    ...(strategic
      ? {
          turn: g.turn,
          broken: Object.values(g.armies).map((a) => a.brokenAt),
          strategic: g.result.sides.map((a) => a.score),
        }
      : {}),
  };
}
function sample(historical, start, runs) {
  const rows = Array.from({ length: runs }, (_, i) => play(start + i, historical));
  const count = (f) => rows.filter(f).length;
  // A capture during turn 1 registers at 11:35. The window spans 17:30–18:30.
  const within = ([t]) => t >= 72 && t <= 84;
  const summary = {
    runs,
    heldHougoumont: count((r) => !r.changes[0].length),
    tookLaHayeSainte: count((r) => r.changes[1].length),
    firstCaptureNearSix: count((r) => within(r.changes[1])),
    plancenoitChanged: count((r) => r.changes[4].length),
    plancenoitChangedTwiceOrMore: count((r) => r.changes[4].length >= 2),
    coalitionWon: count((r) => r.winner === 1),
    joint: count(
      (r) => r.winner === 1 && !r.changes[0].length && within(r.changes[1]) && r.changes[4].length >= 2,
    ),
  };
  return { summary, rows };
}
const audit = {
  geometry: [24, 32, 48, 64, 80, 96, 128].map(geometry),
  rehearsal: sample(true, 1, 24),
  check: sample(true, 1501, 48),
  staff: sample(false, 1501, 48),
};
console.log(JSON.stringify(audit, null, 2));
