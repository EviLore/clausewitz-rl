// Outcome checks, independent of the historical narration. No state edits.
// node research/grand/waterloo-audit.cjs > research/grand/waterloo-audit.json
const { Campaign } = require("../../docs/grand/engine.js");
const { Waterloo } = require("../../docs/grand/atlas.js");
const assert = require("node:assert/strict");
// Reconstruct the frozen pre-audit scenario for a paired regression comparison.
if (process.argv.includes("--before")) {
  Campaign.prototype.bypass = () => [];
  Waterloo.phases.find((p) => p.turn === 25).commands[0][2] = 1;
  Waterloo.phases.find((p) => p.turn === 69).commands[0].length = 3;
}
// No flag reproduces the archived control-only experiment.
const phase2 = process.argv.includes("--phase2");
const universal = phase2 || process.argv.includes("--universal");
const logistics = universal || process.argv.includes("--logistics");
const strategic = logistics || process.argv.includes("--strategic");
const fresh = process.argv.includes("--fresh");
const firstSeed = fresh ? 3001 : 1001;
const variations = {
  reference: () => true,
  noWesternDiversion: (c) => c.role !== "Reille",
  noFirstCentreOrder: (c, t) => !(c.role === "D’Erlon" && t === 25),
  noAlliedHorse: (c) => c.role !== "Uxbridge",
  noFrenchHorse: (c) => !["Kellermann", "Milhaud"].includes(c.role),
  noRenewedCentre: (c, t) => !(c.role === "D’Erlon" && t === 69),
  noPrussianOrders: (c) => c.army !== "Prussia",
  noEasternGuard: (c, t) => !(c.role === "Drouot" && t === 79),
  noLastGuard: (c, t) => !(c.role === "Drouot" && t === 91),
  noAlliedAdvance: (c, t) => !(c.side === 1 && t === 100),
};
if (!process.argv.includes("--before")) variations.fullSecondWave = () => true;
// Issue on the original turn, changing only the earliest legal execution time.
const delays = { delayPrussia30: 6, delayPrussia60: 12 };
if (strategic) for (const k of Object.keys(delays)) variations[k] = () => true;
const seeds = [...(fresh ? [] : [1, 1815]), ...Array.from({ length: 24 }, (_, k) => firstSeed + k)];
function simulate(seed, condition) {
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
    }),
    m = g.map;
  const changes = g.goals.map(() => []);
  const located = (role) => g.corps.find((c) => c.role === role);
  const men = (side) => g.team(side).reduce((n, u) => n + (u.hp * u.men) / 100, 0);
  const reached = (u, i, n = 1) => m.dist(u.i, i) <= n;
  const atCrest = (u) => m.disk(u.i, 1).some((i) => m.tiles[i].crest);
  const touch = (u) => m.ns[u.i].some((i) => g.units[g.occ[i]]?.side === 1 - u.side);
  const first = {},
    orders = new Set(),
    movers = new Set(),
    contacts = new Set(),
    history = [];
  let night,
    fallBacks = 0,
    guardFellBack = false,
    peakGuard = 0,
    advance = 0;
  const observer = Waterloo.guardTrace(m, g.corps);
  const guard = located("Drouot").ids.slice(4);
  const note = (name, ok, t) => {
    if (ok) first[name] ??= t;
  };
  while (!g.done) {
    const owners = g.goals.map((o) => o.owner),
      t = g.turn,
      before = g.units.map((u) => u.i);
    for (const side of [0, 1]) {
      g.historicalOrders(side);
      if (delays[condition])
        for (const o of [...g.plans[side]]) {
          if (g.corps[o.c].army === "Prussia") g.plan(side, { ...o, at: t + delays[condition] });
        }
      if (t === 69 && side === 1 && condition === "fullSecondWave") {
        const c = g.corps.find((c) => c.name === "IV · B");
        g.plan(1, { c: c.id, mode: "press", target: g.goals[4].i });
      }
      g.plans[side] = g.plans[side].filter((o) => variations[condition](g.corps[o.c], t));
      for (const o of g.plans[side]) {
        g.validate(side, o);
        for (const id of o.unit == null ? g.corps[o.c].ids : [o.unit]) orders.add(id);
      }
    }
    g.step();
    if (phase2) observer.observe(t, g.units, g.armies.France.brokenAt);
    const now = t * 5;
    g.goals.forEach((o, j) => {
      if (o.owner !== owners[j]) changes[j].push(t);
    });
    for (const u of g.units) {
      if (u.i < 0 || before[u.id] < 0) continue;
      if (u.i !== before[u.id]) movers.add(u.id);
      const c = g.corps[u.c];
      if (touch(u)) {
        contacts.add(u.id);
        if (c.army === "Prussia") note("prussianContact", true, t);
        if (c.role === "Reille" && reached(u, g.goals[0].i, 3)) note("westernContact", true, t);
        if (c.role === "Zieten") note("zietenContact", true, t);
      }
      if (now >= 120 && now <= 180) {
        if (c.role === "D’Erlon") note("firstCentreRidge", atCrest(u), t);
        if (c.role === "Uxbridge") note("alliedHorseInValley", m.geo.metres(u.i)[1] > -650, t);
      }
      if (now >= 270 && now <= 390 && ["Kellermann", "Milhaud"].includes(c.role))
        note("horseAtCrest", atCrest(u), t);
      if (now >= 450 && guard.includes(u.id)) {
        note("guardApproach", atCrest(u), t);
        note("guardContact", touch(u), t);
        if (u.order?.mode === "rally") guardFellBack = true;
      }
    }
    if (now >= 450)
      peakGuard = Math.max(
        peakGuard,
        guard.filter((id) => g.units[id].i >= 0 && atCrest(g.units[id])).length,
      );
    if (t === 96) night = g.units.map((u) => u.i);
    if (t % 12 === 0 || g.done)
      history.push([
        g.clock(t + 1),
        ...g.score,
        ...[0, 1].map((s) => Math.round(men(s))),
        ...g.goals.map((o) => o.owner),
      ]);
  }
  night ??= g.units.map(() => -1);
  const still = g.team(0).filter((u) => night[u.id] >= 0);
  fallBacks = still.filter((u) => m.row(u.i) - m.row(night[u.id]) >= 3).length;
  advance = g.team(1).filter((u) => night[u.id] >= 0 && m.row(u.i) - m.row(night[u.id]) >= 3).length;
  const held = !changes[0].length,
    nearSix = changes[1][0] >= 72 && changes[1][0] <= 84;
  const loose = g.winner === 1 && held && nearSix && changes[4].length >= 2;
  const easternSequence = changes[4].length >= 3 && g.goals[4].owner === 1;
  const retreat = fallBacks * 2 >= still.length && still.length > 0;
  const checks = {
    westernContact: first.westernContact <= 9,
    held,
    centre: first.firstCentreRidge != null,
    counter: first.alliedHorseInValley != null,
    horse: first.horseAtCrest != null,
    prussia: first.prussianContact >= 60 && first.prussianContact <= 66,
    nearSix,
    easternSequence,
    guardAtRidge: phase2 ? observer.trace.arrived !== null : first.guardApproach != null,
    guardCheck: phase2
      ? observer.trace.repulsed !== null
      : guardFellBack || guard.some((id) => g.units[id].hp === 0),
    retreat,
    coalition: g.winner === 1,
  };
  return {
    seed,
    condition,
    ...(phase2 ? { guard: observer.trace } : {}),
    ...(strategic
      ? {
          winner: g.winner,
          armies: Object.keys(g.armies),
          turn: g.turn,
          broken: Object.values(g.armies).map((a) => a.brokenAt),
          escaped: Object.values(g.armies).map((a) => a.escaped),
          strategic: g.result.sides.map((a) => a.score),
          secured: g.result.sides.map((a) => a.control),
          field: g.result.sides.map((a) => a.field),
          standing: g.result.sides.map((a) => a.standing),
        }
      : {}),
    checks,
    loose,
    strict: Object.values(checks).every(Boolean),
    changes,
    score: g.score,
    first,
    peakGuard,
    fallBacks,
    still: still.length,
    advance,
    ordered: orders.size,
    moved: movers.size,
    contact: contacts.size,
    remaining: [0, 1].map((s) => Math.round(men(s))),
    ...(condition === "reference" ? { history } : {}),
  };
}
assert.equal(Waterloo.phases.at(-1).turn, 109);
const rows = [];
for (const seed of seeds)
  for (const name of Object.keys(variations)) {
    if (seed < 1000 || seed === 1815) {
      if (name !== "reference") continue;
    }
    rows.push(simulate(seed, name));
  }
const refs = rows.filter(
  (r) => r.condition === "reference" && r.seed >= firstSeed && r.seed < firstSeed + 24,
);
const counts = Object.fromEntries(
  [...Object.keys(refs[0].checks), "strict", "loose"].map((k) => [
    k,
    refs.filter((r) => r.checks[k] ?? r[k]).length,
  ]),
);
const pairs = Object.fromEntries(
  Object.keys(variations).map((k) => {
    const batch = refs.map((ref) => rows.find((r) => r.seed === ref.seed && r.condition === k));
    const different = (f) =>
      batch.filter((r, j) => JSON.stringify(f(r)) !== JSON.stringify(f(refs[j]))).length;
    const mean = (f) => +(batch.reduce((sum, r, j) => sum + f(r, refs[j]), 0) / batch.length).toFixed(1);
    return [
      k,
      {
        winner: different((r) => (strategic ? r.winner : r.checks.coalition)),
        ...(strategic
          ? {
              france: batch.filter((r) => r.winner === 0).length,
              draws: batch.filter((r) => r.winner === -1).length,
              breaks: batch.filter((r) => r.broken[0] !== null).length,
              collapseFlip: different((r) => !!r.broken[0]),
              strategicScore: different((r) => r.strategic),
              rawWinnerFlip: different((r) => Math.sign(r.score[1] - r.score[0])),
            }
          : {}),
        score: different((r) => r.score),
        objectives: different((r) => r.changes),
        deltaStrength: [0, 1].map((s) => mean((r, ref) => r.remaining[s] - ref.remaining[s])),
        changeEast: batch.filter((r) => r.checks.easternSequence).length,
      },
    ];
  }),
);
console.log(
  '{"counts":' +
    JSON.stringify(counts) +
    ',"pairs":' +
    JSON.stringify(pairs) +
    ',"rows":[\n' +
    rows.map((r) => JSON.stringify(r)).join(",\n") +
    "\n]}",
);
