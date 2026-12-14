// Offline alternative verdicts. All rules preserve the game's collapse override.
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { goals, map } = new Campaign();
const values = goals.map((o) => o.value);
const weight = (mask) => values.reduce((n, v, j) => n + ((mask >> j) & 1 ? v : 0), 0);
const better = (a, b) => (a === b ? -1 : Number(b > a));
function score(row, history) {
  const [a, b] = row.sides;
  const compare = ([x, y]) => better(x, y);
  const end = [a.control, b.control];
  const metric = (f) => [0, 1].map((side) => f(history.map((m) => m[side])));
  const sum = (ms) => ms.reduce((n, m) => n + weight(m), 0);
  const recent = (n) => metric((ms) => sum(ms.slice(-n)));
  const qualified = (n, k) =>
    metric((ms) =>
      values.reduce((total, v, j) => {
        const bit = 1 << j;
        return total + (ms.at(-1) & bit && ms.slice(-n).filter((m) => m & bit).length >= k ? v : 0);
      }, 0),
    );
  const confirmed = qualified(6, 4);
  const tied = (p, q) => (p[0] === p[1] ? compare(q) : compare(p));
  const gate = (p, v) => (p[0] && p[1] ? v : compare(p));
  const candidates = {
    current: row.winner,
    flags: compare(row.raw),
    secured: compare(end),
    minimum: gate(end, row.winner),
    priority: gate(end, tied(end, [a.field, b.field])),
    day: compare(recent(history.length)),
    phases: compare(metric((ms) => sum(ms.filter((_, i) => (i + 1) % 36 === 0)))),
    hour: compare(recent(12)),
    duration: gate(end, tied(end, recent(6))),
    three: compare(qualified(6, 3)),
    four: compare(confirmed),
    five: compare(qualified(6, 5)),
    six: compare(qualified(6, 6)),
    confirmedField: gate(confirmed, tied(confirmed, [a.field, b.field])),
    confirmed: gate(confirmed, tied(confirmed, recent(6))),
    sustained: gate(qualified(12, 8), tied(qualified(12, 8), recent(12))),
  };
  if (!a.standing || !b.standing) {
    assert.equal(row.winner, a.standing === b.standing ? -1 : Number(b.standing));
    for (const k of Object.keys(candidates)) candidates[k] = row.winner;
  }
  return candidates;
}
function loadGames(opponent) {
  const traces = require("./scoring-" + opponent + ".json"),
    records = require("./logistics-recovery-" + opponent + ".json");
  assert.equal(records.length, traces.length);
  return records.map((r, i) => {
    const t = traces[i];
    assert.deepEqual([r.seed, r.policy, r.opponent], [t.seed, t.policy, opponent]);
    const history = t.runs.flatMap(([turns, a, b]) => {
      assert.equal(a & b, 0);
      return Array(turns).fill([a, b]);
    });
    assert.ok(history.length > 0 && history.length <= map.spec.limit);
    if (r.sides.every((s) => s.standing)) assert.equal(history.length, map.spec.limit);
    assert.deepEqual(
      history.at(-1).map(weight),
      r.sides.map((s) => s.control),
    );
    return { ...r, history, winners: score(r, history) };
  });
}
function summarize(games) {
  const live = games.filter((r) => r.sides.every((s) => s.standing));
  const rules = {};
  const before = new Map(
    live.map((r) => {
      // Freeze strength, organization and policy. Replace turn 108 secure control
      // with turn 107. Whole-point objective changes preserve score rounding.
      const h = r.history.slice(0, -1);
      h.push(h.at(-1));
      const sides = r.sides.map((s, j) => {
        const control = weight(h.at(-1)[j]);
        return { ...s, control, score: Math.round(10 * s.score) + 10 * (control - s.control) };
      });
      return [r, score({ ...r, sides, winner: better(sides[0].score, sides[1].score) }, h)];
    }),
  );
  for (const rule of Object.keys(games[0].winners)) {
    const winner = (r) => r.winners[rule],
      count = (f) => live.filter(f).length;
    rules[rule] = {
      changed: count((r) => winner(r) !== r.winner),
      reversed: count((r) => winner(r) >= 0 && r.winner >= 0 && winner(r) !== r.winner),
      draws: count((r) => winner(r) === -1),
      france: count((r) => winner(r) === 0),
      noGround: count((r) => winner(r) !== -1 && !r.sides[winner(r)].control),
      behind: count(
        (r) => winner(r) !== -1 && r.sides[winner(r)].control < r.sides[1 - winner(r)].control,
      ),
      ...(rule === "flags" ? {} : { lastTurn: count((r) => before.get(r)[rule] !== winner(r)) }),
    };
  }
  return {
    games: games.length,
    bothStanding: live.length,
    neitherSecured: live.filter((r) => r.sides.every((s) => !s.control)).length,
    rules,
  };
}
if (require.main === module) {
  const all = ["staff", "protect", "recover", "historical"].flatMap(loadGames);
  const paired = all.filter((r) => ["protect", "recover"].includes(r.policy));
  const matchups = {};
  for (const r of paired) {
    const key = r.policy + " vs " + r.opponent;
    const table = (matchups[key] ??= {});
    for (const [rule, winner] of Object.entries(r.winners)) {
      const stats = (table[rule] ??= { france: 0, coalition: 0, draws: 0 });
      stats[["france", "coalition", "draws"][winner === -1 ? 2 : winner]]++;
    }
  }
  console.log(JSON.stringify({ balanced: summarize(paired), all: summarize(all), matchups }, null, 2));
}
module.exports = { score, loadGames, summarize };
