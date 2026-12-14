const { pool } = require("./phase5.cjs");
const fs = require("node:fs");
function grid() {
  const teams = [
    "05",
    "015",
    "15",
    "014",
    "045",
    "0156",
    "056",
    "145",
    "01",
    "135",
    "0157",
    "057",
    "035",
    "1456",
    "0457",
    "1356",
  ];
  const schedules = [
    [50, 4, 1],
    [50, 5, 2],
    [35, 4, 2],
    [40, 6, 4],
    [65, 7, 3],
    [130, 1, 0],
  ];
  return teams.flatMap((group) =>
    [6, 8, 10, 12, 15].flatMap((stop) => schedules.map((s) => [group, stop, ...s])),
  );
}
function save(name, rows) {
  const file = __dirname + "/phase5-" + name + ".json";
  fs.writeFileSync(file + ".partial", "[\n" + rows.map((r) => JSON.stringify(r)).join(",\n") + "\n]\n");
  fs.renameSync(file + ".partial", file);
}
const sequence = (first, n) => Array.from({ length: n }, (_, i) => first + i);
function rank(rows) {
  const byPlan = new Map();
  for (const row of rows) {
    const id = JSON.stringify(row.plan);
    if (!byPlan.has(id))
      byPlan.set(id, { plan: row.plan, wins: 0, draws: 0, points: 0, standing: 0, balance: 0 });
    const r = byPlan.get(id);
    r.wins += Number(row.winner === 0);
    r.draws += Number(row.winner === -1);
    r.points += row.winner === 0 ? 2 : row.winner === -1 ? 1 : 0;
    r.standing += Number(!row.broken[0]);
    r.balance += row.margin ?? (row.winner === 0 ? 10 : -10);
  }
  return [...byPlan.values()].sort(
    (a, b) =>
      b.points - a.points ||
      b.wins - a.wins ||
      b.balance - a.balance ||
      b.standing - a.standing ||
      JSON.stringify(a.plan).localeCompare(JSON.stringify(b.plan), "en"),
  );
}
// Deterministic perturbations of scheduling and group membership. Choices
// depend only on the search split. Workers never determine selection order.
function next(plans, round, seen, count) {
  let state = 7847 + round;
  const rand = (n) => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return Math.floor((state / 4294967296) * n);
  };
  const children = [];
  for (let tries = 0; children.length < count && tries < 10000; tries++) {
    let [team, stop, from, period, duty] = plans[rand(plans.length)];
    const changes = 1 + rand(3);
    for (let k = 0; k < changes; k++) {
      switch (rand(6)) {
        case 0: {
          const c = String(rand(8));
          team = team.includes(c) ? team.replace(c, "") : [...team, c].sort().join("");
          break;
        }
        case 1:
          stop += rand(7) - 3;
          break;
        case 2:
          from += rand(25) - 12;
          break;
        case 3:
          period += rand(5) - 2;
          break;
        case 4:
          duty += rand(5) - 2;
          break;
        case 5:
          period = 3 + rand(9);
          duty = period - 1 - rand(3);
          break;
      }
    }
    if (
      team.length < 2 ||
      team.length > 4 ||
      stop < 5 ||
      stop > 23 ||
      from < stop + 3 ||
      from > 77 ||
      period < 3 ||
      period > 14 ||
      duty < 1 ||
      duty >= period
    )
      continue;
    const plan = [team, stop, from, period, duty],
      id = JSON.stringify(plan);
    if (seen.has(id)) continue;
    children.push(plan);
    seen.add(id);
  }
  if (children.length !== count) throw Error("Candidate pool exhausted");
  return children;
}
async function evolve(p, pilot) {
  const first = rank(pilot)
    .filter((r) => r.points > 0)
    .map((r) => r.plan);
  const seen = new Set(first.map((a) => JSON.stringify(a)));
  const records = [];
  for (let round = 0; round < 4; round++) {
    const parents =
      round === 0
        ? first
        : rank(records)
            .slice(0, 6)
            .map((a) => a.plan);
    const batch =
      round === 0
        ? [...first, ...next(parents, round, seen, 32 - first.length)]
        : next(parents, round, seen, 32);
    const results = await p.evaluate(batch, sequence(35001, 8));
    save("round" + round, results);
    records.push(...results);
    console.log("Generation", round, rank(records).slice(0, 3));
  }
  const finalists = rank(records)
    .slice(0, 8)
    .map((a) => a.plan);
  const validation = await p.evaluate(finalists, sequence(36001, 24));
  save("validation", validation);
  const best = rank(validation)[0].plan;
  console.log("Validation", rank(validation));
  return best;
}
async function main() {
  const p = pool(5, __dirname + "/results/phase5");
  try {
    const pilot = await p.evaluate(grid(), [1815]);
    save("pilot", pilot);
    await evolve(p, pilot);
  } finally {
    await p.close();
  }
}
if (require.main === module)
  main().catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { grid, save, rank, sequence, next, evolve };
