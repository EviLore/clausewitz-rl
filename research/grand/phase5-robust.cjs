// Select for the worse of two opponent starts. Do not condition the agent
// on which opponent it is playing. No opponent information enters the plan.
const { pool } = require("./phase5.cjs");
const { save, sequence, rank } = require("./phase5-search.cjs");
const best = require("../../docs/grand/cycle-finalist.js");
const types = ["staff", "late"];
function localGrid() {
  const plans = [];
  for (const wait of [0, 1])
    for (const rest of [8, 9, 10, 11, 12])
      for (const from of [26, 28, 30]) {
        const plan = [best[0], rest, from, best[3], best[4]];
        if (wait) plan.push(0, false, { wait });
        plans.push(plan);
      }
  return plans;
}
function robust(rows) {
  const ranks = types.map((o) => rank(rows.filter((r) => (r.opponent ?? "staff") === o)));
  const all = rank(rows).map((r) => {
    const scores = ranks.map(
      (group) => group.find((a) => JSON.stringify(a.plan) === JSON.stringify(r.plan)).points,
    );
    return { ...r, scores, worst: Math.min(...scores) };
  });
  return all.sort((a, b) => b.worst - a.worst);
}
async function main() {
  const p = pool(5, __dirname + "/results/phase5");
  try {
    async function batch(name, plans, start, n) {
      const rows = [];
      for (const opponent of types)
        rows.push(...(await p.evaluate(plans, sequence(start, n), opponent)));
      save("robust-" + name, rows);
      const ranking = robust(rows);
      console.log(name, ranking.slice(0, 3));
      return ranking.map((r) => r.plan);
    }
    const top = await batch("search", localGrid(), 47001, 8);
    const finalists = await batch("validation", top.slice(0, 5), 48001, 16);
    // Always compare the strongest distinct challenger with the original.
    const challenger = finalists.find((p) => JSON.stringify(p) !== JSON.stringify(best));
    await batch("test", [best, challenger], 49001, 48);
  } finally {
    await p.close();
  }
}
if (require.main === module)
  main().catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { types, localGrid, robust };
