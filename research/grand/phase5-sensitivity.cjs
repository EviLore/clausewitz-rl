const { pool } = require("./phase5.cjs");
const { save, sequence } = require("./phase5-search.cjs");
const best = require("../../docs/grand/cycle-finalist.js");
function perturbations() {
  const plans = { selected: best };
  for (const [i, key] of ["group", "rest", "restart", "period", "press"].entries()) {
    if (!i) continue;
    for (const offset of [-1, 1]) {
      const plan = [...best];
      plan[i] += offset;
      plans[key + (offset === 1 ? "+1" : "-1")] = plan;
    }
  }
  return plans;
}
async function main() {
  const p = pool(5, __dirname + "/results/phase5");
  try {
    save("sensitivity", await p.evaluate(Object.values(perturbations()), sequence(42001, 32)));
  } finally {
    await p.close();
  }
}
if (require.main === module)
  main().catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { perturbations };
