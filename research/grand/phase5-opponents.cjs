// No new selection. Measure transfer to opponents with different review times.
const { pool } = require("./phase5.cjs");
const { save, sequence } = require("./phase5-search.cjs");
const best = require("../../docs/grand/cycle-finalist.js");
const opponents = ["staff", "late", "alternate", "historical"];
async function main() {
  const p = pool(5, __dirname + "/results/phase5");
  try {
    for (const opponent of opponents)
      save("opponent-" + opponent, await p.evaluate([best, "staff"], sequence(46001, 32), opponent));
  } finally {
    await p.close();
  }
}
if (require.main === module)
  main().catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { opponents };
