// Choose the schedule only on validation seeds. Do not use test scores for selection.
const { pool } = require("./phase5.cjs");
const { save, sequence, rank } = require("./phase5-search.cjs");
const assert = require("node:assert/strict");
const { discovery, alternatives } = require("../../docs/grand/cycle-presets.js");
async function main() {
  const best = rank(require("./phase5-validation.json"))[0].plan;
  const plans = alternatives(best);
  assert.deepEqual(best, require("../../docs/grand/cycle-finalist.js"));
  console.log("Frozen policies", plans);
  const p = pool(5, __dirname + "/results/phase5");
  try {
    const data = await p.evaluate(Object.values(plans), sequence(41001, 64));
    save("test", data);
    console.table(rank(data));
  } finally {
    await p.close();
  }
}
if (require.main === module)
  main().catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { alternatives, discovery };
