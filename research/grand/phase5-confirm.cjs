// Final comparison. Fixed before running, independent of previous seed ranges.
const { createHash } = require("node:crypto");
const { pool } = require("./phase5.cjs");
const { save } = require("./phase5-search.cjs");
const original = require("../../docs/grand/cycle-finalist.js");
const { challenger } = require("../../docs/grand/cycle-followup.js");
function confirmationSeeds() {
  const ids = new Set();
  for (let i = 0; ids.size < 128; i++) {
    const id = createHash("sha256")
      .update("clausewitz-ii-confirm-v1/" + i)
      .digest()
      .readUInt32BE();
    if (id >= 1000000) ids.add(id);
  }
  return [...ids];
}
const policies = { staff: ["staff", original, challenger], late: [original, challenger] };
async function main() {
  const p = pool(5, __dirname + "/results/phase5");
  try {
    for (const [o, plans] of Object.entries(policies))
      save("confirm-" + o, await p.evaluate(plans, confirmationSeeds(), o));
  } finally {
    await p.close();
  }
}
if (require.main === module)
  main().catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { policies, confirmationSeeds };
