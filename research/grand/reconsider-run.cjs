const { createHash } = require("node:crypto");
const fs = require("node:fs");
const { ALL, STRESS } = require("./pressure-game.cjs");
const pressure = require("./pressure-run.cjs");

function variants(from, until) {
  return {
    ["full" + from]: { from, until: null, corps: ALL },
    ["temporary" + from]: { from, until, corps: ALL },
    ["small" + from]: { from, until: null, corps: [3, 4] },
  };
}
const checks = {
  ...STRESS,
  three: { from: 43, until: null, corps: [3, 4, 5] },
  ...variants(41, 52),
  ...variants(45, 56),
};
const groups = {
  main: Object.keys(STRESS),
  strength: ["ridge", "full", "temporary", "three"],
  shifted: ["ridge", "full41", "temporary41", "small41"],
  simultaneous: ["ridge", "full45", "temporary45", "small45"],
};
const train = { n: 48, draws: 1, plans: STRESS, includeFarm38: false };
const panels = {
  fit: train,
  replicate: train,
  check: { n: 64, draws: 2, plans: checks, includeFarm38: false },
};
function jobs() {
  const used = pressure.previousStreams();
  for (const j of pressure.jobs()) used.add(j.seed).add(j.futureSeed);
  return pressure.makeJobs("reconsider-v1", panels, used);
}
function sources() {
  const out = pressure.sources();
  for (const name of ["./reconsider-run.cjs", "./pressure-policy.cjs", "./review-policy.cjs"])
    out[name] = createHash("sha256")
      .update(fs.readFileSync(require.resolve(name)))
      .digest("hex");
  return out;
}
if (require.main === module)
  pressure.run(jobs(), panels, sources).catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { panels, groups, jobs, sources };
