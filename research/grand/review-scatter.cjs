// Supplementary check on widely separated initial RNG states, keeping the
// five opponents per seed and every learner from the original design.
const fs = require("node:fs");
const { createHash } = require("node:crypto");
const { parseArgs, isDeepStrictEqual } = require("node:util");
const { design, collect, sources } = require("./review-run.cjs");
const { continuationSeed } = require("./continuations.cjs");

function scatteredJobs() {
  const seeds = new Map();
  const jobs = design()
    .filter((job) => job.split === "check")
    .map((job) => {
      if (!seeds.has(job.seed)) seeds.set(job.seed, continuationSeed(job.seed, 0, "review-scatter-v1"));
      const seed = seeds.get(job.seed);
      return { ...job, split: "scattered", seed, futureSeed: seed };
    });
  if (new Set(seeds.values()).size !== seeds.size) throw Error("Repeated dispersed seed");
  return jobs;
}

function fingerprints() {
  return {
    ...sources(),
    "./review-scatter.cjs": createHash("sha256").update(fs.readFileSync(__filename)).digest("hex"),
  };
}

async function main() {
  const { values } = parseArgs({
    options: { out: { type: "string" }, workers: { type: "string", default: "4" } },
  });
  if (!values.out || fs.existsSync(values.out)) throw Error("Supply a fresh --out FILE");
  const before = fingerprints();
  const rows = await collect(scatteredJobs(), Number(values.workers), (n, total) => {
    if (n % 40 === 0) console.error("Positions", n, "/", total);
  });
  if (!isDeepStrictEqual(before, fingerprints()))
    throw Error("Simulation sources changed during collection");
  fs.writeFileSync(
    values.out,
    '{"sources":' +
      JSON.stringify(before) +
      ',"rows":[\n' +
      rows.map((r) => JSON.stringify(r)).join(",\n") +
      "\n]}\n",
    { flag: "wx" },
  );
}

if (require.main === module)
  main().catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
module.exports = { scatteredJobs, fingerprints };
