// The unit assigned to a worker is an entire opening and future draw.
const fs = require("node:fs");
const { parseArgs } = require("node:util");
const { createHash } = require("node:crypto");
const assert = require("node:assert/strict");
const { Worker, isMainThread, parentPort, workerData } = require("node:worker_threads");
const { continuationSeed } = require("./continuations.cjs");
const { STRESS, simulate } = require("./pressure-game.cjs");
const reversal = require("./reversal-run.cjs");

function previousStreams() {
  const window = require("./window-run.cjs");
  const prior = [
    ...require("./adaptive-run.cjs").design(require("./adaptive-v1.json").config),
    ...require("./review-scatter.cjs").scatteredJobs(),
    ...window.jobs([window.SCREEN, ...require("./window-panels.json")]),
    ...["screen", "train", "test"].flatMap((s) => require("./assignment-run.cjs").design(s)),
    ...require("./pair-run.cjs").jobs(),
    ...require("./position-run.cjs").jobs(),
    ...require("./credit-live.cjs")
      .jobs()
      .flatMap((p) => p.batches.flat()),
    ...reversal.jobs(),
    ...reversal.jobs(true),
  ];
  return new Set(prior.flatMap((r) => [r.seed, ...(r.futureSeeds || [r.futureSeed])]));
}
function makeJobs(namespace, panels, used = previousStreams()) {
  const list = [];
  function fresh(s) {
    assert(!used.has(s), "Seed collision");
    used.add(s);
    return s;
  }
  for (const [split, { n, draws }] of Object.entries(panels)) {
    for (let i = 0; i < n; i++) {
      const seed = fresh(continuationSeed(i, 0, namespace + "/" + split + "/opening"));
      for (let draw = 0; draw < draws; draw++) {
        const futureSeed = fresh(continuationSeed(seed, draw, namespace + "/" + split + "/future"));
        list.push({ split, seed, draw, futureSeed });
      }
    }
  }
  return list;
}
const panels = { stress: { n: 96, draws: 2, plans: STRESS, includeFarm38: true } };
function jobs() {
  return makeJobs("pressure-v1", panels);
}
function sources() {
  const out = reversal.sources();
  for (const name of ["./window-game.cjs", "./pressure-game.cjs", "./pressure-run.cjs"])
    out[name] = createHash("sha256")
      .update(fs.readFileSync(require.resolve(name)))
      .digest("hex");
  return out;
}
async function collect(list, design, n, progress = () => {}) {
  if (!Number.isInteger(n) || n < 1 || n > 16) throw Error("Use 1 to 16 workers");
  const pool = [],
    rows = [];
  let done = 0;
  try {
    await Promise.all(
      Array.from(
        { length: Math.min(n, list.length) },
        (_, id) =>
          new Promise((resolve, reject) => {
            const batch = list.map((job, i) => ({ job, i })).filter((r) => r.i % n === id);
            const w = new Worker(__filename, { workerData: { batch, design } });
            pool.push(w);
            w.on("message", ({ i, row }) => {
              rows[i] = row;
              progress(++done, list.length);
            });
            w.on("error", reject);
            w.on("exit", (code) =>
              code ? reject(Error("Worker failed with code " + code)) : resolve(),
            );
          }),
      ),
    );
  } finally {
    await Promise.all(pool.map((w) => w.terminate()));
  }
  assert.equal(done, list.length);
  return rows;
}
async function run(list, design, fingerprints) {
  const {
    values: { out, workers },
  } = parseArgs({ options: { out: { type: "string" }, workers: { type: "string", default: "6" } } });
  if (!out || fs.existsSync(out)) throw Error("Use a fresh --out FILE");
  const before = fingerprints();
  const rows = await collect(list, design, Number(workers), (i, n) => {
    if (i % 24 === 0 || i === n) console.error("Draws", i, "/", n);
  });
  assert.deepEqual(fingerprints(), before);
  fs.writeFileSync(
    out,
    JSON.stringify({ sources: before, panels: design }).slice(0, -1) +
      ',"rows":[\n' +
      rows.map((r) => JSON.stringify(r)).join(",\n") +
      "\n]}\n",
    { flag: "wx" },
  );
}
module.exports = { previousStreams, makeJobs, panels, jobs, sources, collect, run };
if (require.main === module) {
  if (isMainThread)
    run(jobs(), panels, sources).catch((e) => {
      console.error(e);
      process.exitCode = 1;
    });
  else
    for (const { job, i } of workerData.batch) {
      const { plans, includeFarm38 } = workerData.design[job.split];
      parentPort.postMessage({ i, row: simulate(job, plans, includeFarm38) });
    }
}
