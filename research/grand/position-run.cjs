const fs = require("node:fs");
const { Worker, isMainThread, workerData, parentPort } = require("node:worker_threads");
const { createHash } = require("node:crypto");
const { isDeepStrictEqual, parseArgs } = require("node:util");
const { continuationSeed } = require("./continuations.cjs");
const { FAMILIAR, NOVEL, DATES, simulate } = require("./position-game.cjs");
const prior = require("./pair-run.cjs");

function jobs() {
  const seeds = new Set(prior.jobs().flatMap((r) => [r.seed, r.futureSeed]));
  function fresh(s) {
    if (seeds.has(s)) throw Error("Seed collision");
    seeds.add(s);
    return s;
  }
  const list = [];
  for (let i = 0; i < 96; i++) {
    const seed = fresh(continuationSeed(i, 0, "position-v1/opening"));
    for (let draw = 0; draw < 2; draw++) {
      const futureSeed = fresh(continuationSeed(seed, draw, "position-v1/future"));
      const base = { seed, draw, futureSeed };
      list.push({ ...base, opponent: "staff", switchTurn: 29 });
      for (const switchTurn of DATES)
        for (const opponent of [...FAMILIAR.slice(1), ...NOVEL])
          list.push({ ...base, opponent, switchTurn });
    }
  }
  return list;
}

function sources() {
  const files = prior.sources();
  for (const name of ["./position-game.cjs", "./position-run.cjs"])
    files[name] = createHash("sha256")
      .update(fs.readFileSync(require.resolve(name)))
      .digest("hex");
  return files;
}

async function collect(list, n, progress = () => {}) {
  if (!Number.isInteger(n) || n < 1 || n > 16) throw Error("Use 1 to 16 workers");
  const batches = Array.from({ length: Math.min(n, list.length) }, () => []);
  list.forEach((job, i) => batches[i % batches.length].push({ i, job }));
  const workers = [],
    rows = new Array(list.length);
  let done = 0;
  try {
    await Promise.all(
      batches.map(
        (batch) =>
          new Promise((resolve, reject) => {
            const w = new Worker(__filename, { workerData: batch });
            workers.push(w);
            w.on("message", ({ i, row }) => {
              rows[i] = row;
              progress(++done, list.length);
            });
            w.on("error", reject);
            w.on("exit", (code) =>
              code ? reject(Error("Worker exited with code " + code)) : resolve(),
            );
          }),
      ),
    );
    if (done !== list.length) throw Error("Incomplete positions");
    return rows;
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
}
async function main() {
  const {
    values: { out, workers },
  } = parseArgs({ options: { out: { type: "string" }, workers: { type: "string", default: "6" } } });
  if (!out || fs.existsSync(out)) throw Error("Use a fresh --out FILE");
  const before = sources();
  const rows = await collect(jobs(), Number(workers), (n, total) => {
    if (n % 96 === 0 || n === total) console.error("Positions", n, "/", total);
  });
  if (!isDeepStrictEqual(before, sources())) throw Error("Simulation sources changed");
  fs.writeFileSync(
    out,
    '{"sources":' +
      JSON.stringify(before) +
      ',"rows":[\n' +
      rows.map((r) => JSON.stringify(r)).join(",\n") +
      "\n]}\n",
    { flag: "wx" },
  );
}
module.exports = { jobs, sources, collect };
if (require.main === module) {
  if (isMainThread)
    main().catch((e) => {
      console.error(e);
      process.exitCode = 1;
    });
  else for (const { i, job } of workerData) parentPort.postMessage({ i, row: simulate(job) });
}
