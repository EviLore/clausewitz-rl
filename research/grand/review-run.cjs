// One candidate matrix per opponent and opening. All continuations use the
// original game RNG. Keep whole opening seeds together through every split.
const { Worker, isMainThread, workerData, parentPort } = require("node:worker_threads");
const { parseArgs, isDeepStrictEqual } = require("node:util");
const fs = require("node:fs");
const { createHash } = require("node:crypto");

const mixed = (early, late) => [
  ["staff", 1],
  ["rear", early],
  ["east", early],
  ["rear", late],
  ["east", late],
];
const familiar = mixed(13, 29);
// Two independent fits. Both must be evaluated on the same untouched rows.
const PANELS = {
  fit: [142001, 32, familiar],
  replicate: [143001, 32, familiar],
  check: [144001, 64, familiar],
  shifted: [145001, 32, mixed(25, 37)],
  reactive: [
    146001,
    32,
    [
      ["reinforce", 1],
      ["screen", 1],
    ],
  ],
};

function design() {
  const jobs = [];
  for (const [split, [first, count, variants]] of Object.entries(PANELS))
    for (let seed = first; seed < first + count; seed++)
      for (const [opponent, switchTurn] of variants)
        jobs.push({ split, seed, opponent, switchTurn, futureSeed: seed });
  return jobs;
}

function sources() {
  const files = [
    "./review-run.cjs",
    "./review-game.cjs",
    "./adaptive.cjs",
    "./continuations.cjs",
    ...["engine", "atlas", "cohesion", "logistics", "waterloo", "cycles", "cycle-followup"].map(
      (name) => "../../docs/grand/" + name + ".js",
    ),
  ];
  return Object.fromEntries(
    files.map((file) => [
      file,
      createHash("sha256")
        .update(fs.readFileSync(require.resolve(file)))
        .digest("hex"),
    ]),
  );
}

async function collect(jobs, concurrency, progress = () => {}) {
  if (!Number.isInteger(concurrency) || concurrency < 1 || concurrency > 16)
    throw Error("Use 1 to 16 workers");
  const workers = [],
    rows = new Array(jobs.length);
  let done = 0;
  try {
    const batches = Array.from({ length: Math.min(jobs.length, concurrency) }, () => []);
    jobs.forEach((job, i) => batches[i % batches.length].push({ job, i }));
    await Promise.all(
      batches.map(
        (batch) =>
          new Promise((resolve, reject) => {
            const w = new Worker(__filename, { workerData: batch });
            workers.push(w);
            w.on("message", ({ i, row }) => {
              rows[i] = row;
              progress(++done, jobs.length);
            });
            w.on("error", reject);
            w.on("exit", (code) =>
              code ? reject(Error("Simulation worker exited with code " + code)) : resolve(),
            );
          }),
      ),
    );
    if (done !== jobs.length) throw Error("Incomplete worker results");
    return rows;
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
}

async function main() {
  const { values } = parseArgs({
    options: {
      out: { type: "string" },
      workers: { type: "string", default: "4" },
      help: { type: "boolean" },
    },
  });
  if (values.help || !values.out) {
    console.log("node research/grand/review-run.cjs --out FILE [--workers 4]");
    if (!values.help) process.exitCode = 1;
    return;
  }
  if (fs.existsSync(values.out)) throw Error("Output already exists. Choose a fresh file.");
  const before = sources();
  const rows = await collect(design(), Number(values.workers), (n, total) => {
    if (n % 48 === 0 || n === total) console.error("Positions", n, "/", total);
  });
  if (!isDeepStrictEqual(before, sources())) throw Error("Simulation sources changed during collection");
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
if (require.main === module) {
  if (isMainThread)
    main().catch((e) => {
      console.error(e);
      process.exitCode = 1;
    });
  else {
    const { playAll } = require("./review-game.cjs");
    for (const {
      i,
      job: { split, ...args },
    } of workerData)
      parentPort.postMessage({ i, row: { split, ...playAll(args) } });
  }
}
module.exports = { design, sources, collect, PANELS };
