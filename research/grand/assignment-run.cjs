// Hash the seed and future independently. Every opponent and schedule for
// one opening uses the same continuation RNG from the turn-29 decision.
const fs = require("node:fs");
const { parseArgs, isDeepStrictEqual } = require("node:util");
const { Worker, workerData, isMainThread, parentPort } = require("node:worker_threads");
const { createHash } = require("node:crypto");
const { simulate } = require("./assignment-game.cjs");
const { continuationSeed } = require("./continuations.cjs");
const { sources } = require("./review-run.cjs");

const familiar = ["staff", "rear", "east"];
const PANELS = {
  screen: [4, 1, 29, familiar],
  fit: [16, 1, 29, familiar],
  replicate: [16, 1, 29, familiar],
  check: [48, 2, 29, familiar],
  shifted: [24, 1, 33, familiar],
  reactive: [24, 1, 29, ["reinforce", "screen"]],
};
const STAGES = {
  screen: ["screen"],
  train: ["fit", "replicate"],
  test: ["check", "shifted", "reactive"],
};
function design(stage) {
  if (!Object.hasOwn(STAGES, stage)) throw Error("Unknown stage");
  const used = new Set(),
    jobs = [];
  function unique(s) {
    if (used.has(s)) throw Error("Seed collision");
    used.add(s);
    return s;
  }
  for (const [split, [n, draws, t, opponents]] of Object.entries(PANELS)) {
    for (let i = 0; i < n; i++) {
      const seed = unique(continuationSeed(i, 0, "assignment-v1/" + split + "/opening"));
      for (let draw = 0; draw < draws; draw++) {
        const futureSeed = unique(continuationSeed(seed, draw, "assignment-v1/" + split + "/future"));
        if (STAGES[stage].includes(split))
          for (const opponent of opponents)
            jobs.push({ split, seed, draw, futureSeed, opponent, switchTurn: t });
      }
    }
  }
  return jobs;
}

function fingerprints(stage) {
  const { ["./review-run.cjs"]: omit, ...result } = sources();
  const files = ["./assignment-game.cjs", "./assignment-run.cjs"];
  if (stage === "test")
    files.push(
      "./assignment-select.cjs",
      "./assignment-screen.cjs",
      "./assignment-policy.cjs",
      "./review-policy.cjs",
    );
  for (const file of files)
    result[file] = createHash("sha256")
      .update(fs.readFileSync(require.resolve(file)))
      .digest("hex");
  return result;
}
async function collect(jobs, n, models, progress = () => {}) {
  if (!Number.isInteger(n) || n < 1 || n > 16) throw Error("Use 1 to 16 workers");
  const workers = [],
    rows = new Array(jobs.length);
  let done = 0,
    next = 0;
  try {
    await Promise.all(
      Array.from(
        { length: Math.min(n, jobs.length) },
        () =>
          new Promise((resolve, reject) => {
            const worker = new Worker(__filename, { workerData: { models } });
            workers.push(worker);
            function send() {
              if (next < jobs.length) {
                const i = next++;
                worker.postMessage({ i, job: jobs[i] });
              } else worker.postMessage(null);
            }
            worker.on("message", ({ i, row }) => {
              rows[i] = row;
              progress(++done, jobs.length);
              send();
            });
            worker.on("error", reject);
            worker.on("exit", (code) =>
              code ? reject(Error("Worker stopped with code " + code)) : resolve(),
            );
            send();
          }),
      ),
    );
    if (done !== rows.length) throw Error("Missing jobs");
    return rows;
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
}

async function main() {
  const {
    values: { stage, workers, out, train },
  } = parseArgs({
    options: {
      stage: { type: "string" },
      workers: { type: "string", default: "6" },
      out: { type: "string" },
      train: { type: "string" },
    },
  });
  if (!out || fs.existsSync(out)) throw Error("Supply a fresh --out FILE");
  if (Boolean(train) !== (stage === "test")) throw Error("Use --train FILE only for the test stage");
  const jobs = design(stage),
    before = fingerprints(stage);
  const models = train
    ? require("./assignment-select.cjs").train(JSON.parse(fs.readFileSync(train, "utf8")))
    : undefined;
  const rows = await collect(jobs, Number(workers), models, (n, total) => {
    if (n % 12 === 0 || n === total) console.error("Positions", n, "/", total);
  });
  if (!isDeepStrictEqual(before, fingerprints(stage))) throw Error("Simulation sources changed");
  fs.writeFileSync(
    out,
    JSON.stringify({ stage, sources: before, models }).slice(0, -1) +
      ',"rows":[\n' +
      rows.map((r) => JSON.stringify(r)).join(",\n") +
      "\n]}\n",
    { flag: "wx" },
  );
}
// The selector validates its training archive against this same design.
// Expose it before the test-stage CLI (or a worker) loads the selector.
module.exports = { PANELS, STAGES, design, collect, fingerprints };
if (require.main === module) {
  if (isMainThread)
    main().catch((e) => {
      console.error(e);
      process.exitCode = 1;
    });
  else {
    const args = workerData.models ? require("./assignment-select.cjs").requests(workerData.models) : [];
    parentPort.on("message", (data) => {
      if (!data) return parentPort.close();
      const { i, job } = data;
      parentPort.postMessage({ i, row: simulate(job, ...args) });
    });
  }
}
