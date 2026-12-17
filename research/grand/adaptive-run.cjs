// One job per opening and opponent. Workers never choose plans or fit the selector.
const { Worker, isMainThread, parentPort } = require("node:worker_threads");
const fs = require("node:fs");
const { createHash } = require("node:crypto");
const { parseArgs } = require("node:util");
const { continuationSeed } = require("./continuations.cjs");

const {
  PLAN_IDS: PLANS,
  OPPONENT_IDS: OPPONENTS,
  HELDOUT_OPPONENT_IDS: TRANSFER,
  playAll,
} = require("./adaptive.cjs");
// Timing sensitivity uses natural, unmodified game randomness and the same
// openings for every switch time. At turn 29 the change cannot yet be observed.
const SWITCH_TURNS = [9, 17, 25, 29];
const TIMING_OPPONENTS = ["staff", "pivot_rear", "pivot_east"];
const STARTS = { fit: 132001, check: 134001, transfer: 136001 };

function bounded(value, name, max, min = 1) {
  if (!Number.isInteger(value) || value < min || value > max)
    throw Error(name + " must be an integer in [" + min + ", " + max + "]");
}

function design({ fit = 24, check = 48, transfer = 0, timing = 0, draws = 2 } = {}) {
  bounded(fit, "fit", 1000, 2);
  bounded(check, "check", 1000, 2);
  bounded(transfer, "transfer", 1000, 0);
  bounded(timing, "timing", 1000, 0);
  bounded(draws, "draws", 16, 2);
  const splits = { fit, check, transfer };
  const jobs = [];
  const used = new Set();
  for (const [split, count] of Object.entries(splits)) {
    const opponents = split === "transfer" ? TRANSFER : OPPONENTS;
    for (let i = 0; i < count; i++) {
      const seed = STARTS[split] + i;
      const futureSeeds = Array.from({ length: draws }, (_, j) => continuationSeed(seed, j));
      for (const s of futureSeeds) {
        if (used.has(s)) throw Error("Future seed collision");
        used.add(s);
      }
      for (const opponent of opponents) jobs.push({ split, seed, opponent, plans: PLANS, futureSeeds });
    }
  }
  for (const switchTurn of SWITCH_TURNS) {
    for (let i = 0; i < timing; i++) {
      const seed = 138001 + i;
      for (const opponent of TIMING_OPPONENTS)
        jobs.push({
          split: "switch_" + switchTurn,
          seed,
          opponent,
          plans: PLANS,
          futureSeeds: [seed],
          switchTurn,
        });
    }
  }
  return jobs;
}

function fingerprints() {
  const sources = [
    "./adaptive-run.cjs",
    "./adaptive.cjs",
    "./continuations.cjs",
    ...["engine", "atlas", "cohesion", "logistics", "waterloo", "cycles", "cycle-followup"].map(
      (name) => "../../docs/grand/" + name + ".js",
    ),
  ];
  return Object.fromEntries(
    sources.map((file) => [
      file,
      createHash("sha256")
        .update(fs.readFileSync(require.resolve(file)))
        .digest("hex"),
    ]),
  );
}

async function collect(jobs, concurrency, onProgress = () => {}) {
  bounded(concurrency, "workers", 32);
  const results = new Array(jobs.length);
  const workers = [];
  let next = 0,
    done = 0;
  try {
    await Promise.all(
      Array.from(
        { length: Math.min(concurrency, jobs.length) },
        () =>
          new Promise((resolve, reject) => {
            const worker = new Worker(__filename);
            workers.push(worker);
            let index;
            function send() {
              if (next === jobs.length) return resolve();
              index = next++;
              worker.postMessage(jobs[index]);
            }
            worker.on("error", reject);
            worker.on("exit", (code) => reject(Error("Worker stopped early with code " + code)));
            worker.on("message", (rows) => {
              results[index] = rows;
              onProgress(++done, jobs.length);
              send();
            });
            send();
          }),
      ),
    );
    return results;
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
}

async function main() {
  const { values } = parseArgs({
    options: {
      fit: { type: "string", default: "24" },
      check: { type: "string", default: "48" },
      transfer: { type: "string", default: "0" },
      timing: { type: "string", default: "0" },
      draws: { type: "string", default: "2" },
      workers: { type: "string", default: "4" },
      out: { type: "string" },
      help: { type: "boolean" },
    },
  });
  if (values.help || !values.out) {
    console.log(
      "node research/grand/adaptive-run.cjs --out FILE [--fit 24 --check 48 --transfer 0 --timing 0 --draws 2 --workers 4]",
    );
    if (!values.help) process.exitCode = 1;
    return;
  }
  if (fs.existsSync(values.out)) throw Error("Output exists. Choose a fresh file.");
  const config = Object.fromEntries(
    ["fit", "check", "transfer", "timing", "draws"].map((k) => [k, Number(values[k])]),
  );
  const jobs = design(config);
  const sources = fingerprints();
  const runs = await collect(jobs, Number(values.workers), (done, n) => {
    if (done % 24 === 0 || done === n) console.error("Openings", done, "/", n);
  });
  if (JSON.stringify(sources) !== JSON.stringify(fingerprints()))
    throw Error("Simulation sources changed during run");
  // Preserve every outcome. One feature vector per prefix avoids copying observations
  // for each candidate and prevents downstream code from fitting on terminal state.
  const archive = { config, sources, openings: runs };
  const lines = archive.openings.map((row) => JSON.stringify(row));
  const encoded =
    '{"config":' +
    JSON.stringify(config) +
    ',"sources":' +
    JSON.stringify(sources) +
    ',"openings":[\n' +
    lines.join(",\n") +
    "\n]}\n";
  fs.writeFileSync(values.out, encoded, { flag: "wx" });
}

if (!isMainThread && require.main === module) {
  const { isDeepStrictEqual } = require("node:util");
  parentPort.on("message", ({ split, ...job }) => {
    const rows = playAll(job);
    const { features, turn } = rows[0];
    if (!rows.every((r) => r.turn === turn && isDeepStrictEqual(r.features, features)))
      throw Error("Candidate-dependent opening");
    const outcomes = rows.map(({ features, turn, ...record }) => record);
    parentPort.postMessage({ split, turn, features, outcomes });
  });
} else if (require.main === module) {
  main().catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
}
module.exports = {
  PLANS,
  OPPONENTS,
  TRANSFER,
  SWITCH_TURNS,
  TIMING_OPPONENTS,
  design,
  fingerprints,
  collect,
};
