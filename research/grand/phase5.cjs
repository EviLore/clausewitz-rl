const { Campaign } = require("../../docs/grand/engine.js");
const { debrief } = require("../../docs/grand/debrief.js");
const P = require("../../docs/grand/plancenoit.js");
const cycles = require("../../docs/grand/cycles.js");
const { Worker, isMainThread, parentPort } = require("node:worker_threads");
const fs = require("node:fs"),
  path = require("node:path"),
  crypto = require("node:crypto");
function play({ seed, plan, opponent = "staff" }) {
  if (!["staff", "late", "alternate", "historical"].includes(opponent)) throw Error("Unknown opponent");
  const g = new Campaign({ seed });
  while (!g.done) {
    if (typeof plan === "string") P.orders(g, plan);
    else cycles.orders(g, plan);
    if (opponent === "historical") g.historicalOrders(1);
    else if (
      opponent === "staff" ||
      (opponent === "late" && g.turn > 1) ||
      (opponent === "alternate" && g.turn % 2 === 1)
    )
      g.delegate(1);
    g.step();
  }
  const d = debrief(g);
  return {
    seed,
    plan,
    ...(opponent === "staff" ? {} : { opponent }),
    winner: g.winner,
    score: g.result.sides.map((r) => r.score),
    margin: d.margin,
    qualified: g.result.sides.map((r) => r.qualified.map((o) => g.goals.findIndex((x) => x.name === o))),
    broken: ["France", "Anglo-Allied", "Prussia"].map((a) => g.armies[a].brokenAt),
    ready: d.forces[0].readyPct,
    turn: g.turn,
  };
}
if (!isMainThread) parentPort.on("message", (job) => parentPort.postMessage(play(job)));
const key = ({ seed, plan, opponent = "staff" }) => JSON.stringify([seed, plan, opponent]);
// Cache only completed games. The simulator and policy hashes isolate stale results.
function pool(size, dir) {
  const signature = crypto.createHash("sha256");
  for (const f of [
    "engine",
    "atlas",
    "waterloo",
    "logistics",
    "cohesion",
    "debrief",
    "plancenoit",
    "cycles",
  ])
    signature.update(fs.readFileSync(require.resolve("../../docs/grand/" + f + ".js")));
  signature.update(play.toString());
  fs.mkdirSync(dir, { recursive: true });
  const cache = path.join(dir, signature.digest("hex").slice(0, 16) + ".jsonl");
  const memo = new Map();
  if (fs.existsSync(cache)) {
    const data = fs.readFileSync(cache, "utf8");
    const end = data.lastIndexOf("\n") + 1;
    if (end < data.length) fs.truncateSync(cache, Buffer.byteLength(data.slice(0, end)));
    for (const line of data.slice(0, end).split("\n").filter(Boolean)) {
      const row = JSON.parse(line);
      memo.set(key(row), row);
    }
  }
  const workers = Array.from({ length: size }, () => new Worker(__filename));
  async function evaluate(plans, seeds, opponent = "staff") {
    const jobs = plans.flatMap((plan) => seeds.map((seed) => ({ plan, seed, opponent })));
    const queue = jobs.filter((j) => !memo.has(key(j)));
    let i = 0;
    await Promise.all(
      workers.map(async (worker) => {
        while (i < queue.length) {
          const job = queue[i++];
          const row = await new Promise((resolve, reject) => {
            function fail(e) {
              worker.off("message", ok);
              reject(e);
            }
            function ok(result) {
              worker.off("error", fail);
              resolve(result);
            }
            worker.once("error", fail);
            worker.once("message", ok);
            worker.postMessage(job);
          });
          fs.appendFileSync(cache, JSON.stringify(row) + "\n");
          memo.set(key(row), row);
        }
      }),
    );
    return jobs.map((j) => memo.get(key(j)));
  }
  return { evaluate, close: () => Promise.all(workers.map((w) => w.terminate())) };
}
module.exports = { play, pool };
