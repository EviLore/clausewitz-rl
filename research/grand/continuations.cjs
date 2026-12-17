// A draw is shared by every plan at a position. Never key it by plan or expose it to a player.
const { createHash } = require("node:crypto");
const { Campaign } = require("../../docs/grand/engine.js");

function checkSeed(seed) {
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw Error("Invalid seed");
}

function continuationSeed(seed, draw, namespace = "adaptive-v1") {
  checkSeed(seed);
  if (!Number.isSafeInteger(draw) || draw < 0) throw Error("Invalid draw");
  if (typeof namespace !== "string" || !namespace.length) throw Error("Invalid namespace");
  // Reject all low ranges, including the training, development and locked panels.
  for (let nonce = 0; ; nonce++) {
    const key = JSON.stringify([namespace, seed, draw, nonce]);
    const next = createHash("sha256").update(key).digest().readUInt32BE();
    if (next >= 1000000 && next !== seed) return next;
  }
}

function fork(snapshot, futureSeed) {
  checkSeed(futureSeed);
  // Restore terrain from the original seed. Only step() reads the seed for turn
  // resolution. Keep saves portable, including when forking a fork on a seeded
  // map. To resume that stream, pass the same futureSeed to fork() again.
  const game = Campaign.restore(snapshot);
  const step = game.step.bind(game);
  game.step = () => {
    const original = game.config.seed;
    game.config.seed = futureSeed;
    try {
      return step();
    } finally {
      game.config.seed = original;
    }
  };
  return game;
}

const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;

// scores[position][draw][plan]. Hindsight picks after seeing the outcome.
// heldOut chooses on the other draws of the same position and averages ties.
// This diagnostic uses the full simulator and an in-panel best fixed reference.
function analyzeContinuations(scores) {
  const draws = scores?.[0]?.length;
  const plans = scores?.[0]?.[0]?.length;
  if (!Array.isArray(scores) || !(draws >= 2) || !(plans >= 1))
    throw Error("Expected positions with at least two draws and one plan");
  const perPosition = [];
  for (const rows of scores) {
    if (!Array.isArray(rows) || rows.length !== draws) throw Error("Inconsistent draws");
    for (const row of rows) {
      if (!Array.isArray(row) || row.length !== plans) throw Error("Inconsistent plans");
      for (const score of row)
        if (!Number.isFinite(score) || score < 0 || score > 1) throw Error("Invalid score");
    }
    const fixedScores = Array.from({ length: plans }, (_, p) => mean(rows.map((row) => row[p])));
    const heldOut = mean(
      rows.map((test, d) => {
        // Exclude the test value even from the arithmetic used to break ties.
        const totals = Array(plans).fill(0);
        for (let i = 0; i < draws; i++)
          if (i !== d) for (let p = 0; p < plans; p++) totals[p] += rows[i][p];
        const best = Math.max(...totals);
        return mean(test.filter((_, p) => totals[p] === best));
      }),
    );
    const hindsight = mean(rows.map((row) => Math.max(...row)));
    perPosition.push({ fixedScores, hindsight, heldOut });
  }
  const fixedScores = Array.from({ length: plans }, (_, p) =>
    mean(perPosition.map((r) => r.fixedScores[p])),
  );
  const bestFixed = Math.max(...fixedScores);
  const heldOut = mean(perPosition.map((r) => r.heldOut));
  return {
    positions: scores.length,
    draws,
    plans,
    fixedScores,
    bestFixed,
    fixedPlan: fixedScores.indexOf(bestFixed),
    hindsight: mean(perPosition.map((r) => r.hindsight)),
    heldOut,
    gain: heldOut - bestFixed,
    perPosition,
  };
}

module.exports = { fork, continuationSeed, analyzeContinuations };
