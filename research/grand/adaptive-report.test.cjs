const test = require("node:test");
const assert = require("node:assert/strict");
const { design, PLANS, OPPONENTS, TRANSFER, collect } = require("./adaptive-run.cjs");
const { DECISION_TURN, playAll } = require("./adaptive.cjs");
const { fit, report, unpack, choose } = require("./adaptive-report.cjs");

// Synthetic cohort. Current observations are identical. The earlier public
// observation identifies the best plan. All three plans tie in aggregate.
function fixture() {
  const config = { fit: 4, check: 3, transfer: 2, draws: 2 };
  const openings = design(config).map(({ split, seed, opponent, futureSeeds }) => {
    const label = (split === "transfer" ? TRANSFER : OPPONENTS).indexOf(opponent);
    return {
      split,
      turn: DECISION_TURN,
      features: { t13_contacts: label, t29_contacts: 0 },
      outcomes: futureSeeds.flatMap((futureSeed) =>
        PLANS.map((plan, i) => ({
          seed,
          opponent,
          plan,
          futureSeed,
          winner: i === label ? 0 : 1,
          score: Number(i === label),
          margin: 0,
          standing: true,
          orders: 4,
          empty: 107,
          turns: 108,
        })),
      ),
    };
  });
  return { config, openings };
}

test("the experimental design fixes disjoint prefixes and shared futures", () => {
  const groups = design({ transfer: 32 });
  const seeds = new Set(groups.map((j) => j.seed));
  assert.equal(seeds.size, 104);
  assert.equal(groups.length, 312);
  assert([...seeds].every((s) => s >= 132001 && s < 137001));
  assert.equal(new Set(groups.flatMap((j) => j.futureSeeds)).size, 208);
  assert.throws(() => design({ fit: 1001 }));
  assert.throws(() => design({ draws: 1 }));
  for (const j of groups) assert.equal(TRANSFER.includes(j.opponent), j.split === "transfer");
});

test("selector uses only fit scores, and shuffled histories preserve the action distribution", () => {
  const data = fixture();
  const r = report(data);
  assert.equal(r.branches, 162);
  assert.equal(r.model.fixed, PLANS[0]);
  assert.equal(r.check.reversals.length, 3);
  assert(r.check.reversals.every((p) => p.sameDirections && p.bothIntervalsPositive));
  for (const section of [r.check, r.transfer]) {
    assert.equal(section.meanScores.history, 1);
    assert.equal(section.meanScores.current, 1 / 3);
    assert.equal(section.meanScores.fixed, 1 / 3);
    assert(Math.abs(section.meanScores.shuffled - 1 / 3) < 1e-8);
    assert(section.historyVsFixed.ci95[0] > 0.66);
  }
  assert.equal(r.check.meanScores.informed, 1);
  assert(!("informed" in r.transfer.meanScores));
  assert.throws(() => choose(r.model.history, {}), /feature/);
  assert.throws(() => fit(unpack(data)), /fit/);
  for (const row of data.openings.filter((r) => r.split !== "fit")) {
    for (const outcome of row.outcomes) {
      outcome.score = 1 - outcome.score;
      outcome.winner = 1 - outcome.winner;
    }
  }
  const flipped = report(data);
  assert.deepEqual(flipped.model, r.model);
  assert.equal(flipped.check.meanScores.history, 0);
  assert.equal(flipped.transfer.meanScores.history, 0);
});

test("audit rejects hidden inputs, missing rows, future swaps, split changes and inconsistent scores", () => {
  for (const change of [
    (rows) => rows.forEach((row) => (row.features.seed = 42)),
    (rows) => rows.pop(),
    (rows) => rows[0].outcomes.pop(),
    (rows) => rows[0].outcomes[0].futureSeed++,
    (rows) => (rows[0].outcomes[0].score = 0.5),
    (rows) => (rows[0].split = "transfer"),
    (rows) => (rows[0].outcomes[0].orders = 5),
  ]) {
    const data = fixture();
    change(data.openings);
    assert.throws(() => unpack(data));
  }
});

test("parallel collection keeps job order and reproduces serial candidate scores", async () => {
  const jobs = design()
    .slice(0, 2)
    .map((j) => ({ ...j, plans: ["farm"], futureSeeds: [j.futureSeeds[0]] }));
  const results = await collect(jobs, 2);
  for (const [i, job] of jobs.entries()) {
    const { features, turn, ...record } = playAll(job)[0];
    assert.deepEqual(results[i], { split: "fit", turn, features, outcomes: [record] });
  }
  await assert.rejects(collect([{ ...jobs[0], opponent: "bad" }], 1), /opponent/);
});

test("the last possible switch is invisible when the player chooses", () => {
  const jobs = design({ timing: 2 }).filter((j) => j.split === "switch_29");
  assert.equal(jobs.length, 6);
  assert(jobs.every((j) => j.futureSeeds.length === 1 && j.futureSeeds[0] === j.seed));
  const rows = jobs.slice(0, 3).map((job) => playAll({ ...job, plans: ["farm"] })[0]);
  assert.deepEqual(rows[0].features, rows[1].features);
  assert.deepEqual(rows[0].features, rows[2].features);
  assert.throws(() => playAll({ ...jobs[0], switchTurn: 30 }), /switch turn/);
});

test("public selector can play live without a branch or opponent label", () => {
  const { Campaign } = require("../../docs/grand/engine.js");
  const { publicFeatures, frenchOrders } = require("./adaptive.cjs");
  const tree = report(fixture()).model.history;
  const game = new Campaign({ seed: 131009 });
  const views = {};
  let plan = "farm";
  while (!game.done) {
    const view = game.view(0);
    if ([5, 13, DECISION_TURN].includes(view.turn)) Object.assign(views, publicFeatures(view));
    if (view.turn === DECISION_TURN) plan = PLANS[choose(tree, views)];
    for (const order of frenchOrders(view, plan)) game.plan(0, order);
    game.delegate(1);
    game.step();
  }
  const [replay] = playAll({ seed: 131009, opponent: "staff", plans: [plan] });
  assert.deepEqual(replay.features, views);
  assert.equal(replay.winner, game.winner);
  assert.equal(replay.margin, game.result.sides[0].score - game.result.sides[1].score);
});

test("the frozen selector and timing control reproduce from all archived outcomes", () => {
  const archive = require("./adaptive-v1.json");
  const result = report(archive);
  assert.equal(result.branches, 3024);
  assert.equal(result.fitPositions, 72);
  assert.equal(result.model.fixed, "ridge");
  assert.deepEqual(result.check.currentWDL, [230, 2, 56]);
  assert.deepEqual(result.transfer.currentWDL, [161, 4, 27]);
  assert.deepEqual(result.transfer.historyWDL, [95, 1, 96]);
  assert.equal(result.check.reversals.length, 3);
  assert(result.check.reversals.every((p) => p.bothIntervalsPositive));
  assert.equal(result.timing[29].currentVsShuffled.gain, 0);
  assert.equal(result.timing[17].historyVsShuffled.gain, 0);
  assert(result.timing[9].currentVsShuffled.ci95[0] > 0);
  const controls = archive.openings.filter(
    (r) => r.split.startsWith("switch_") && r.outcomes[0].opponent === "staff",
  );
  for (let i = 32; i < controls.length; i++) {
    assert.deepEqual(controls[i].outcomes, controls[i % 32].outcomes);
    assert.deepEqual(controls[i].features, controls[i % 32].features);
  }
});
