const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const fs = require("node:fs");
const test = require("node:test");
const {
  schedule,
  collect,
  gradient,
  train,
  initActor,
  updateActor,
  stream,
  evaluate,
  report,
} = require("./credit.cjs");
const { jobs } = require("./pair-run.cjs");

function fixture() {
  return jobs()
    .filter((r) => r.split === "fit")
    .map((job, i) => ({
      ...job,
      branches: {
        1: {
          late: { contacts: i },
          outcomes: {
            0: { winner: 0, margin: 1, lostOrg: false },
            4: { winner: 1, margin: -1, lostOrg: true },
          },
        },
      },
    }));
}

test("the shuffled batches keep whole triplets, exclude the check split and charge each ending", () => {
  const rows = fixture();
  const batches = schedule(rows, 0);
  assert.deepEqual(
    batches.map((b) => b.length),
    [15, 15, 15],
  );
  assert.equal(new Set(batches.flat().map((q) => q.contacts)).size, 45);
  for (const batch of batches)
    batch.forEach(({ contacts }, i) =>
      assert.equal(contacts, batch[i - (i % 3)].contacts + (i % 3)),
    );
  const init = () => 0.5;
  const pair = train(batches, init);
  const ppo = train(batches, init, () => 0);
  assert.deepEqual(pair.budget, { positions: 27, endings: 54, turns: 4833, steps: 12, terms: 216 });
  assert.deepEqual(ppo.budget, { positions: 45, endings: 45, turns: 4860, steps: 12, terms: 180 });
  assert.equal(pair.center, ppo.center);
  assert.equal(pair.scale, ppo.scale);
  assert(pair.weights[0] < 0 && ppo.weights[0] < 0);
  rows[0].split = "check";
  assert.throws(() => schedule(rows, 0));
});

test("PPO samples once before touching exactly the selected reward, even over multiple epochs", () => {
  const rows = fixture();
  const init = () => 0.5;
  const expected = train(schedule(rows, 2), init, () => 0);
  let draws = 0,
    reads = 0;
  for (const r of rows)
    r.branches[1].outcomes = {
      get 0() {
        throw Error("Read unchosen payoff");
      },
      get 4() {
        assert.equal(draws, ++reads);
        return { winner: 1 };
      },
    };
  const model = train(schedule(rows, 2), init, () => {
    draws++;
    return 0;
  });
  assert.deepEqual(model, expected);
  assert.equal(reads, 45);
  assert.throws(() => train(schedule(rows, 2), init), /unchosen/);
});

test("old-policy paired gradient equals the expected sampled gradient and ignores common rewards", () => {
  const x = 2;
  const weights = [Math.log(3), 0];
  const grad = (sample, reward = (id) => Number(id === 4)) =>
    gradient(weights, collect([{ contacts: x, reward }], weights, 0, 1, sample));
  const pair = grad();
  const ridge = grad(() => 0),
    farm = grad(() => 0.99);
  for (const j of [0, 1]) {
    assert(Math.abs(pair[j] - (0.75 * ridge[j] + 0.25 * farm[j])) < 1e-12);
    assert(Math.abs(pair[j] - 0.75 * 0.25 * [1, x][j]) < 1e-12);
  }
  assert.deepEqual(
    grad(undefined, () => 1),
    [0, 0],
  );
});

test("clipping stops only the improving side of each signed advantage", () => {
  const term = (ridge, advantage) => ({ x: 0, weight: 1, old: 0.5, ridge, advantage });
  const g = (terms) => gradient([Math.log(4), 0], { terms, count: 1 })[0];
  assert.equal(g([term(true, 1), term(false, -1)]), 0);
  assert(g([term(true, -1)]) < 0);
  assert(g([term(false, 1)]) < 0);
});

test("incremental updates preserve Adam state and match a full fit after every batch", () => {
  const batches = schedule(fixture(), 3);
  const init = () => stream("fixture", "init", 0);
  const actions = () => stream("fixture", "action", 1);
  const sample = actions();
  const contacts = batches[0].slice(0, 9).map((b) => b.contacts);
  const actor = initActor(contacts, init());
  for (const [i, batch] of batches.entries()) {
    const data = collect(batch, actor.weights, actor.center, actor.scale, sample);
    assert.equal(updateActor(actor, data), actor);
    const expected = train(batches.slice(0, i + 1), init(), actions());
    assert.deepEqual(actor.weights, expected.weights);
    assert.deepEqual(actor.budget, expected.budget);
    assert.equal(actor.budget.steps, (i + 1) * 4);
  }
});

test("greedy ties choose farm and averaging predictions preserves fractional scores within games", () => {
  const check = fixture().slice(0, 1);
  const params = { order: 0, init: 0, center: 0, scale: 1 };
  const fits = [
    { ...params, weights: [0, 0] },
    { ...params, weights: [1, 0] },
  ];
  const { perGame, summary } = evaluate(check, fits);
  assert.deepEqual(perGame, [0.5]);
  assert.deepEqual(summary.meanWDL, [0.5, 0, 0.5]);
  assert.equal(summary.fitSD, 0.5);
  assert.equal(summary.lostOrgRate, 0.5);
});

test("the archive reproduces the saved matched contrasts and training variability", () => {
  const actual = report(require("./pair-v1.json"));
  const { archiveSHA256, scriptSHA256, ...expected } = require("./credit-results.json");
  const hash = (name) =>
    createHash("sha256")
      .update(fs.readFileSync(require.resolve(name)))
      .digest("hex");
  assert.equal(hash("./pair-v1.json"), archiveSHA256);
  assert.equal(hash("./credit.cjs"), scriptSHA256);
  const rounded = JSON.stringify(actual, (k, v) => (typeof v === "number" ? +v.toFixed(6) : v));
  assert.deepEqual(JSON.parse(rounded), expected);
  assert.equal(actual.newSimulationTurns, 0);
  assert.equal(actual.checkGamesPerFit, 192);
  for (const panel of [actual.fit, actual.replicate]) {
    assert.equal(panel.paired.fits, 64);
    assert.equal(panel.ppo.fits, 512);
    const gain = panel.paired.score - panel.ppo.score;
    assert(Math.abs(gain - panel.pairedMinusPPO.gain) < 1e-12);
    assert.equal(panel.pairedMinusPPO.byDraw.length, 2);
  }
});
