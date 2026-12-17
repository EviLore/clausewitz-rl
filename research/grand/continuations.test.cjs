const test = require("node:test");
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { fork, continuationSeed, analyzeContinuations } = require("./continuations.cjs");

const seed = 140001;
function advance(game) {
  game.delegate(0);
  game.delegate(1);
  game.step();
}

test("continuation keys are reproducible, paired across plans and outside the seed panels", () => {
  const seeds = (namespace) =>
    Array.from({ length: 32 }, (_, d) => continuationSeed(seed, d, namespace));
  const a = seeds("selection");
  assert.deepEqual(a, seeds("selection"));
  const both = new Set([...a, ...seeds("replication")]);
  assert.equal(both.size, 64);
  for (const s of both) assert.ok(s >= 1000000 && s <= 0xffffffff);
  assert.notEqual(continuationSeed(seed, 0), continuationSeed(seed + 1, 0));
  assert.throws(() => continuationSeed(seed, -1), /draw/);
  assert.throws(() => continuationSeed(seed, 0, ""), /namespace/);
  assert.throws(() => fork({}, 2 ** 32), /seed/);
});

test("replaying the original seed reproduces a campaign through the scoring window", () => {
  const g = new Campaign({ seed });
  while (g.turn < 96) advance(g);
  const saved = g.save();
  const copy = fork(saved, seed);
  while (!g.done) {
    advance(g);
    advance(copy);
  }
  assert.deepEqual(copy.save(), g.save());
  assert.equal(saved.turn, 96);
  assert.equal(saved.window.length, 0);
});

test("resampling preserves terrain and both views, isolates state and supports nested forks", () => {
  const g = new Campaign({ site: "austerlitz", seed });
  while (g.turn < 21) advance(g);
  const snapshot = g.save();
  const draw = continuationSeed(seed, 3);
  const a = fork(snapshot, draw);
  const b = fork(snapshot, draw);
  const c = fork(snapshot, continuationSeed(seed, 4));
  assert.deepEqual(a.map.tiles, g.map.tiles);
  assert.deepEqual(a.save(), snapshot);
  for (const side of [0, 1]) {
    assert.deepEqual(a.view(side), g.view(side));
    assert.deepEqual(a.view(side), c.view(side));
  }
  advance(a);
  assert.deepEqual(b.save(), snapshot);
  assert.deepEqual(snapshot, g.save());
  advance(b);
  advance(c);
  assert.deepEqual(a.save(), b.save());
  assert.notDeepEqual(a.units, c.units);
  const nested = fork(a.save(), draw);
  assert.deepEqual(nested.map.tiles, g.map.tiles);
  advance(a);
  advance(nested);
  assert.deepEqual(nested.save(), a.save());
});

test("a different winner on every draw rewards hindsight and fails held-out selection", () => {
  const r = analyzeContinuations([[[0, 1], [1, 0]]]);
  assert.deepEqual(r.fixedScores, [0.5, 0.5]);
  assert.equal(r.hindsight, 1);
  assert.equal(r.heldOut, 0);
  assert.equal(r.gain, -0.5);
});

test("a stable preference reversal between positions beats the best common plan", () => {
  const r = analyzeContinuations([
    [[1, 0], [1, 0]],
    [[0.5, 1], [0.5, 1]],
  ]);
  assert.deepEqual(r.fixedScores, [0.75, 0.5]);
  assert.equal(r.bestFixed, 0.75);
  assert.equal(r.fixedPlan, 0);
  assert.equal(r.heldOut, 1);
  assert.equal(r.gain, 0.25);
});

test("ties split weight equally and incomplete or invalid outcomes are rejected", () => {
  const r = analyzeContinuations([[[1, 1], [1, 0]]]);
  assert.equal(r.heldOut, 0.75);
  assert.equal(r.perPosition[0].heldOut, 0.75);
  assert.throws(() => analyzeContinuations([[[0.5]]]), /two draws/);
  assert.throws(() => analyzeContinuations([[[0], [1]], [[0]]]), /draws/);
  assert.throws(() => analyzeContinuations([[[0], [1, 1]]]), /plans/);
  assert.throws(() => analyzeContinuations([[[0], [NaN]]]), /score/);
  assert.throws(() => analyzeContinuations([[[0], [-1]]]), /score/);
});
