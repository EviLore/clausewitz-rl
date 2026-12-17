const assert = require("node:assert/strict");
const test = require("node:test");
const game = require("./assignment-game.cjs");
const { FEATURES } = require("./review-game.cjs");
const { continuationSeed } = require("./continuations.cjs");
const { train, stream } = require("./credit.cjs");
const { jobs, sources, run, validate } = require("./credit-live.cjs");

test("all 16 training pairs use disjoint openings and futures, including across updates", () => {
  const plans = jobs();
  const seen = new Set();
  for (const archive of [require("./position-run.cjs"), require("./pair-run.cjs")])
    for (const j of archive.jobs()) seen.add(j.seed).add(j.futureSeed);
  assert.equal(plans.length, 16);
  for (const [i, plan] of plans.entries()) {
    assert.equal(plan.replicate, i);
    assert.equal(plan.batches.length, 3);
    for (const batch of plan.batches) {
      assert.equal(batch.length, 15);
      for (let j = 0; j < 15; j += 3) {
        const { seed, futureSeed } = batch[j];
        for (const s of [seed, futureSeed]) {
          assert(s >= 1000000 && !seen.has(s));
          seen.add(s);
        }
        assert.deepEqual(
          batch.slice(j, j + 3),
          ["staff", "rear", "east"].map((opponent) => ({
            seed,
            futureSeed,
            draw: 0,
            opponent,
            switchTurn: 29,
          })),
        );
      }
    }
  }
});

// Exercise the same callbacks as the simulator without paying for another panel.
function fixture(t) {
  const plans = jobs();
  const view = (contacts) =>
    Object.fromEntries(FEATURES.map((k) => [k, k === "contacts" ? contacts : 0]));
  const early = view(10);
  // The extra PPO games must not influence normalization.
  const extra = new Set(plans.flatMap((p) => p.batches.flatMap((b) => b.slice(9))));
  const late = (job) => view(extra.has(job) ? 41 : { staff: 30, rear: 17, east: 25 }[job.opponent]);
  const ending = (job, id) => ({
    winner: id === (job.opponent === "rear" ? 4 : 0) ? 0 : 1,
    margin: 1,
    lostOrg: false,
    turns: 108,
    orders: 50,
    empty: 70,
  });
  t.mock.method(game, "simulate", (job, ids, request) => {
    assert.deepEqual(ids, [1]);
    assert.deepEqual(request(1, early, late(job)), [0, 4]);
    const outcomes = { 0: ending(job, 0), 4: ending(job, 4) };
    return { ...job, early, branches: { 1: { late: late(job), outcomes } } };
  });
  t.mock.method(game, "live", (job, first, correct) => {
    assert.equal(first, 1);
    const second = correct(early, late(job));
    return { first, second, early, late: late(job), outcome: ending(job, second) };
  });
  return { sources: sources(), rows: plans.map((p) => run(p).row) };
}

test("one action per live game, matched prefix and physical costs, replay without simulation", (t) => {
  const archive = fixture(t);
  const { paired, ppo, batches } = archive.rows[0];
  assert.equal(paired.center, 24);
  assert.equal(ppo.center, paired.center);
  assert.equal(ppo.scale, paired.scale);
  assert.deepEqual(paired.budget, {
    positions: 27,
    endings: 54,
    turns: 4833,
    steps: 12,
    terms: 216,
  });
  assert.deepEqual(ppo.budget, { positions: 45, endings: 45, turns: 4860, steps: 12, terms: 180 });
  assert(batches.every((b) => b.ppo.every((p) => !("outcomes" in p))));
  // Independently replay the pilot's optimizer on this known synthetic reward function.
  const pilot = batches.map((b) =>
    b.ppo.map((g) => ({
      contacts: g.late.contacts,
      reward: (id) => Number(id === (g.job.opponent === "rear" ? 4 : 0)),
    })),
  );
  const rng = (key) => stream("credit-live-v1", key, 0);
  assert.deepEqual(paired, train(pilot, rng("init")));
  assert.deepEqual(ppo, train(pilot, rng("init"), rng("action")));
  validate(JSON.parse(JSON.stringify(archive)));
  assert.equal(game.simulate.mock.callCount(), 16 * 27);
  assert.equal(game.live.mock.callCount(), 16 * 45);
});

test("replay detects changed seeds, shared inputs and outcomes, draws, unplayed actions and fitted weights", (t) => {
  const archive = fixture(t);
  const row = archive.rows[0];
  for (const change of [
    (r) => r.batches[0].paired[0].job.seed++,
    (r) => r.batches[0].paired[0].late.contacts++,
    (r) => r.batches[0].ppo[0].outcome.margin++,
    (r) => r.batches[1].ppo[11].uniform++,
    (r) => (r.batches[2].ppo[14].second ^= 4),
    (r) => r.ppo.weights[0]++,
  ]) {
    archive.rows[0] = structuredClone(row);
    change(archive.rows[0]);
    assert.throws(() => validate(archive));
  }
});

test("a separate live smoke game agrees with the restored branch on both reviews and the chosen ending", () => {
  const seed = continuationSeed(0, 0, "credit-live-smoke/opening");
  const futureSeed = continuationSeed(seed, 0, "credit-live-smoke/future");
  const job = { seed, futureSeed, draw: 0, opponent: "rear", switchTurn: 29 };
  const pair = game.simulate(job, [1], () => [0, 4]);
  const play = game.live(job, 1, (_, late) => (late.contacts <= 22 ? 4 : 0));
  assert.deepEqual(play.early, pair.early);
  assert.deepEqual(play.late, pair.branches[1].late);
  assert.deepEqual(play.outcome, pair.branches[1].outcomes[play.second]);
});
