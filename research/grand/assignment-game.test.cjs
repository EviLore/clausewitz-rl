const test = require("node:test");
const assert = require("node:assert/strict");
const { Campaign } = require("../../docs/grand/engine.js");
const { continuationSeed } = require("./continuations.cjs");
const { FEATURES, ACTIONS, playAll } = require("./review-game.cjs");
const { START, CORRECT, IDS, orders, simulate, live } = require("./assignment-game.cjs");
const { PANELS, STAGES, design, collect } = require("./assignment-run.cjs");

function scenario(seed, opponent, switchTurn) {
  return { seed, opponent, switchTurn, futureSeed: continuationSeed(seed, 0, "assignment-game-tests") };
}

test("independent destinations follow I Corps then Guard and respect the French order cap", () => {
  const view = new Campaign({ seed: 152001, site: "waterloo" }).view(0);
  assert.deepEqual([START, CORRECT], [29, 38]);
  assert.deepEqual(IDS, [0, 1, 2, 3, 4, 5, 6, 7, 8]);
  const targets = ["La Haye Sainte", "Mont-Saint-Jean", "Papelotte"].map(
    (name) => view.goals.find((g) => g.name === name).i,
  );
  const corps = view.corps.find((c) => c.name === "I");
  const guard = view.corps.find((c) => c.name === "Guard");
  // The public corps number, not the position in the observation, identifies the role.
  view.corps.reverse();
  for (const turn of [START, CORRECT]) {
    view.turn = turn;
    for (const id of IDS) {
      const issued = orders(view, id);
      assert.deepEqual(issued, [
        { c: guard.id, mode: "press", target: targets[id % 3] },
        { c: corps.id, mode: "press", target: targets[Math.floor(id / 3)] },
      ]);
    }
  }
  guard.pending = { mode: "hold", target: -1 };
  assert.deepEqual(orders(view, 7), [{ c: corps.id, mode: "press", target: targets[2] }]);
  guard.pending = null;
  view.corps.reverse();
  view.turn = 2; // More than four corps want a change and the opening ignores assignment IDs.
  assert.deepEqual(orders(view, 0), orders(view, 8));
  assert.equal(orders(view, 8).length, 4);
  assert.equal(orders(view, 8)[0].target, targets[0]);
  view.strategy.armies[0].brokenAt = 1;
  assert.deepEqual(orders(view, 0), []);
});

test("a joint farm opening reproduces all three earlier turn-38 choices", () => {
  const job = scenario(152002, "rear", START);
  const previous = playAll(job);
  const row = simulate(job, [0], () => [0, 4, 8]);
  assert.deepEqual(row.early, previous.views[0]);
  assert.deepEqual(row.branches[0].late, previous.views[1]);
  for (const [second, action] of [
    [0, "farm"],
    [4, "ridge38"],
    [8, "east38"],
  ]) {
    const { score, ...expected } = previous.outcomes[ACTIONS.indexOf(action)];
    assert.deepEqual(row.branches[0].outcomes[second], expected);
  }
});

test("sparse split assignments produce exactly the requested branches and match live play", () => {
  const job = scenario(152003, "east", 33);
  const choices = { 2: [5, 1, 5], 6: [7] };
  const seen = [];
  const row = simulate(job, [6, 2], (...args) => {
    assert.equal(args.length, 3);
    const [first, early, late] = args;
    seen.push(first);
    for (const view of [early, late]) {
      assert(Object.isFrozen(view));
      assert.deepEqual(Object.keys(view), FEATURES);
      assert(Object.values(view).every(Number.isFinite));
    }
    return choices[first];
  });
  assert.deepEqual(seen, [6, 2]);
  assert.deepEqual(Object.keys(row.branches), ["2", "6"]);
  for (const first of seen) {
    const { late, outcomes } = row.branches[first];
    const requested = [...new Set(choices[first])].sort();
    assert.deepEqual(Object.keys(outcomes).map(Number), requested);
    for (const second of requested) {
      const played = live(job, first, (...args) => {
        assert.deepEqual(args, [row.early, late]);
        assert(args.every(Object.isFrozen));
        return second;
      });
      assert.deepEqual(played, { first, second, early: row.early, late, outcome: outcomes[second] });
      const { orders, turns, empty } = played.outcome;
      assert(orders <= 4 * (turns - empty));
    }
  }
});

test("a switch on the correction turn is still invisible to both French choices", () => {
  const games = ["staff", "rear", "east"].map((opponent) =>
    live(scenario(152004, opponent, CORRECT), 5, () => 3),
  );
  for (const g of games.slice(1)) {
    assert.deepEqual(g.early, games[0].early);
    assert.deepEqual(g.late, games[0].late);
  }
});

test("panels keep all siblings together with disjoint opening and continuation streams", () => {
  const openings = new Set(),
    futures = new Set();
  for (const [stage, splits] of Object.entries(STAGES)) {
    const rows = design(stage);
    assert.deepEqual(rows, design(stage));
    assert.deepEqual([...new Set(rows.map((r) => r.split))], splits);
    for (const split of splits) {
      const [n, draws, switchTurn, opponents] = PANELS[split];
      const panel = rows.filter((r) => r.split === split);
      assert.equal(panel.length, n * draws * opponents.length);
      for (let i = 0; i < panel.length; i += draws * opponents.length) {
        const { seed } = panel[i];
        assert(seed >= 1000000 && !openings.has(seed));
        openings.add(seed);
        for (let draw = 0; draw < draws; draw++) {
          const offset = i + draw * opponents.length;
          const { futureSeed } = panel[offset];
          assert(futureSeed >= 1000000 && !futures.has(futureSeed));
          futures.add(futureSeed);
          assert.deepEqual(
            panel.slice(offset, offset + opponents.length),
            opponents.map((opponent) => ({ split, seed, draw, futureSeed, opponent, switchTurn })),
          );
        }
      }
    }
  }
  assert([...futures].every((s) => !openings.has(s)));
  assert.throws(() => design("unknown"), /stage/);
});

test("invalid scenarios and illegal assignments fail before scoring, including in workers", async () => {
  const job = scenario(152005, "staff", START);
  for (const patch of [
    { seed: -1 },
    { futureSeed: 2 ** 32 },
    { opponent: "missing" },
    { switchTurn: START - 1 },
    { switchTurn: CORRECT + 1 },
  ])
    assert.throws(() => simulate({ ...job, ...patch }, [0], () => [0]), /job/);
  for (const ids of [[], [0, 0], [-1], [9]]) assert.throws(() => simulate(job, ids, () => [0]), /first/);
  for (const ids of [[], [1, 9]]) assert.throws(() => simulate(job, [0], () => ids), /second/);
  assert.throws(() => live(job, 0, () => 9), /assignment/);
  await assert.rejects(collect([job], 0), /workers/);
  await assert.rejects(collect([{ ...job, switchTurn: 1 }], 1), /job/);
});
