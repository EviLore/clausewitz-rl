const assert = require("node:assert/strict");
const test = require("node:test");
const { Campaign } = require("../../docs/grand/engine.js");
const { createHash } = require("node:crypto");
const { fork } = require("./continuations.cjs");
const { STRESS, priority, simulate, advance } = require("./pressure-game.cjs");
const { collect, jobs, makeJobs, panels, previousStreams, sources } = require("./pressure-run.cjs");
const { frozen, decision, block, report, validate } = require("./pressure-report.cjs");
const reversal = require("./reversal-run.cjs");

test("the stress panel uses 96 fresh openings, each with its own two independent future streams", () => {
  const list = jobs(),
    used = previousStreams();
  assert.equal(list.length, 192);
  for (let i = 0; i < list.length; i += 2) {
    const [a, b] = list.slice(i, i + 2);
    assert.equal(a.seed, b.seed);
    assert.deepEqual([a.draw, b.draw], [0, 1]);
    for (const seed of [a.seed, a.futureSeed, b.futureSeed]) {
      assert(seed >= 1000000 && !used.has(seed));
      used.add(seed);
    }
  }
  assert.throws(() => makeJobs("pressure-v1", panels, used), /collision/);
});

test("only the two designated corps press in the small attack, with full and temporary orders matching until turn 48", () => {
  const view = new Campaign({ site: "waterloo", seed: 188350 }).view(1);
  const corps = (n) => view.corps.find((c) => c.number === n);
  view.turn = 42;
  for (const plan of Object.values(STRESS))
    assert.deepEqual(priority(view, plan), priority(view, STRESS.ridge));
  view.turn = 43;
  const press = (n) => ({ c: corps(n).id, mode: "press", target: view.goals[1].i });
  const rear = (n) => ({ c: corps(n).id, mode: "march", target: view.goals[3].i });
  assert.deepEqual(priority(view, STRESS.small), {
    manual: [press(3), press(4), rear(5), rear(6), rear(7)],
    assigned: [corps(3).id, corps(4).id],
  });
  for (; view.turn < 48; view.turn++)
    assert.deepEqual(priority(view, STRESS.temporary), priority(view, STRESS.full));
  assert.deepEqual(priority(view, STRESS.temporary), priority(view, STRESS.ridge));
  assert.notDeepEqual(priority(view, STRESS.temporary), priority(view, STRESS.full));
  // Assigned corps retain their role even if no new order should be written.
  corps(3).pending = press(3);
  corps(4).order = press(4);
  assert.deepEqual(priority(view, STRESS.small), {
    manual: [rear(5), rear(6), rear(7)],
    assigned: [corps(3).id, corps(4).id],
  });
});

test("a delayed press can first take effect on the release turn without delaying the release", () => {
  const { seed, futureSeed } = jobs()[0];
  const initial = new Campaign({ site: "waterloo", seed });
  const counts = { orders: 0, empty: 0 };
  advance(initial, counts, 0, STRESS.ridge, 29);
  const game = fork(initial.save(), futureSeed);
  advance(game, counts, 1, STRESS.ridge, 38);
  const plan = { from: 43, until: 44, corps: [3] };
  const trace = {
    hash: createHash("sha256"),
    views: {},
    hashes: {},
    engaged: new Set(),
    returned: new Set(),
  };
  const corps = game.corps.find((c) => c.side === 1 && c.number === 3);
  advance(game, counts, 4, plan, 43, trace);
  game.delay = (order) => Number(order.c === corps.id);
  advance(game, counts, 4, plan, 44, trace);
  assert.equal(corps.pending.at, 44);
  assert.equal(trace.engaged.size, 0);
  assert.deepEqual(priority(game.view(1), plan), priority(game.view(1), STRESS.ridge));
  advance(game, counts, 4, plan, 45, trace);
  assert.deepEqual(corps.order, { mode: "press", target: game.goals[1].i });
  assert.deepEqual([...trace.engaged], [3]);
  assert.equal(trace.returned.size, 0);
  advance(game, counts, 4, plan, 47, trace);
  assert.deepEqual([...trace.returned], [3]);
});

test("the workers preserve requested order and the two controls reproduce the previous simulator", async () => {
  const design = {
    check: { n: 1, draws: 1, plans: { ridge: STRESS.ridge, full: STRESS.full }, includeFarm38: true },
    short: { n: 1, draws: 1, plans: { small: STRESS.small }, includeFarm38: false },
  };
  const used = previousStreams();
  for (const r of jobs()) used.add(r.seed).add(r.futureSeed);
  const list = makeJobs("pressure-smoke", design, used);
  const rows = await collect(list, design, 2);
  assert.deepEqual(
    rows.map(({ branches, ...job }) => job),
    list,
  );
  assert.deepEqual(validate({ panels: design, rows }, design, list), { steps: 774, continuations: 11 });
  const old = reversal.simulate(list[0]);
  for (const [name, original] of [
    ["ridge", "rear"],
    ["full", 43],
  ]) {
    const { views, outcomes } = rows[0].branches[name];
    const { hash, ...late } = old.branches[original].late;
    assert.deepEqual(views[47], late);
    assert.deepEqual(outcomes.farm38, old.branches[original].farm);
    assert.deepEqual(outcomes.farm47, old.branches[original].outcomes[0]);
    assert.deepEqual(outcomes.ridge, old.branches[original].outcomes[4]);
  }
  assert.throws(() => simulate(list[0], { bad: { ...STRESS.small, corps: [3, 3] } }), /schedule/);
  await assert.rejects(collect(list, design, 0), /workers/);
});

test("the threshold reads only the review count, and only strict payoff losses are errors", () => {
  assert.equal(frozen({ farm_near: 23 }), "ridge");
  assert.equal(frozen({ farm_near: 24 }), "farm");
  assert.throws(() => frozen({ contacts: 24 }));
  assert.throws(() => frozen({ farm_near: 23.5 }));
  for (const contacts of [23, 24])
    for (const farm of [0, 0.5, 1])
      for (const ridge of [0, 0.5, 1]) {
        const ending = (value) => ({ winner: value === 1 ? 0 : value === 0 ? 1 : -1 });
        const views = {
          47: { farm_near: contacts },
          get 56() {
            throw Error("Future report read");
          },
        };
        const outcomes = { farm47: ending(farm), ridge: ending(ridge), farm56: ending(1 - farm) };
        const p = decision({ views, outcomes }, 47),
          back = contacts === 24;
        assert.equal(p.matched, back ? farm : ridge);
        assert.equal(p.falseReturn, back && farm < ridge);
        assert.equal(p.missed, !back && ridge < farm);
        assert.equal(p.tied, ridge === farm);
        assert.equal(p.optimal, Math.max(farm, ridge));
        assert.equal(decision({ views, outcomes }, 56, 47).matched, back ? 1 - farm : ridge);
      }
});

test("shuffling averages both assignments and the common schedule ceiling expands only at 56", () => {
  function branch(count, farm47, farm56, ridge) {
    return {
      views: { 47: { farm_near: count }, 56: { farm_near: count } },
      hashes: { 47: String(count), 56: String(count) },
      outcomes: {
        farm38: { winner: 1 },
        farm47: { winner: farm47 },
        farm56: { winner: farm56 },
        ridge: { winner: ridge },
      },
    };
  }
  const row = { seed: 1, draw: 0, branches: { a: branch(24, 0, 0, 1), b: branch(23, 1, 0, 0) } };
  const early = block(row, ["a", "b"], 47),
    late = block(row, ["a", "b"], 56);
  assert.equal(early.matched, 1);
  assert.equal(early.bound, 0.5);
  assert.equal(early.shuffled, 0.5);
  assert.equal(late.shuffled, 0.75);
  assert.equal(late.bound, 1);
  for (const b of Object.values(row.branches)) b.outcomes.farm38.winner = 0;
  assert.equal(block(row, ["a", "b"], 47).bound, 1);
});

test("archive reproduces the hidden reversal and the delay and information contrasts add up", () => {
  const archive = require("./pressure-v1.json");
  assert.deepEqual(archive.sources, sources());
  const { cost, byOpponent, comparisons } = report(archive);
  assert.deepEqual(cost, { steps: 204480, continuations: 3072 });
  assert.equal(comparisons.control[47].passed, true);
  assert.equal(comparisons.challenge[47].passed, false);
  assert.equal(byOpponent.temporary[47].falseReturns, 173);
  const hidden = comparisons.hidden[47];
  assert.equal(hidden.identical, 192);
  assert.equal(hidden.conflicts, 118);
  assert.deepEqual(hidden.vsShuffle.ci95, [0, 0]);
  for (const group of Object.values(comparisons)) {
    const { delayEffect, refreshEffect, vs47 } = group[56];
    assert(Math.abs(delayEffect.gain + refreshEffect.gain - vs47.gain) < 1e-12);
    for (const i of [0, 1])
      assert(Math.abs(delayEffect.byDraw[i] + refreshEffect.byDraw[i] - vs47.byDraw[i]) < 1e-12);
  }
});

test("the archive validator rejects pre-switch leakage and malformed trajectories", () => {
  const archive = require("./pressure-v1.json");
  for (const mutate of [
    (r) => (r.branches.temporary.hashes[47] = "0".repeat(64)),
    (r) => r.branches.full.views[47].cohesion++,
    (r) => r.branches.small.views[43].contacts++,
    (r) => r.branches.small.engaged.push(7),
    (r) => r.branches.ridge.outcomes.ridge.turns--,
    (r) => delete r.branches.full.outcomes.farm56,
    (r) => r.seed++,
  ]) {
    const rows = archive.rows.slice();
    rows[0] = structuredClone(rows[0]);
    mutate(rows[0]);
    assert.throws(() => validate({ ...archive, rows }));
  }
});
