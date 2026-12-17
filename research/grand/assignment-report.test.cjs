const assert = require("node:assert/strict");
const test = require("node:test");
const { FEATURES } = require("./review-game.cjs");
const { IDS } = require("./assignment-game.cjs");
const { design } = require("./assignment-run.cjs");
const { bounds, screen } = require("./assignment-screen.cjs");
const { train, validate, requests, correct, FROZEN } = require("./assignment-select.cjs");
const { contrast, summary, conclusions } = require("./assignment-report.cjs");

const view = (contacts) => ({ ...Object.fromEntries(FEATURES.map((k) => [k, 0])), contacts });
const result = (win) => ({
  winner: win ? 0 : 1,
  margin: win ? 1 : -1,
  lostOrg: false,
  turns: 108,
  empty: 100,
  orders: 12,
});
function fixture(alwaysWin = false) {
  return {
    stage: "train",
    rows: design("train").map((job, index) => {
      const type = index % 3;
      const branches = Object.fromEntries(
        IDS.map((i) => [
          i,
          {
            late: view(i === 5 ? type : 0),
            outcomes: Object.fromEntries(
              IDS.map((j) => [j, result(alwaysWin || (i === 5 && j === [1, 2, 3][type]))]),
            ),
          },
        ]),
      );
      return { ...job, early: view(0), branches };
    }),
  };
}

test("identical views cannot earn the best per-game or opponent-informed score", () => {
  const data = fixture();
  const g = bounds(data.rows);
  assert.equal(g.ceiling.score, 1);
  assert.equal(g.fixed.score, 1 / 3);
  assert.equal(g.informed.score, 1);
  for (const r of data.rows) r.branches[5].late = view(0);
  const hidden = bounds(data.rows);
  assert.equal(hidden.ceiling.score, 1 / 3);
  assert.equal(hidden.informed.score, 1);
  assert.equal(hidden.room, 0);
  assert.deepEqual(train(data), { frozen: FROZEN });
  assert.deepEqual(train(fixture(true)), { frozen: FROZEN });
});

test("fresh corrections use their own prefix and exact within-draw permutation controls", () => {
  const data = fixture();
  const models = train(data);
  const [firsts, requested] = requests(models);
  assert(firsts.includes(5));
  const m = models.fit;
  assert.equal(m.fresh.first, 5);
  assert.equal(m.blindSameFirst.first, 5);
  const first = data.rows[0],
    b = first.branches[5];
  assert.deepEqual(requested(5, first.early, b.late), [0, 1, 2, 3]);
  const s = summary(data.rows, { ...FROZEN, ...m });
  assert.equal(s.scores.fresh, 1);
  assert(Math.abs(s.scores.freshShuffle - 1 / 3) < 1e-10);
  assert.equal(s.scores.blindSameFirst, 1 / 3);
  assert.equal(s.scores.jointSameFirst, 0);
  assert.deepEqual(s.arms.fresh.destinations, { 1: 32, 2: 32, 3: 32 });
  assert.equal(s.arms.fresh.splitAfter, 96);
  assert.deepEqual(conclusions({ fit: { check: s }, replicate: { check: s } }), {
    overFixed: true,
    usesLaterView: true,
    overJoint: true,
  });
  const trap = new Proxy(
    {},
    {
      get() {
        throw Error("Wrong observation");
      },
    },
  );
  assert.equal(correct("fresh", m.fresh, trap, b.late), 1);
  const arm = { tree: { feature: "contacts", threshold: 0.5, le: { plan: 1 }, gt: { plan: 3 } } };
  for (const key of ["blind", "blindSameFirst"]) assert.equal(correct(key, arm, first.early, trap), 1);
});

test("archive validation rejects wrong dates, extra fields, missing branches and leakage", () => {
  const d = fixture();
  const invalid = (i, edit) => {
    const rows = d.rows.slice();
    rows[i] = structuredClone(rows[i]);
    edit(rows[i]);
    return () => validate({ ...d, rows }, "train");
  };
  assert.throws(
    invalid(0, (r) => (r.switchTurn = 33)),
    /scenario/,
  );
  assert.throws(
    invalid(2, (r) => r.early.contacts++),
    /reveals/,
  );
  assert.throws(
    invalid(1, (r) => (r.branches[2].late.opponent = 1)),
    /view/,
  );
  assert.throws(
    invalid(0, (r) => delete r.branches[2].outcomes[4]),
    /correction/,
  );
  assert.throws(invalid(0, (r) => (r.branches[5].outcomes[1].lostOrg = true)));
  assert.throws(() => train({ ...d, stage: "test" }));
  assert.throws(() => validate({ ...d, models: {} }, "train"), /frozen/);
});

test("all draws and opponents from a seed stay paired", () => {
  const ps = [1, 2, 3, 4].flatMap((seed) =>
    [0, 1].flatMap((draw) => [1, 2, 3].map(() => ({ seed, draw, gain: draw ? seed : -seed }))),
  );
  assert.deepEqual(
    contrast(ps, (p) => p.gain),
    { gain: 0, ci95: [0, 0], byDraw: [-2.5, 2.5] },
  );
});

test("recover the screened winner, tie and the frozen turn-38 selector", () => {
  const saved = require("./assignment-screen.json");
  validate(saved, "screen");
  const s = screen(saved);
  assert.equal(s.advance, false);
  assert.equal(s.full.fixed.score, 11 / 12);
  assert.equal(s.full.details[3].fixed.score, 11 / 12);
  assert.equal(s.full.fixed.first, 0);
  assert.equal(s.full.fixed.second, 1);
  assert.equal(s.joint.fixed.score, 8 / 12);
  const { train: priorFit } = require("./review-report.cjs");
  const { rows } = require("./review-v1.json");
  const convert = (t) =>
    t.feature
      ? { ...t, le: convert(t.le), gt: convert(t.gt) }
      : { plan: { farm: 0, ridge: 4, east: 8 }[t.plan] };
  for (const split of ["fit", "replicate"])
    assert.deepEqual(FROZEN.previous.tree, convert(priorFit(rows, split).fixed[38]));
});

test("archive reconstruction selects only eligible models and live campaigns match the sparse evaluation", () => {
  const training = require("./assignment-train.json");
  const evaluation = require("./assignment-test.json");
  const { live } = require("./assignment-game.cjs");
  const models = train(training);
  validate(evaluation, "test", models);
  const sample = evaluation.rows[0];
  for (const key of Object.keys(models)) {
    const [name, arm] = key === "frozen" ? ["split", models[key].split] : ["fresh", models[key].fresh];
    const actual = live(sample, arm.first, (early, late) => correct(name, arm, early, late));
    const branch = sample.branches[arm.first];
    assert.deepEqual(actual.late, branch.late);
    assert.deepEqual(actual.outcome, branch.outcomes[actual.second]);
  }
  const altered = structuredClone(evaluation);
  altered.models.frozen.split.second = 6;
  assert.throws(() => validate(altered, "test", models), /models/);
  const damaged = { ...evaluation, rows: evaluation.rows.slice() };
  damaged.rows[0] = structuredClone(sample);
  delete damaged.rows[0].branches[0].outcomes[1];
  assert.throws(() => validate(damaged, "test", models), /correction/);
});

test("restricted fits keep the final menu constant and lock the correct corps", () => {
  const training = require("./assignment-train.json");
  const { restricted } = require("./assignment-report.cjs");
  const outcomes = (t) => (t.feature ? [...outcomes(t.le), ...outcomes(t.gt)] : [t.plan]);
  assert.throws(() => restricted(training.rows, "check"), /training split/);
  for (const split of ["fit", "replicate"]) {
    const m = restricted(training.rows, split);
    assert.deepEqual(
      m,
      restricted(
        training.rows.filter((r) => r.split === split),
        split,
      ),
    );
    for (const [key, id] of [
      ["farmStart", 0],
      ["splitStart", 1],
      ["ridgeStart", 4],
    ]) {
      assert.equal(m[key].first, id);
      assert(outcomes(m[key].tree).every((j) => [0, 4].includes(j)));
    }
    assert.equal(m.jointStart.cv, Math.max(m.farmStart.cv, m.ridgeStart.cv));
    assert.equal(m.iOnly.first, 1);
    assert.equal(m.guardOnly.first, 1);
    assert(outcomes(m.guardOnly.tree).every((j) => [0, 1].includes(j)));
    assert(outcomes(m.iOnly.tree).every((j) => [1, 4].includes(j)));
  }
});

test("simulator cost counts shared prefixes once and includes the terminal step", () => {
  const { cost } = require("./assignment-report.cjs");
  const one = { branches: { 1: { outcomes: { 0: { turns: 108 } } } } };
  assert.deepEqual(cost({ rows: [one] }), { steps: 108, continuations: 1 });
  const two = {
    branches: {
      0: { outcomes: { 1: { turns: 108 }, 2: { turns: 106 } } },
      7: { outcomes: { 4: { turns: 108 } } },
    },
  };
  assert.deepEqual(cost({ rows: [one, two] }), {
    steps: 108 + 28 + 2 * 9 + 71 + 69 + 71,
    continuations: 4,
  });
});

test("fixed and conditional comparisons reproduce from the saved samples", () => {
  const { report } = require("./assignment-report.cjs");
  const r = report(
    require("./assignment-screen.json"),
    require("./assignment-train.json"),
    require("./assignment-test.json"),
  );
  assert.deepEqual(r.costs, {
    screen: { continuations: 972, steps: 70320 },
    train: { continuations: 7776, steps: 562560 },
    test: { continuations: 5370, steps: 407382 },
  });
  assert.deepEqual(r.replicated, { overFixed: true, usesLaterView: true, overJoint: false });
  assert.equal(r.initial.advance, false);
  assert.equal(r.development.gate.advance, true);
  for (const id of ["fit", "replicate"]) {
    const s = r.results[id].check;
    assert.equal(s.seeds, 48);
    assert.equal(s.games, 288);
    assert.equal(s.arms.fresh.first, 1);
    assert.deepEqual(s.arms.fixed.wdl, [203, 7, 78]);
    assert.deepEqual(s.arms.fresh.wdl, id === "fit" ? [248, 2, 38] : [253, 4, 31]);
    assert(s.contrasts.fresh.joint.ci95[0] < 0);
    assert(s.contrasts.fresh.fixed.ci95[0] > 0);
    assert(s.contrasts.fresh.blindSameFirst.ci95[0] > 0);
    assert(s.contrasts.fresh.freshShuffle.ci95[0] > 0);
    assert(s.contrasts.splitStart.jointStart.ci95[0] < 0);
  }
});
