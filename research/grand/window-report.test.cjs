const test = require("node:test");
const assert = require("node:assert/strict");
const { screen } = require("./window-screen.cjs");
const { FEATURES } = require("./review-game.cjs");
const { jobs } = require("./window-run.cjs");
const { live } = require("./window-game.cjs");
const {
  validate,
  train,
  decide,
  evaluate,
  contrast,
  historyCeiling,
  report,
  TURNS,
  LATE,
} = require("./window-report.cjs");
const panels = require("./window-panels.json");

test("the development ranking recovers the frozen trial, including its tie break", () => {
  const { options } = screen(require("./window-screen.json"));
  const top = options[0];
  assert.equal(options.length, 162);
  assert.equal(top.late, 56);
  assert.equal(top.criterion, options[1].criterion);
  assert.equal(options[1].late, 65);
  for (const panel of panels.slice(0, 3)) {
    assert.deepEqual(panel.incumbents, [top.incumbent]);
    assert.deepEqual(
      panel.variants.map(([opp, t]) => opp + t),
      [top.visible, ...top.hidden],
    );
    assert.equal(panel.turns[LATE], top.late);
  }
});

function fixture() {
  const y = (win) => ({
    winner: win ? 0 : 1,
    margin: win ? 1 : -1,
    lostOrg: false,
    goals: [win ? 0 : 1, -1, -1, -1, -1],
    turns: 108,
    orders: 2,
    empty: 107,
  });
  const view = (horse) => ({ ...Object.fromEntries(FEATURES.map((k) => [k, 0])), horse });
  const rows = jobs(panels).map((job) => {
    const visible = job.switchTurn === 13 || job.switchTurn === 17;
    const east = job.opponent === "east";
    const views = TURNS.map((t) => view(visible ? 0 : t <= job.switchTurn ? 1 : east ? 3 : 2));
    // Against a visible threat the immediate ridge order wins. Against
    // the hidden pair, either farm or ridge at 56 wins. Before then the
    // same choice can only win one sibling. No other plan scores.
    const alternatives = TURNS.map((t, i) => [
      y(!visible && east && i === LATE),
      y(visible ? i === 0 : !east && (i === 0 || i === LATE)),
    ]);
    return { ...job, views, stay: y(false), alternatives };
  });
  return { panels, rows };
}

test("paired controls isolate fresh information, delay and the cost of identical early reports", () => {
  const result = report(fixture());
  assert.deepEqual(result.replicated, { timing: true, reversal: true, information: true });
  for (const run of [result.fit, result.replicate]) {
    const { check } = run;
    assert.equal(check.scores.conditional, 1);
    assert.equal(check.scores.E, 2 / 3);
    assert.equal(check.scores.L, 2 / 3);
    assert.equal(check.scores.bound38, 2 / 3);
    assert.equal(check.scores.bound56, 2 / 3);
    // 1/3 of visible cases get the one early slot, and 2/3 of hidden
    // cases get late slots. The early slot also wins against hidden rear.
    assert(Math.abs(check.scores.shuffle - 2 / 3) < 1e-10);
    assert.equal(check.hidden.information.gain, 0.5);
    assert.equal(check.hiddenSwapped, 0);
    assert.equal(check.visible.delayCost.gain, 1);
    assert(Math.abs(check.comparisons.vsWithoutFresh.gain - 1 / 3) < 1e-10);
    assert.deepEqual(check.comparisons.swapLoss.byDraw, [1, 1]);
    for (const group of [check.visible, check.hidden]) {
      const net = group.information.gain + group.retuning.gain - group.delayCost.gain;
      assert.equal(net, group.scores.L - group.scores.E);
    }
  }
});

test("draws and opponents remain inside paired opening-seed clusters", () => {
  const rows = [1, 2, 3, 4].flatMap((seed) =>
    [0, 1].flatMap((draw) => [1, 2, 3].map((v) => ({ seed, draw, x: draw ? seed : -seed }))),
  );
  assert.deepEqual(
    contrast(rows, (p) => p.x),
    { gain: 0, ci95: [0, 0], byDraw: [-2.5, 2.5] },
  );
});

test("validation rejects leaked switches, wrong futures, split edits and bad goal margins", () => {
  const data = fixture();
  validate(data);
  const corrupt = (i, edit) => {
    const rows = data.rows.slice();
    rows[i] = structuredClone(rows[i]);
    edit(rows[i]);
    return () => validate({ ...data, rows });
  };
  assert.throws(
    corrupt(2, (r) => r.views[1].horse++),
    /Hidden switch/,
  );
  const i = data.rows.findIndex((r) => r.draw === 1);
  assert.throws(
    corrupt(i, (r) => r.views[0].horse++),
    /Future stream/,
  );
  assert.throws(
    corrupt(0, (r) => r.futureSeed++),
    /scenario/,
  );
  assert.throws(
    corrupt(0, (r) => (r.split = "check")),
    /scenario/,
  );
  assert.throws(
    corrupt(0, (r) => (r.views[2].opponent = 1)),
    /public/,
  );
  assert.throws(
    corrupt(0, (r) => r.stay.margin++),
    /qualified/,
  );
  assert.throws(corrupt(1, (r) => (r.alternatives[0][0].orders = 5)));
  for (const split of ["screen", "check", "shifted"])
    assert.throws(() => train(data.rows, split), /training/);
  const noRead = new Proxy(
    { split: "check" },
    {
      get(obj, k) {
        assert.equal(k, "split");
        return obj[k];
      },
    },
  );
  const fit = data.rows.filter((r) => r.split === "fit");
  assert.deepEqual(train(fit, "fit"), train([...fit, noRead], "fit"));
});

test("the deployed policy uses no report on the intermediate turn", () => {
  const model = train(fixture().rows, "fit");
  const trap = new Proxy(
    {},
    {
      get() {
        throw Error("Observation accessed");
      },
    },
  );
  assert.equal(decide(model, 47, trap), "wait");
  assert.throws(() => decide(model, 65, trap), /Past/);
});

test("training is independent of evaluation and live choices match their archived outcomes", () => {
  const archive = require("./window-v1.json");
  validate(archive);
  for (const split of ["fit", "replicate"]) {
    const model = train(archive.rows, split);
    assert.deepEqual(
      model,
      train(
        archive.rows.filter((r) => r.split === split),
        split,
      ),
    );
    const firstTrio = archive.rows.filter((r) => r.split === "check").slice(0, 3);
    for (const row of firstTrio) {
      const p = evaluate(row, model);
      const seen = [];
      const actual = live(row, (turn, view) => {
        seen.push(turn);
        assert.deepEqual(view, row.views[TURNS.indexOf(turn)]);
        return decide(model, turn, view);
      });
      assert.deepEqual(seen, p.waits ? [38, 47, 56] : [38]);
      assert.deepEqual(actual, { turn: p.waits ? 56 : 38, plan: p.plan, outcome: p.y.conditional });
    }
  }
});

test("the hindsight ceiling can branch only after a public report differs", () => {
  const rows = fixture().rows.slice(0, 3);
  assert.equal(historyCeiling(rows, [0]), 2 / 3);
  assert.equal(historyCeiling(rows, [0, LATE]), 1);
  // The two hidden opponents on distinct seeds give the same late report,
  // so even knowing every label cannot justify a distinct decision.
  rows[2].seed += 1;
  rows[2].views[LATE] = rows[1].views[LATE];
  assert.equal(historyCeiling(rows, [0, LATE]), 2 / 3);
  // If there was a distinguishing intermediate report, memory can use it.
  rows[2].views[1] = { ...rows[1].views[1], horse: 4 };
  assert.equal(historyCeiling(rows, [0, 1, LATE]), 1);
  assert.throws(() => historyCeiling(rows, [2, 0]), /increasing/);
});

test("reproduce the observed information gain and the failed timing comparison", () => {
  const result = report(require("./window-v1.json"));
  assert.equal(result.continuations, 7392);
  assert.deepEqual(result.replicated, { timing: false, reversal: false, information: true });
  assert.deepEqual(result.hindsight, { endpoints: 362.5 / 384, allDates: 379 / 384 });
  for (const run of [result.fit, result.replicate]) {
    assert.equal(run.model.bestIndex, 0);
    assert.equal(run.check.seeds, 64);
    assert.equal(run.check.games, 384);
    assert.equal(run.shifted.seeds, 32);
    assert.deepEqual(run.check.outcomes.fixed.wdl, [335, 20, 29]);
    assert.equal(run.check.scores.fixed, run.check.scores.bound38);
    assert.equal(run.check.visible.waits, 0);
    assert.equal(run.check.visible.delayCost.gain, 87 / 128);
    assert(run.check.comparisons.vsFixed.ci95[0] < 0);
    assert(run.check.comparisons.vsFixed.ci95[1] > 0);
    assert(run.check.comparisons.newEvidence.ci95[0] > 0);
    assert(run.shifted.comparisons.newEvidence.gain < 0);
  }
});
