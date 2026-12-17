const assert = require("node:assert/strict");
const test = require("node:test");
const { Campaign } = require("../../docs/grand/engine.js");
const { FAMILIAR, NOVEL, coalition, seat, simulate } = require("./position-game.cjs");
const { jobs, collect, sources } = require("./position-run.cjs");
const { MODELS, validate, report, hiddenReversal, timing, passed } = require("./position-report.cjs");
const near = (a, b) => assert(Math.abs(a - b) < 1e-10, a + " != " + b);

test("every seed and continuation is fresh with opponents paired within both draws", () => {
  const window = require("./window-run.cjs");
  const earlier = [
    ...require("./review-scatter.cjs").scatteredJobs(),
    ...window.jobs([window.SCREEN, ...require("./window-panels.json")]),
    ...["screen", "train", "test"].flatMap((s) => require("./assignment-run.cjs").design(s)),
    ...require("./pair-run.cjs").jobs(),
    ...require("./adaptive-run.cjs").design(require("./adaptive-v1.json").config),
  ];
  const old = new Set(earlier.flatMap((r) => [r.seed, ...(r.futureSeeds || [r.futureSeed])]));
  const list = jobs(),
    streams = new Set(list.flatMap((r) => [r.seed, r.futureSeed]));
  assert.equal(streams.size, 288);
  for (const s of streams) assert(s >= 1000000 && !old.has(s));
  assert.equal(list.length, 2112);
  for (const rows of Object.values(Object.groupBy(list, (r) => r.seed))) {
    assert.equal(rows.length, 22);
    for (const draw of [0, 1]) {
      const group = rows.filter((r) => r.draw === draw);
      assert.equal(new Set(group.map((r) => r.futureSeed)).size, 1);
      assert.equal(group.filter((r) => r.opponent === "staff").length, 1);
      for (const t of [33, 29])
        assert.deepEqual(
          group.filter((r) => r.switchTurn === t && r.opponent !== "staff").map((r) => r.opponent),
          [...FAMILIAR.slice(1), ...NOVEL],
        );
    }
  }
});

test("the cutoffs and fixed actions are exactly those fitted on the earlier pair archive", () => {
  const { fit } = require("./pair-report.cjs");
  const old = require("./pair-v1.json");
  for (const [id, split] of [
    ["A", "fit"],
    ["B", "replicate"],
  ]) {
    for (const arm of Object.values(MODELS[id])) {
      const { fitScore, ...previous } = fit(
        old.rows.filter((r) => r.split === split),
        arm.first,
      );
      assert.deepEqual(arm, previous);
    }
  }
});

test("the reserve responds only to public control and the feint reverses after six turns", () => {
  const g = new Campaign({ site: "waterloo", seed: 188021 });
  const view = g.view(1);
  for (const name of [...FAMILIAR, ...NOVEL])
    assert.deepEqual(coalition(seat(g, 1), name, 1), coalition(view, name, 1));
  view.turn = 32;
  assert.deepEqual(coalition(view, "press", 33), { manual: [], assigned: [] });
  const farm = view.goals[1];
  for (view.turn = 33; view.turn <= 38; view.turn++)
    assert.deepEqual(coalition(view, "feint", 33), coalition(view, "rear", 33));
  assert.deepEqual(coalition(view, "feint", 33), coalition(view, "press", 33));
  const reserve = coalition(view, "reserve", 33);
  assert.equal(reserve.manual.length, 5);
  assert(reserve.manual.every((o) => o.mode === "reserve" && o.target === -1));
  farm.owner = 0;
  const c = view.corps.find((c) => c.number === 3);
  c.order = { mode: "march", target: farm.i };
  const attack = coalition(view, "reserve", 33);
  assert.equal(attack.manual.length, 5);
  assert(attack.manual.every((o) => o.mode === "press" && o.target === farm.i));
  c.order = { mode: "press", target: farm.i };
  assert.equal(coalition(view, "press", 33).manual.length, 4);
  assert(coalition(view, "press", 33).assigned.includes(c.id));
  c.pending = { mode: "reserve", target: -1 };
  farm.owner = 1;
  assert.equal(coalition(view, "reserve", 33).manual.length, 4);
});

test("familiar branches match the old simulator and the worker replay keeps the hidden reversal invisible", async () => {
  const job = { seed: 188022, draw: 0, futureSeed: 188023, switchTurn: 33, opponent: "rear" };
  const [rear, feint] = await collect([job, { ...job, opponent: "feint" }], 2);
  const prior = require("./assignment-game.cjs").simulate(job, [0, 1], () => [0, 4]);
  assert.deepEqual(rear.early, prior.early);
  for (const id of [0, 1]) {
    const { history, viewHash, arrived, issued, ...branch } = rear.branches[id];
    assert.deepEqual(branch, prior.branches[id]);
    assert.equal(viewHash, feint.branches[id].viewHash);
    assert.deepEqual(history, feint.branches[id].history);
    assert(arrived > 0 && arrived <= issued);
  }
  assert.throws(() => simulate({ ...job, switchTurn: 28 }), /Invalid/);
  await assert.rejects(collect([job], 0), /workers/);
});

test("a shared destination has a cost only if the two invisible opponents strictly disagree", () => {
  const pair = (opponent, a, b) => ({
    seed: 1,
    draw: 0,
    futureSeed: 2,
    opponent,
    switchTurn: 33,
    branches: {
      1: { viewHash: "same", outcomes: { 0: { winner: a }, 4: { winner: b } } },
    },
  });
  const rows = [pair("rear", 1, 0), pair("feint", 0, 1)];
  const clash = hiddenReversal(rows, 1);
  assert.equal(clash.conflicts, 1);
  assert.equal(clash.shared, 0.5);
  assert.equal(clash.separate, 1);
  assert.equal(clash.gap.gain, 0.5);
  rows[1] = pair("feint", 0, 0);
  assert.equal(hiddenReversal(rows, 1).gap.gain, 0);
  rows[1].branches[1].viewHash = "different";
  assert.throws(() => hiddenReversal(rows, 1));
  assert(!passed({ ci95: [0, 1], byDraw: [1, 1] }));
  assert(!passed({ ci95: [0.1, 1], byDraw: [1, 0] }));
});

test("saved paired contrasts add up under both action transplants and date matching", () => {
  const archive = require("./position-v1.json");
  assert.deepEqual(archive.sources, sources());
  const r = report(archive);
  assert.equal(r.openings, 96);
  assert.deepEqual(r.cost, { continuations: 8448, steps: 696960 });
  for (const panel of [r.familiar, r.novel])
    for (const fit of ["A", "B"]) {
      const [five, nine] = [33, 29].map((t) => panel.dates[t][fit]);
      near(panel.interaction[fit].gain, five.splitMinusJoint.gain - nine.splitMinusJoint.gain);
      for (const stats of [five, nine]) {
        const d = stats.diagnostic;
        near(d.countEffect.gain + d.cutoffEffect.gain, d.changeCorrection.gain);
        near(d.changeStart.gain + d.changeCorrection.gain, stats.splitMinusJoint.gain);
        near(d.startAtSplitAction.gain + d.correctionAtJointStart.gain, stats.splitMinusJoint.gain);
        for (const arm of [stats.split, stats.joint])
          assert.equal(
            arm.wdl.reduce((x, y) => x + y),
            576,
          );
      }
      near((r.redirectsOnly[fit].interaction.gain * 2) / 3, r.familiar.interaction[fit].gain);
    }
  assert.deepEqual(timing(archive.rows, ["staff"], MODELS.A).ci95, [0, 0]);
  const rows = archive.rows.slice();
  const i = rows.findIndex((r) => r.opponent === "feint" && r.switchTurn === 33);
  rows[i] = structuredClone(rows[i]);
  rows[i].branches[1].viewHash = "0".repeat(64);
  assert.throws(() => validate({ rows }), /before the feint/);
});
