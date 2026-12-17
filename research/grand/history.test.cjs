const assert = require("node:assert/strict");
const test = require("node:test");
const { histories, features, fit, train, evaluate } = require("./history.cjs");

function trace() {
  return Array.from({ length: 10 }, (_, i) => ({
    contacts: 2 * i,
    pending: 9 - i,
    due: i % 2 ? 0 : 1,
  }));
}

test("French history uses fixed lags from turn 38 and includes all ten delivery counts", () => {
  const x = features(trace());
  assert.equal(Object.keys(x).length, 21);
  assert.deepEqual([x.current, x.lag1, x.lag3, x.lag5, x.lag9], [18, 16, 12, 8, 0]);
  assert.deepEqual([x.change1, x.change3, x.change5, x.change9], [2, 6, 10, 18]);
  assert.deepEqual([x.pending0, x.pending9, x.due5, x.pendingSum, x.dueSum], [0, 9, 1, 45, 5]);
});

test("strict training improvements admit a history feature and simpler rules win ties", () => {
  const rows = [0, 1, 2, 3].map((i) => ({
    x: { current: 1, lag1: i, pending0: i },
    outcomes: { 0: { winner: +(i < 2) }, 4: { winner: +(i >= 2) } },
  }));
  let { models, stats } = fit(rows);
  assert.equal(models.current.fixed, 0);
  assert.equal(models.contacts.feature, "lag1");
  assert.equal(models.contacts.threshold, 1);
  assert.deepEqual(models.orders, models.contacts);
  assert.equal(stats.lag1.variesAtFixedCount, true);
  assert.equal(models.deliveryOnly.fitScore, 1);
  for (const r of rows) r.x.lag1 = 0;
  models = fit(rows).models;
  assert.equal(models.pastOnly, undefined);
  assert.deepEqual(models.contacts, models.current);
  assert.equal(models.orders.feature, "pending0");
  for (const r of rows) r.x.current = r.x.pending0;
  assert.equal(fit(rows).models.orders.feature, "current");
});

test("replay must match both starts and both endings, with no private fields kept", () => {
  const old = require("./pair-v1.json").rows.slice(0, 1);
  const copy = structuredClone(old);
  for (const b of Object.values(copy[0].branches)) {
    b.history = trace();
    b.history[0].contacts = copy[0].early.contacts;
    b.history[9].contacts = b.late.contacts;
    b.arrived = 4;
  }
  const [row] = histories(copy, old);
  assert.deepEqual(row.history, copy[0].branches[1].history);
  assert(!("branches" in row));
  copy[0].branches[0].outcomes[4].margin++;
  assert.throws(() => histories(copy, old), /Replay changed/);
});

test("paired intervals resample whole openings and report both future effects", () => {
  const rows = [1, 2].flatMap((seed) =>
    [0, 1].map((draw) => ({
      seed,
      draw,
      branches: {
        1: { history: trace(), outcomes: { 0: { winner: draw }, 4: { winner: 1 - draw } } },
      },
    })),
  );
  const models = { current: { fixed: 0 }, contacts: { fixed: 4 }, orders: { fixed: 4 } };
  const { comparisons } = evaluate(rows, models);
  assert.deepEqual(comparisons.contacts, { changed: 4, gain: 0, byDraw: [-1, 1], ci95: [0, 0] });
  assert.equal(comparisons.ordersMinusContacts.changed, 0);
});

test("the archived histories reproduce both current cutoffs and reject check rows", () => {
  const archive = require("./history-train.json");
  const result = train(archive);
  assert.equal(archive.rows.length, 96);
  assert.equal(result.fit.models.current.threshold, 22);
  assert.equal(result.replicate.models.current.threshold, 23);
  assert.deepEqual(result.fit.models.current, result.fit.models.contacts);
  assert.deepEqual(result.replicate.models.pastOnly, result.replicate.models.contacts);
  for (const [key, threshold] of [
    ["fit", -8],
    ["replicate", -7],
  ]) {
    const { models, stats } = result[key];
    assert.equal(models.pastOnly.feature, "change9");
    assert.equal(models.pastOnly.threshold, threshold);
    assert.deepEqual(models.contacts, models.orders);
    assert.equal(models.deliveryOnly, undefined);
    assert.equal(Object.values(stats).filter((s) => s.variesAtFixedCount).length, 8);
  }
  for (const row of archive.rows)
    row.history.forEach((h, i) => {
      assert.equal(h.pending, Number(i === 1));
      assert.equal(h.due, h.pending);
    });
  const copy = structuredClone(archive);
  copy.rows[0].split = "check";
  assert.throws(() => train(copy));
  const invalid = structuredClone(archive);
  invalid.rows[0].history[9].contacts++;
  assert.throws(() => train(invalid));
});
