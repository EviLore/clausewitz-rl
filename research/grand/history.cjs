// Reconstruct public histories only on the two old training panels.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const pair = require("./pair-run.cjs");
const position = require("./position-run.cjs");
const { FAMILIAR, NOVEL, DATES } = require("./position-game.cjs");
const { fit: original } = require("./pair-report.cjs");
const { validate, panel, passed } = require("./position-report.cjs");
const { score } = require("./assignment-screen.cjs");
const { contrast } = require("./assignment-report.cjs");

const panels = ["fit", "replicate"];
const training = (row) => panels.includes(row.split);

function validateHistory(history, current) {
  assert.equal(history.length, 10);
  for (const h of history) {
    assert.deepEqual(Object.keys(h).sort(), ["contacts", "due", "pending"]);
    assert(Object.values(h).every((x) => Number.isInteger(x) && x >= 0));
    assert(h.due <= h.pending);
  }
  assert.equal(history[9].contacts, current);
}

function histories(rows, old) {
  assert.equal(rows.length, old.length);
  return rows.map(({ early, branches, ...job }, i) => {
    const { branches: prior, ...opening } = old[i];
    assert.deepEqual({ ...job, early }, opening);
    for (const id of [0, 1]) {
      const { late, outcomes, history } = branches[id];
      assert.deepEqual({ late, outcomes }, prior[id], "Replay changed the paired study");
      validateHistory(history, late.contacts);
      assert.equal(history[0].contacts, early.contacts);
    }
    return { ...job, history: branches[1].history };
  });
}

async function replay(file) {
  if (!file || fs.existsSync(file)) throw Error("Use --replay with a fresh file");
  const list = pair.jobs().filter(training);
  assert.equal(list.length, 96);
  const sources = position.sources();
  const replayed = await position.collect(list, 2);
  assert.deepEqual(position.sources(), sources, "Simulation changed during replay");
  const rows = histories(replayed, require("./pair-v1.json").rows.filter(training));
  fs.writeFileSync(
    file,
    '{"sources":' +
      JSON.stringify(sources) +
      ',"rows":[\n' +
      rows.map((r) => JSON.stringify(r)).join(",\n") +
      "\n]}\n",
    { flag: "wx" },
  );
}

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const keyed = (keys, fn) => Object.fromEntries(keys.map((k) => [k, fn(k)]));

function features(history) {
  const view = (lag) => history[9 - lag];
  const x = { current: view(0).contacts };
  const lags = [1, 3, 5, 9];
  for (const lag of lags) x["lag" + lag] = view(lag).contacts;
  for (const lag of lags) x["change" + lag] = x.current - view(lag).contacts;
  for (const key of ["pending", "due"]) {
    for (const lag of [0, ...lags]) x[key + lag] = view(lag)[key];
    x[key + "Sum"] = history.reduce((s, h) => s + h[key], 0);
  }
  return x;
}

function choose(model, x) {
  if (model.fixed != null) return model.fixed;
  assert(Number.isInteger(x[model.feature]));
  return x[model.feature] <= model.threshold ? model.low : model.high;
}

// Enumeration order breaks ties, so an added feature must strictly improve
// the training score to displace a simpler policy.
function fit(examples) {
  const stats = {};
  const best = (a, b) => (!a || (b && b.fitScore > a.fitScore) ? b : a);
  const assess = (rule) => ({
    ...rule,
    fitScore: mean(examples.map(({ x, outcomes }) => score(outcomes[choose(rule, x)]))),
  });
  let current = best(assess({ fixed: 0 }), assess({ fixed: 4 }));
  let past = null,
    delivery = null;
  const groups = Object.values(Object.groupBy(examples, (e) => e.x.current));
  for (const feature of Object.keys(examples[0].x)) {
    const unique = (rows) => new Set(rows.map(({ x }) => x[feature]));
    const values = [...unique(examples)].sort((a, b) => a - b);
    stats[feature] = {
      values,
      variesAtFixedCount: groups.some((g) => unique(g).size > 1),
    };
    let candidate = null;
    for (let i = 1; i < values.length; i++) {
      const threshold = Math.floor((values[i - 1] + values[i]) / 2);
      for (const low of [0, 4])
        candidate = best(candidate, assess({ feature, threshold, low, high: 4 - low }));
    }
    if (feature === "current") current = best(current, candidate);
    else if (/^(lag|change)/.test(feature)) past = best(past, candidate);
    else delivery = best(delivery, candidate);
  }
  const contacts = best(current, past);
  const models = { current, contacts, orders: best(contacts, delivery) };
  if (past) models.pastOnly = past;
  if (delivery) models.deliveryOnly = delivery;
  return { stats, models };
}

function train(archive) {
  const old = require("./pair-v1.json").rows.filter(training);
  const jobs = pair.jobs().filter(training);
  assert.deepEqual(
    archive.rows.map(({ history, ...job }) => job),
    jobs,
  );
  const examples = archive.rows.map(({ history, split }, i) => {
    const { early, branches, ...job } = old[i];
    assert.deepEqual(job, jobs[i]);
    validateHistory(history, branches[1].late.contacts);
    assert.equal(history[0].contacts, early.contacts);
    return { split, x: features(history), outcomes: branches[1].outcomes };
  });
  return keyed(panels, (key) => {
    const result = fit(examples.filter((r) => r.split === key));
    const { rule, fitScore } = original(
      old.filter((r) => r.split === key),
      1,
    );
    assert.deepEqual(result.models.current, { feature: "current", ...rule, fitScore });
    return result;
  });
}

function evaluate(rows, models) {
  const names = Object.keys(models);
  const plays = rows.map(({ seed, draw, branches }) => {
    const x = features(branches[1].history);
    const actions = keyed(names, (k) => choose(models[k], x));
    const values = keyed(names, (k) => score(branches[1].outcomes[actions[k]]));
    return { seed, draw, actions, values };
  });
  function difference(a, b) {
    return {
      changed: plays.filter((p) => p.actions[a] !== p.actions[b]).length,
      ...contrast(plays, (p) => p.values[a] - p.values[b]),
    };
  }
  const comparisons = keyed(names.slice(1), (k) => difference(k, "current"));
  comparisons.ordersMinusContacts = difference("orders", "contacts");
  return {
    games: rows.length,
    score: keyed(names, (k) => mean(plays.map((p) => p.values[k]))),
    comparisons,
  };
}

function report(history, positions) {
  const fits = train(history);
  assert.deepEqual(history.sources, positions.sources, "Replay and evaluation engines differ");
  validate(positions);
  const mixtures = { familiar: FAMILIAR, novel: NOVEL };
  const results = keyed(Object.keys(mixtures), (mix) =>
    keyed(DATES, (date) => {
      const rows = panel(positions.rows, mixtures[mix], date);
      const scores = keyed(panels, (k) => evaluate(rows, fits[k].models));
      const improved = keyed(["contacts", "orders", "ordersMinusContacts"], (name) =>
        panels.every((k) => passed(scores[k].comparisons[name])),
      );
      return { ...scores, improved };
    }),
  );
  return { fits, results };
}

if (require.main === module && process.argv[2] === "--replay")
  replay(process.argv[3]).catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
else if (require.main === module) {
  const history = require("./history-train.json");
  const result =
    process.argv[2] === "--train"
      ? train(history)
      : report(
          history,
          JSON.parse(fs.readFileSync(process.argv[2] || __dirname + "/position-v1.json", "utf8")),
        );
  console.log(JSON.stringify(result, (k, v) => (typeof v === "number" ? +v.toFixed(6) : v), 2));
}
module.exports = { histories, features, choose, fit, train, evaluate, report };
