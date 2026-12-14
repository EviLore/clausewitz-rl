// Summarize paired runs and check that the UI observer, audit and rerun agree.
const assert = require("node:assert/strict");
const read = (k) => require("./phase2-" + k + ".json");
const count = (r, f) => r.filter(f).length;
function mean(r, f) {
  return +(r.reduce((n, x) => n + f(x), 0) / r.length).toFixed(1);
}
const record = (r) => [0, -1, 1].map((w) => count(r, (x) => x.winner === w)).join("/");
function summarize(k, r) {
  const crisis = r.filter((x) => x.critical);
  const breaks = r.filter((x) => x.broken[0]);
  console.log(
    k,
    record(r),
    "broke",
    breaks.length,
    "first critical",
    crisis.length,
    crisis.length
      ? ["turn", "health", "fatigue", "morale", "empty"]
          .map(
            (label, j) =>
              label +
              " " +
              mean(crisis, (x) => x.critical[["t", "hp", "fatigue", "morale", "unsupplied"][j]]),
          )
          .join(", ")
      : "",
    "empty10",
    mean(r, (x) => x.unsupplied10),
    "pressTurns",
    mean(r, (x) => x.postWarning),
  );
}
function checkSeeds(r, start, n) {
  assert.deepEqual(
    r.map((x) => x.seed),
    Array.from({ length: n }, (_, i) => start + i),
  );
}
for (const site of ["waterloo", "austerlitz", "leipzig"]) {
  const old = require("./universal-maps.json").filter((r) => r.site === site);
  for (const kind of ["old", site === "waterloo" ? "staff" : "supply", "mechanics", "live", "check"]) {
    const rows = read(site + "-" + kind);
    if (kind === "check") checkSeeds(rows, 18001, 32);
    else checkSeeds(rows, 10001, 24);
    if (kind === "old")
      rows.forEach((x, i) => {
        for (const key of ["turn", "winner", "score"]) assert.deepEqual(x[key], old[i][key]);
      });
    summarize(site + " " + kind, rows);
  }
}
const audit = ["audit", "fresh"]
  .flatMap((k) => read(k).rows)
  .filter((x) => x.condition === "reference" && x.seed !== 1815 && x.seed !== 1);
for (const k of ["historical-old", "noCheck", "noTruce", "historical-live", "historical-check"]) {
  const r = read(k);
  if (k === "historical-check") checkSeeds(r, 18001, 32);
  else
    assert.deepEqual(
      r.map((x) => x.seed),
      audit.map((x) => x.seed),
    );
  console.log(
    k,
    record(r),
    "ridge",
    count(r, (x) => x.arrived),
    "fallback",
    count(r, (x) => x.repulsed),
    "collapse",
    count(r, (x) => x.broken[0]),
    "blocked only",
    count(r, (x) => x.blocked && !x.repulsed),
  );
  for (const [i, x] of r.entries()) {
    if (x.repulsed) {
      assert.ok(x.repulsed.turn >= x.arrived && x.repulsed.from !== x.repulsed.to);
      assert.ok(!x.broken[0] || x.repulsed.turn < x.broken[0]);
    }
    if (k === "historical-live") {
      assert.deepEqual(x.repulsed, audit[i].guard.repulsed);
      assert.deepEqual(x.broken, audit[i].broken);
      assert.deepEqual(x.score, audit[i].strategic);
    }
  }
}
console.log(
  "strict",
  count(audit, (x) => x.strict),
  "retreat",
  count(audit, (x) => x.checks.retreat),
);
for (const policy of ["protect", "recover", "split"]) {
  const r = read(policy === "split" ? "opening" : "paired").filter((x) => x.policy === policy);
  for (const opponent of new Set(r.map((x) => x.opponent))) {
    const games = r.filter((x) => x.opponent === opponent);
    if (policy === "split") checkSeeds(games, 18001, 32);
    else checkSeeds(games, 9001, 48);
    console.log(policy, opponent, record(games));
  }
}
