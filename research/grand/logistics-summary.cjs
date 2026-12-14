// Check matched comparisons before displaying the two follow-up policies.
const assert = require("node:assert/strict");
const count = (rows, predicate) => rows.filter(predicate).length;
const win = (r) => r.winner === 0;
const raw = (r) => r.raw[0] > r.raw[1];
const secured = (r) => r.sides[0].control > r.sides[1].control;
const field = (r) => r.sides[0].field > r.sides[1].field;
const report = [];
for (const opponent of ["staff", "protect", "recover", "historical"]) {
  const rows = require("./logistics-recovery-" + opponent + ".json");
  const pairs = ["protect", "recover"].map((policy) => rows.filter((r) => r.policy === policy));
  const [before, after] = pairs;
  for (const group of pairs) {
    assert.deepEqual(
      group.map((r) => r.seed),
      Array.from({ length: 48 }, (_, i) => 9001 + i),
    );
    assert.ok(group.every((r) => r.opponent === opponent));
  }
  assert.deepEqual(
    before.map((r) => r.switches.France),
    after.map((r) => r.switches.France),
  );
  const wins = after.filter(win);
  report.push({
    opponent,
    hold: count(before, win),
    regroup: wins.length,
    draws: count(after, (r) => r.winner === -1),
    gained: count(after, (r, i) => win(r) && !win(before[i])),
    lost: count(after, (r, i) => !win(r) && win(before[i])),
    anySecured: count(wins, (r) => r.sides[0].control > 0),
    rawLead: count(wins, raw),
    securedLead: count(wins, secured),
    bothLead: count(wins, (r) => field(r) && secured(r)),
    allLead: count(wins, (r) => raw(r) && field(r) && secured(r)),
    supplyEvents: count(after, (r) => r.hq || r.entry || r.empty),
    frenchBreaks: count(after, (r) => r.broken[0] !== null),
  });
}
console.table(report);
