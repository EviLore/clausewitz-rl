// Summarize completed runs without launching simulations.
const assert = require("node:assert/strict");
const read = (k) => require("./universal-" + k + ".json");
const count = (rows, test) => rows.filter(test).length;
const record = (rows, key = "winner") =>
  [0, -1, 1].map((w) => count(rows, (r) => r[key] === w)).join("/");
const opponents = ["staff", "protect", "recover", "historical"];
const games = opponents.flatMap(read);
const paired = games.filter((r) => ["protect", "recover"].includes(r.policy));
assert.equal(games.length, 576);
assert.equal(paired.length, 384);
for (const rows of [games, paired]) {
  const standing = rows.filter((r) => !r.collapse);
  assert.ok(
    rows.every((r) => (r.collapse ? r.old === r.winner : r.winner === -1 || r.score[r.winner] > 0)),
  );
  console.log({
    games: rows.length,
    bothStanding: standing.length,
    changed: count(standing, (r) => r.old !== r.winner),
    reversed: count(standing, (r) => r.old !== r.winner && r.old >= 0 && r.winner >= 0),
    standingV5: record(standing, "old"),
    standingLive: record(standing),
  });
}
console.log("France W/D/L");
for (const opponent of opponents) {
  for (const policy of ["protect", "recover"]) {
    const rows = paired.filter((r) => r.opponent === opponent && r.policy === policy);
    assert.deepEqual(
      rows.map((r) => r.seed),
      Array.from({ length: 48 }, (_, i) => 9001 + i),
    );
    console.log(
      opponent,
      policy,
      record(rows, "old"),
      "->",
      record(rows),
      "collapse",
      count(rows, (r) => r.collapse),
    );
  }
}
for (const batch of ["window", "response"]) {
  const rows = read(batch);
  const hold = rows.filter((r) => r.resume === null);
  for (const resume of new Set(rows.map((r) => r.resume))) {
    const group = rows.filter((r) => r.resume === resume);
    assert.deepEqual(
      group.map((r) => r.seed),
      Array.from({ length: 48 }, (_, i) => 10001 + i),
    );
    console.log(
      batch,
      resume ?? "hold",
      record(group),
      "different orders",
      count(group, (r) => r.changed !== null),
      "changed result",
      count(group, (r, i) => r.winner !== hold[i].winner),
      "0–0 draws",
      count(group, (r) => r.winner === -1 && r.score.every((n) => n === 0)),
    );
  }
}
for (const site of ["waterloo", "austerlitz", "leipzig"]) {
  const rows = read("maps").filter((r) => r.site === site);
  console.log(
    site,
    record(rows),
    "collapse",
    count(rows, (r) => r.collapse),
  );
}
for (const key of ["audit", "fresh"]) {
  const { counts, pairs } = read(key);
  console.log(
    key,
    counts,
    "France wins",
    Object.entries(pairs)
      .filter(([, p]) => p.france)
      .map(([k, p]) => [k, p.france]),
  );
}
