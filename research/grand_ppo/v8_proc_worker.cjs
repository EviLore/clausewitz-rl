// Additive procedural-capable persistent worker for Grand ExIt v8.
// Identical JSON-line protocol to docs/grand/worker.cjs, dynamically registering `proc_*`
// theaters into GrandAtlas before Campaign creation without modifying docs/grand/*.
'use strict';

const { Campaign } = require('../../docs/grand/engine.js');
const { ensureTheaterRegistered } = require('./v8_proc_maps.cjs');
const readline = require('node:readline');

let game, side;
function check(s) {
  if (![0, 1].includes(s)) throw Error('Invalid seat');
  return s;
}

function request(r) {
  if (r.op === 'reset' || r.op === 'restore') {
    const seat = check(r.side ?? 0);
    const siteName = r.op === 'reset' ? r.config?.site : r.state?.config?.site;
    if (typeof siteName === 'string' && siteName.startsWith('proc_')) {
      ensureTheaterRegistered(siteName);
    }
    const next = r.op === 'reset' ? new Campaign(r.config) : Campaign.restore(r.state);
    game = next;
    side = seat;
    const { tiles, spec, site } = game.map;
    return {
      observation: game.view(side),
      terrain: {
        site,
        tiles,
        metresPerHex: game.map.geo?.pitch,
        landmarks: game.map.geo?.sites,
        limit: spec.limit,
        target: spec.target,
      },
    };
  }
  if (!game) throw Error('Reset the game first');
  if (r.op === 'save') return game.save();
  if (r.op === 'view') return game.view(check(r.side ?? side));
  if (r.op !== 'step') throw Error('Unknown request');
  const old = game.plans.slice();
  const issued = [[], []];
  try {
    for (const [s, orders] of [
      [side, r.orders],
      [1 - side, r.opponent],
    ]) {
      const before = game.plans[s].length;
      if (orders === 'staff') game.delegate(s);
      else if (orders === 'historical') game.historicalOrders(s);
      else if (Number.isInteger(orders?.focus)) game.delegate(s, orders.focus, orders.at);
      else {
        if (!Array.isArray(orders)) throw Error('Expected orders or staff');
        for (const order of orders) game.plan(s, order);
      }
      issued[s] = game.plans[s].slice(before).map((p) => ({ ...p }));
    }
  } catch (e) {
    game.plans = old;
    throw e;
  }
  game.step();
  const reward = game.done && game.winner !== -1 ? (game.winner === side ? 1 : -1) : 0;
  return { observation: game.view(side), reward, done: game.done, issued };
}

readline.createInterface({ input: process.stdin }).on('line', (line) => {
  try {
    console.log(JSON.stringify({ result: request(JSON.parse(line)) }));
  } catch (e) {
    console.log(JSON.stringify({ error: e.message }));
  }
});
