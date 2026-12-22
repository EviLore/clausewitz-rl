// Additive zero-prior procedural 64x64 theater generator for Grand ExIt v8 multi-theater training.
// Registers procedural specs into GrandAtlas.sites / pilotSites in memory at runtime without
// modifying any file under docs/grand/ (preserving downstream vendor/SHA256SUMS byte-for-byte).
//
// Strictly disjoint theater seed ranges:
//   - Training theaters:   5101..5499 (river-line 51xx, twin-ridges 52xx, crossroads-fort 53xx, valley-corridor 54xx)
//   - Validation theaters: 6101..6499
//   - Clausewitz benchmark dev/holdout panels (NEVER used in training): 7100..7499
'use strict';

const { createHash } = require('node:crypto');
const atlasMod = require('../../docs/grand/atlas.js');

const PROCEDURAL_VERSION = 'proc-theater-v1';
const ARCHETYPES = ['river-line', 'twin-ridges', 'crossroads-fort', 'valley-corridor'];
const WEATHERS = ['Fair', 'Cloud', 'Mist', 'Rain'];
const LIMITS = [96, 108, 120];
const VALUE_PATTERNS = [
  [4, 2, 2, 1, 1],
  [3, 3, 2, 1, 1],
  [3, 2, 2, 2, 1],
  [2, 2, 2, 2, 2],
];

function makeRng(seed, salt = PROCEDURAL_VERSION) {
  let step = 0;
  return () => {
    const h = createHash('sha256').update(`${salt}:${seed}:${step++}`).digest();
    return h.readUInt32BE(0) / 2 ** 32;
  };
}

const rInt = (rng, lo, hi) => lo + Math.floor(rng() * (hi - lo + 1));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, Math.round(v)));

function generateTheaterSpec(theaterSeed, { archetype = null, weather = null, limit = null } = {}) {
  if (!Number.isSafeInteger(theaterSeed) || theaterSeed < 1) {
    throw Error(`theaterSeed must be positive integer, got ${theaterSeed}`);
  }
  const rng = makeRng(theaterSeed);
  const arch = archetype ?? ARCHETYPES[Math.floor(rng() * ARCHETYPES.length)];
  if (!ARCHETYPES.includes(arch)) throw Error(`Unknown archetype ${arch}`);

  const chosenWeather = weather ?? WEATHERS[Math.floor(rng() * WEATHERS.length)];
  const chosenLimit = limit ?? LIMITS[Math.floor(rng() * LIMITS.length)];
  const vals = VALUE_PATTERNS[Math.floor(rng() * VALUE_PATTERNS.length)];

  const a01 = rInt(rng, 10, 20);
  const a02 = rInt(rng, a01 + 8, 38);
  const a11 = rInt(rng, 10, 20);
  const a12 = rInt(rng, a11 + 8, 38);

  const midY = rInt(rng, 29, 34);
  const leftX = rInt(rng, 14, 22);
  const centerX = rInt(rng, 29, 35);
  const rightX = rInt(rng, 42, 50);

  const southAnchorX = rInt(rng, 18, 46);
  const southAnchorY = rInt(rng, 42, 46);
  const northAnchorX = rInt(rng, 18, 46);
  const northAnchorY = rInt(rng, 17, 21);

  const g0 = [centerX, clamp(midY + rInt(rng, -2, 2), 26, 37)];
  const g1 = [leftX, clamp(midY + rInt(rng, -4, 4), 24, 39)];
  const g2 = [rightX, clamp(midY + rInt(rng, -4, 4), 24, 39)];
  const g3 = [northAnchorX, northAnchorY];
  const g4 = [southAnchorX, southAnchorY];

  const goals = [
    ['Sector 1', g0[0], g0[1], vals[0]],
    ['Sector 2', g1[0], g1[1], vals[1]],
    ['Sector 3', g2[0], g2[1], vals[2]],
    ['Sector 4', g3[0], g3[1], vals[3]],
    ['Sector 5', g4[0], g4[1], vals[4]],
  ];

  const towns = [
    ['Depot North', 32, 8],
    ['Depot South', 32, 55],
    ['Hamlet West', rInt(rng, 8, 14), rInt(rng, 24, 40)],
    ['Hamlet East', rInt(rng, 50, 56), rInt(rng, 24, 40)],
  ];

  const rivers = [];
  const ponds = [];
  const heights = [];
  const woods = [];

  if (arch === 'river-line') {
    const ry0 = clamp(midY + rInt(rng, -3, 3), 26, 37);
    const ry1 = clamp(midY + rInt(rng, -3, 3), 26, 37);
    const ry2 = clamp(midY + rInt(rng, -3, 3), 26, 37);
    rivers.push([[0, ry0], [leftX, g1[1]], [centerX, g0[1]], [rightX, g2[1]], [63, ry2]]);
    if (rng() > 0.4) {
      const fx = rng() > 0.5 ? rInt(rng, 50, 58) : rInt(rng, 6, 14);
      rivers.push([[fx, 0], [clamp(fx + rInt(rng, -4, 4), 4, 59), ry1]]);
    }
    heights.push([centerX, clamp(midY - 9, 14, 24), rInt(rng, 10, 15), rInt(rng, 3, 5)]);
    heights.push([centerX, clamp(midY + 9, 38, 49), rInt(rng, 10, 15), rInt(rng, 3, 5)]);
  } else if (arch === 'twin-ridges') {
    heights.push([leftX + 3, clamp(midY - 4, 20, 32), rInt(rng, 9, 14), rInt(rng, 4, 6)]);
    heights.push([rightX - 3, clamp(midY + 4, 32, 44), rInt(rng, 9, 14), rInt(rng, 4, 6)]);
    heights.push([centerX, midY, rInt(rng, 6, 9), rInt(rng, 3, 5)]);
    ponds.push([rInt(rng, 8, 15), rInt(rng, 46, 52), rInt(rng, 4, 6), rInt(rng, 2, 4)]);
    ponds.push([rInt(rng, 49, 56), rInt(rng, 12, 18), rInt(rng, 4, 6), rInt(rng, 2, 4)]);
  } else if (arch === 'crossroads-fort') {
    heights.push([g0[0], g0[1], rInt(rng, 10, 14), rInt(rng, 5, 7)]);
    const sx = rng() > 0.5 ? 10 : 53;
    rivers.push([[sx, 0], [clamp(sx + (sx < 32 ? 6 : -6), 6, 57), 32], [sx, 63]]);
  } else {
    ponds.push([rInt(rng, 8, 13), rInt(rng, 28, 36), rInt(rng, 5, 7), rInt(rng, 6, 9)]);
    ponds.push([rInt(rng, 51, 56), rInt(rng, 28, 36), rInt(rng, 5, 7), rInt(rng, 6, 9)]);
    rivers.push([[0, clamp(midY + 2, 28, 38)], [leftX, g1[1]], [rightX, g2[1]], [63, clamp(midY - 2, 26, 36)]]);
    heights.push([centerX, clamp(midY - 7, 16, 26), 12, 4]);
    heights.push([centerX, clamp(midY + 7, 38, 48), 12, 4]);
  }

  const nWoods = rInt(rng, 5, 7);
  for (let i = 0; i < nWoods; i++) {
    woods.push([rInt(rng, 7, 56), rInt(rng, 13, 50), rInt(rng, 3, 6), rInt(rng, 2, 4)]);
  }

  const roads = [
    [[32, 0], [32, 6], g3, g0, g4, [32, 57], [32, 63]],
    [[0, g1[1]], g1, g0, g2, [63, g2[1]]],
    [[4, 18], [11, 19], g3, [52, 18], [59, 18]],
    [[4, 45], [11, 45], g4, [52, 46], [59, 46]],
    [[32, 6], g1, [32, 57]],
    [[32, 6], g2, [32, 57]],
    [g3, g1, g4],
    [g3, g2, g4],
  ];

  const siteId = `proc_${arch.replace(/-/g, '_')}_${theaterSeed}`;
  const spec = {
    name: `Theater ${theaterSeed}`,
    date: 'Procedural',
    hour: 8,
    weather: chosenWeather,
    limit: chosenLimit,
    target: 10,
    subtitle: `${arch} (${PROCEDURAL_VERSION})`,
    sides: ['Blue', 'Red'],
    banner: 'neutral',
    arrivals: [[a01, a02], [a11, a12]],
    aim: 'Maintain army cohesion and hold greater sustained objective value through the final six turns.',
    goals,
    towns,
    ponds,
    rivers,
    roads,
    heights,
    woods,
    procedural: { version: PROCEDURAL_VERSION, seed: theaterSeed, archetype: arch },
  };
  return { siteId, spec };
}

function ensureTheaterRegistered(siteId) {
  if (Object.hasOwn(atlasMod.sites, siteId)) return siteId;
  const m = String(siteId).match(/^proc_(river_line|twin_ridges|crossroads_fort|valley_corridor)_(\d+)$/);
  if (!m) throw Error(`Unknown site or procedural theater ID: ${siteId}`);
  const archetype = m[1].replace(/_/g, '-');
  const seed = Number(m[2]);
  const { spec } = generateTheaterSpec(seed, { archetype });
  atlasMod.sites[siteId] = spec;
  atlasMod.pilotSites[siteId] = spec;
  return siteId;
}

module.exports = { ARCHETYPES, generateTheaterSpec, ensureTheaterRegistered };
