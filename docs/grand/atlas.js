// Original, normalized scenario sketches. Units of the sketches are 1/64 of a side.
// Pointy-topped odd-row offset grid. No pairwise distance matrix.
(function (root) {
  "use strict";
  const Waterloo = typeof module !== "undefined" ? require("./waterloo.js") : root.Waterloo;
  const pilotSites = {
    waterloo: {
      name: "Waterloo",
      date: "18 June 1815",
      hour: 11,
      weather: "Cloud",
      limit: 120,
      target: 550,
      subtitle: "The Hundred Days",
      sides: ["France", "Coalition"],
      banner: "britain",
      arrivals: [
        [14, 35],
        [9, 22],
      ],
      aim: "Control the farms along the ridge. The Coalition receives its reserves first. Each flag earns its printed value every turn.",
      goals: [
        ["Hougoumont", 21, 34, 2],
        ["La Haye Sainte", 32, 31, 3],
        ["Papelotte", 43, 30, 2],
        ["Mont-Saint-Jean", 32, 19, 1],
        ["Plancenoit", 42, 44, 1],
      ],
      towns: [
        ["Waterloo", 31, 7],
        ["Braine-l’Alleud", 9, 25],
        ["Ohain", 52, 18],
        ["Lasne", 56, 40],
        ["Genappe", 29, 59],
        ["La Belle Alliance", 32, 42],
        ["Frischermont", 48, 33],
        ["Rossomme", 32, 50],
      ],
      rivers: [
        [
          [63, 29],
          [55, 34],
          [56, 40],
          [49, 45],
          [43, 46],
          [38, 48],
          [34, 55],
          [29, 59],
          [21, 63],
        ],
        [
          [0, 32],
          [9, 25],
          [13, 16],
          [20, 12],
        ],
      ],
      roads: [
        [
          [31, 0],
          [31, 7],
          [32, 19],
          [32, 31],
          [32, 42],
          [32, 50],
          [29, 59],
          [28, 63],
        ],
        [
          [0, 23],
          [9, 25],
          [21, 34],
          [32, 42],
          [42, 44],
          [56, 40],
          [63, 37],
        ],
        [
          [2, 58],
          [21, 34],
          [32, 19],
          [52, 18],
          [63, 12],
        ],
        [
          [9, 25],
          [22, 29],
          [32, 28],
          [43, 30],
          [48, 33],
          [56, 40],
        ],
        [
          [32, 42],
          [43, 30],
          [52, 18],
          [55, 0],
        ],
        [
          [42, 44],
          [45, 55],
          [63, 61],
        ],
      ],
      heights: [
        [26, 27, 17, 4],
        [39, 26, 11, 5],
        [32, 42, 15, 4],
        [13, 45, 7, 8],
      ],
      woods: [
        [22, 36, 3, 3],
        [16, 31, 4, 2],
        [39, 34, 3, 2],
        [48, 28, 4, 3],
        [19, 12, 10, 4],
        [50, 45, 6, 4],
        [25, 49, 5, 2],
        [36, 16, 2, 4],
      ],
    },
    austerlitz: {
      name: "Austerlitz",
      date: "2 December 1805",
      hour: 7,
      weather: "Mist",
      limit: 112,
      target: 560,
      subtitle: "The Three Emperors",
      sides: ["France", "Allies"],
      banner: "austria",
      arrivals: [
        [11, 24],
        [17, 32],
      ],
      aim: "The heights carry the most points. Visibility is reduced until turn 13. The ponds are impassable even in winter.",
      goals: [
        ["Sokolnitz", 21, 35, 2],
        ["Pratzen", 33, 30, 4],
        ["Staré Vinohrady", 43, 25, 2],
        ["Telnitz", 23, 44, 1],
        ["Santon", 16, 18, 1],
      ],
      towns: [
        ["Austerlitz", 54, 16],
        ["Kobelnitz", 19, 27],
        ["Újezd", 38, 42],
        ["Zuran", 27, 21],
        ["Krenowitz", 48, 33],
        ["Satschan", 31, 52],
      ],
      ponds: [
        [29, 53, 8, 4],
        [42, 49, 6, 4],
        [51, 46, 4, 2],
      ],
      rivers: [
        [
          [16, 0],
          [14, 11],
          [16, 18],
          [19, 27],
          [21, 35],
          [23, 44],
          [29, 53],
          [22, 63],
        ],
        [
          [63, 13],
          [54, 16],
          [48, 33],
          [38, 42],
          [39, 49],
        ],
      ],
      roads: [
        [
          [0, 16],
          [16, 18],
          [27, 21],
          [43, 25],
          [54, 16],
          [63, 16],
        ],
        [
          [6, 63],
          [23, 44],
          [21, 35],
          [19, 27],
          [16, 18],
        ],
        [
          [0, 36],
          [21, 35],
          [33, 30],
          [48, 33],
          [63, 31],
        ],
        [
          [27, 21],
          [33, 30],
          [38, 42],
          [23, 44],
        ],
        [
          [33, 30],
          [43, 25],
          [48, 33],
          [57, 57],
        ],
        [
          [33, 63],
          [36, 57],
          [55, 56],
          [57, 57],
          [60, 23],
        ],
      ],
      heights: [
        [34, 29, 7, 10],
        [43, 25, 8, 4],
        [16, 18, 5, 4],
        [27, 21, 3, 3],
      ],
      woods: [
        [24, 31, 3, 2],
        [13, 39, 3, 6],
        [52, 37, 7, 5],
        [6, 22, 7, 4],
        [39, 16, 4, 2],
      ],
    },
    leipzig: {
      name: "Leipzig",
      date: "16 October 1813",
      hour: 8,
      weather: "Cloud",
      limit: 144,
      target: 720,
      subtitle: "The Battle of Nations",
      sides: ["France", "Coalition"],
      banner: "prussia",
      arrivals: [
        [7, 16],
        [6, 15],
      ],
      aim: "Keep routes open to the city. Leipzig is worth four points. Roads cross the river channels at marked bridges.",
      goals: [
        ["Lindenau", 21, 31, 2],
        ["Leipzig", 32, 30, 4],
        ["Schönefeld", 43, 24, 2],
        ["Probstheida", 41, 41, 2],
        ["Möckern", 26, 16, 2],
      ],
      towns: [
        ["Markkleeberg", 33, 50],
        ["Wachau", 42, 51],
        ["Liebertwolkwitz", 50, 44],
        ["Connewitz", 32, 40],
        ["Dölitz", 32, 46],
        ["Zwenkau", 16, 56],
        ["Paunsdorf", 51, 30],
      ],
      rivers: [
        [
          [16, 63],
          [16, 56],
          [21, 47],
          [26, 39],
          [25, 31],
          [23, 22],
          [16, 18],
          [4, 14],
          [0, 13],
        ],
        [
          [34, 63],
          [31, 52],
          [28, 40],
          [28, 30],
          [23, 22],
        ],
        [
          [63, 19],
          [52, 21],
          [43, 24],
          [32, 26],
          [25, 27],
        ],
      ],
      roads: [
        [
          [0, 30],
          [21, 31],
          [32, 30],
          [51, 30],
          [63, 34],
        ],
        [
          [32, 0],
          [26, 16],
          [32, 30],
          [32, 40],
          [32, 46],
          [33, 50],
          [35, 63],
        ],
        [
          [0, 4],
          [26, 16],
          [43, 24],
          [51, 30],
          [50, 44],
          [42, 51],
          [33, 50],
          [16, 56],
          [0, 63],
        ],
        [
          [32, 30],
          [41, 41],
          [50, 44],
          [63, 55],
        ],
        [
          [21, 31],
          [16, 56],
        ],
        [
          [32, 30],
          [43, 24],
          [54, 0],
        ],
        [
          [32, 40],
          [41, 41],
          [42, 51],
          [45, 63],
        ],
      ],
      heights: [
        [47, 39, 11, 4],
        [14, 26, 6, 8],
        [40, 16, 9, 6],
      ],
      woods: [
        [24, 35, 3, 6],
        [26, 24, 4, 3],
        [19, 19, 7, 2],
        [52, 25, 4, 4],
        [36, 37, 3, 2],
        [23, 48, 3, 6],
      ],
    },
  };

  const sites = { ...pilotSites, waterloo: Waterloo.spec };
  function random(seed) {
    let x = seed >>> 0;
    return () => {
      x = (Math.imul(1664525, x) + 1013904223) >>> 0;
      return x / 4294967296;
    };
  }
  function hash(x, y, s = 0) {
    let h = Math.imul(374761393, x) + Math.imul(668265263, y) + Math.imul(1013904223, s);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }
  function noise(x, y, s) {
    let i = Math.floor(x),
      j = Math.floor(y),
      a = x - i,
      b = y - j;
    a *= a * (3 - 2 * a);
    b *= b * (3 - 2 * b);
    return (
      (1 - b) * ((1 - a) * hash(i, j, s) + a * hash(i + 1, j, s)) +
      b * ((1 - a) * hash(i, j + 1, s) + a * hash(i + 1, j + 1, s))
    );
  }
  class Grid {
    constructor(w, h = w) {
      if (![w, h].every((x) => Number.isInteger(x) && x >= 24 && x <= 128))
        throw Error("Each dimension must be 24–128");
      this.w = w;
      this.h = h;
      this.n = w * h;
      this.ns = Array.from({ length: this.n }, (_, i) => {
        const r = this.row(i),
          c = i % w,
          a = c + (r & 1);
        return [
          [c - 1, r],
          [c + 1, r],
          [a - 1, r - 1],
          [a, r - 1],
          [a - 1, r + 1],
          [a, r + 1],
        ]
          .map(([x, y]) => this.id(x, y))
          .filter((x) => x >= 0);
      });
    }
    id(c, r) {
      return c >= 0 && r >= 0 && c < this.w && r < this.h ? r * this.w + c : -1;
    }
    row(i) {
      return Math.floor(i / this.w);
    }
    xy(i) {
      const r = this.row(i);
      return [((i % this.w) + 0.5 + 0.5 * (r & 1)) * Math.sqrt(3), 1 + r * 1.5];
    }
    at(x, y) {
      let best = -1,
        d = 1.01,
        r0 = Math.round((y - 1) / 1.5);
      for (let r = r0 - 1; r <= r0 + 1; r++) {
        const i = this.id(Math.round(x / Math.sqrt(3) - 0.5 - 0.5 * (r & 1)), r);
        if (i < 0) continue;
        const [cx, cy] = this.xy(i),
          v = (cx - x) ** 2 + (cy - y) ** 2;
        if (v < d) {
          best = i;
          d = v;
        }
      }
      return best;
    }
    dist(a, b) {
      const i = this.row(a),
        j = this.row(b),
        dq = (a % this.w) - Math.floor(i / 2) - (b % this.w) + Math.floor(j / 2);
      return Math.max(Math.abs(dq), Math.abs(i - j), Math.abs(dq + i - j));
    }
    disk(i, radius) {
      const cells = [],
        c = i % this.w,
        r = this.row(i);
      for (let y = Math.max(0, r - radius); y <= Math.min(this.h - 1, r + radius); y++)
        for (let x = Math.max(0, c - radius); x <= Math.min(this.w - 1, c + radius); x++)
          if (this.dist(i, this.id(x, y)) <= radius) cells.push(this.id(x, y));
      return cells;
    }
  }
  class Atlas extends Grid {
    constructor(site, w, h, seed, pilot = false) {
      super(w, h);
      if (!Object.hasOwn(sites, site)) throw Error("Unknown map");
      this.site = site;
      if (site === "waterloo" && !pilot) this.geo = Waterloo.create(this);
      this.spec = this.geo?.spec ?? pilotSites[site];
      this.seed = seed;
      const t = this.spec;
      this.goal = t.goals.map(([name, x, y, value]) => ({ name, i: this.place(x, y), value }));
      this.villages = t.towns.map(([name, x, y]) => ({ name, i: this.place(x, y) }));
      const inside = (x, y, ellipses = []) =>
        ellipses.some(([u, v, a, b]) => ((x - u) / a) ** 2 + ((y - v) / b) ** 2 < 1);
      const region = Array.from({ length: this.n }, (_, i) => {
        if (this.geo) return this.geo.terrain(i);
        const x = ((i % w) * 63) / (w - 1),
          y = (this.row(i) * 63) / (h - 1);
        const h0 = t.heights.reduce(
          (s, [u, v, a, b]) => s + Math.exp(-1 * ((x - u) / a) ** 2 - ((y - v) / b) ** 2),
          0,
        );
        const z = h0 * 0.75 + 0.5 * noise(x / 8, y / 8, seed) + 0.18 * noise(x / 3, y / 3, seed + 1);
        const trees = inside(x, y, t.woods) || noise(x / 4, y / 4, seed + 7) > 0.77;
        return { z, trees, water: inside(x, y, t.ponds), road: false, village: false };
      });
      this.tiles = region;
      const route = (points) => {
        const chain = [this.place(...points[0])];
        for (const p of points.slice(1)) {
          const goal = this.place(...p),
            [x, y] = this.xy(chain.at(-1)),
            [a, b] = this.xy(goal);
          const off = (i) => {
            const [u, v] = this.xy(i);
            return Math.abs((u - x) * (b - y) - (v - y) * (a - x));
          };
          while (chain.at(-1) !== goal) {
            const last = chain.at(-1);
            chain.push(
              this.ns[last]
                .filter((i) => this.dist(i, goal) < this.dist(last, goal))
                .sort((u, v) => off(u) - off(v))[0],
            );
          }
        }
        return chain;
      };
      this.rivers = t.rivers.map(route);
      this.roads = t.roads.map(route);
      for (const i of this.rivers.flat()) region[i].water = true;
      for (const i of this.roads.flat()) region[i].road = true;
      for (const v of [...this.goal, ...this.villages]) {
        if (v.name === "Wellington’s elm") continue;
        region[v.i].village = true;
        region[v.i].road = true;
      }
      for (const tile of region) {
        tile.trees = tile.trees && !tile.water && !tile.road;
        tile.cost = tile.road
          ? 1
          : tile.marsh
            ? 5
            : tile.water
              ? 0
              : tile.trees
                ? 4
                : tile.z > 0.8
                  ? 3
                  : 2;
        tile.kind = tile.village
          ? "Settlement"
          : tile.marsh && !tile.road
            ? "Wet hollow"
            : tile.crest
              ? "Ridge"
              : tile.water
                ? tile.road
                  ? "Bridge"
                  : "Water"
                : tile.road
                  ? "Road"
                  : tile.trees
                    ? "Woods"
                    : tile.z > 0.8
                      ? "Heights"
                      : "Fields";
      }
      if (this.geo)
        for (const goal of this.goal.slice(0, 3)) {
          const tile = region[goal.i];
          tile.strongpoint = true;
          tile.cost = 3;
          tile.kind = "Walled farm";
        }
      // The compound and its enclosed garden span more than a single centre.
      if (this.geo) {
        const courtyard = this.geo.sites.Hougoumont;
        const garden = this.geo.locate([-1215, 105]);
        region[courtyard].garden = garden;
        if (garden !== courtyard) {
          Object.assign(region[garden], {
            kind: "Walled garden",
            cost: 4,
            walled: true,
            trees: false,
            road: false,
          });
        }
      }
      this.routes = new Map();
      this.views = new Map();
    }
    place(x, y) {
      return this.id(Math.round((x * (this.w - 1)) / 63), Math.round((y * (this.h - 1)) / 63));
    }
    // Elevation is a dimensionless relief model. Cache rays per observer and radius.
    visible(i, r) {
      const key = i * 64 + r;
      if (this.views.has(key)) return this.views.get(key);
      const [x, y] = this.xy(i);
      const cells = this.disk(i, r).filter((j) => {
        const steps = this.dist(i, j);
        if (steps < 2) return true;
        const [u, v] = this.xy(j),
          a = this.tiles[i],
          b = this.tiles[j];
        for (let k = 1; k < steps; k++) {
          const t = k / steps;
          const at = this.at(x + (u - x) * t, y + (v - y) * t);
          if (at < 0) continue;
          const h = this.tiles[at];
          if (h.z + (h.trees ? 0.46 : 0) > a.z * (1 - t) + b.z * t + 0.14) return false;
        }
        return true;
      });
      if (this.views.size >= 2048) this.views.delete(this.views.keys().next().value);
      this.views.set(key, cells);
      return cells;
    }
    // Reverse integer-weight Dijkstra. Corps members share one field per destination.
    field(target, rain = false) {
      const key = target + (rain ? this.n : 0);
      if (this.routes.has(key)) return this.routes.get(key);
      const cost = new Uint16Array(this.n).fill(65535),
        buckets = [[target]];
      cost[target] = 0;
      for (let d = 0; d < buckets.length; d++) {
        if (!buckets[d]) continue;
        for (const i of buckets[d]) {
          if (cost[i] !== d) continue;
          const next = d + this.price(i, rain);
          for (const j of this.ns[i])
            if (this.tiles[j].cost && next < cost[j]) {
              cost[j] = next;
              (buckets[next] ??= []).push(j);
            }
        }
      }
      if (this.routes.size >= 48) this.routes.delete(this.routes.keys().next().value);
      this.routes.set(key, cost);
      return cost;
    }
    price(i, rain) {
      return this.tiles[i].cost + (rain && !this.tiles[i].road ? 1 : 0);
    }
    path(i, dest, rain = false) {
      if (dest < 0 || !this.tiles[dest]?.cost) return [];
      const f = this.field(dest, rain),
        p = [i];
      if (f[i] === 65535) return [];
      while (i !== dest) {
        i = this.ns[i].find((j) => f[j] + this.price(j, rain) === f[i]);
        p.push(i);
      }
      return p;
    }
  }
  const api = { sites, pilotSites, Waterloo, Grid, Atlas, random, noise, hash };
  if (typeof module !== "undefined") module.exports = api;
  else root.GrandAtlas = api;
})(globalThis);
