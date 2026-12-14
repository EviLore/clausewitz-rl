// A hand-inked atlas, painted once per terrain seed. All geometry follows the simulation.
(function () {
  "use strict";
  const { noise, random } = GrandAtlas;
  const TAU = Math.PI * 2;
  function polygon(c, pts, fill, line, w = 1) {
    c.beginPath();
    for (const [x, y] of pts) c.lineTo(x, y);
    c.closePath();
    if (fill) {
      c.fillStyle = fill;
      c.fill();
    }
    if (line) {
      c.strokeStyle = line;
      c.lineWidth = w;
      c.stroke();
    }
  }
  function dot(c, x, y, r, col) {
    c.fillStyle = col;
    c.beginPath();
    c.arc(x, y, r, 0, TAU);
    c.fill();
  }
  function hex(c, x, y, r) {
    c.beginPath();
    for (let k = 0; k < 6; k++)
      c.lineTo(x + r * Math.sin((k * TAU) / 6), y + r * Math.cos((k * TAU) / 6));
    c.closePath();
  }
  function ink(c, pts, color, width, dash = []) {
    c.beginPath();
    c.moveTo(...pts[0]);
    for (let i = 1; i < pts.length - 1; i++) {
      let [x, y] = pts[i],
        [u, v] = pts[i + 1];
      c.quadraticCurveTo(x, y, (x + u) / 2, (y + v) / 2);
    }
    c.lineTo(...pts.at(-1));
    c.strokeStyle = color;
    c.lineWidth = width;
    c.setLineDash(dash);
    c.stroke();
    c.setLineDash([]);
  }
  function paint(m) {
    const canvas = document.createElement("canvas"),
      ctx = canvas.getContext("2d");
    const r = Math.min(23, Math.floor(3100 / (m.w * 1.74)), Math.floor(2800 / (m.h * 1.52)));
    const w = (canvas.width = Math.ceil((m.w + 0.5) * Math.sqrt(3) * r)),
      h = (canvas.height = Math.ceil((0.5 + 1.5 * m.h) * r));
    const xy = (i) => m.xy(i).map((x) => x * r),
      winter = m.site === "austerlitz",
      rnd = random(m.seed);
    const fields = winter
      ? ["#d6cca9", "#e6dac1", "#d5d4c1", "#d5c9aa", "#e4ddd0", "#d1c9a8"]
      : [
          "#d9c688",
          "#cfba77",
          "#c1b97a",
          "#b1b575",
          "#c9bf82",
          "#d1bf87",
          "#b5ad70",
          "#b9b779",
          "#c9b677",
          "#dfc98f",
          "#acb478",
        ];
    ctx.fillStyle = "#d1c188";
    ctx.fillRect(0, 0, w, h);
    // Patchwork of strips with common hedgerow vertices.
    ctx.save();
    ctx.translate(w / 2, h / 2);
    ctx.rotate(-0.32);
    const land = (w + h) * 0.55;
    const vertex = (i, j) => [
      (i + 0.48 * Math.sin(j * 0.51 + i * 0.23) + 0.4 * rnd()) * r * 2.35,
      (j + 0.35 * Math.cos(i * 0.79 + j * 0.9) + 0.25 * rnd()) * r * 1.4,
    ];
    const nx = Math.ceil(land / (2.35 * r)) + 2,
      ny = Math.ceil(land / (1.4 * r)) + 2;
    let last;
    for (let y = -ny; y <= ny; y++) {
      const row = Array.from({ length: nx * 2 + 1 }, (_, x) => vertex(x - nx, y));
      if (last)
        for (let x = 1; x < row.length; x++) {
          const pts = [last[x - 1], last[x], row[x], row[x - 1]];
          polygon(ctx, pts, fields[Math.floor(rnd() * fields.length)], "rgba(87,75,38,.22)", r * 0.032);
          if (rnd() < 0.65) {
            const [p, q, u, v] = rnd() < 0.63 ? pts : [pts[1], pts[2], pts[3], pts[0]];
            ctx.beginPath();
            for (let a = 0.08; a < 1; a += 0.085) {
              ctx.moveTo(p[0] * (1 - a) + q[0] * a, p[1] * (1 - a) + q[1] * a);
              ctx.lineTo(v[0] * (1 - a) + u[0] * a, v[1] * (1 - a) + u[1] * a);
            }
            ctx.lineWidth = r * 0.035;
            ctx.strokeStyle = rnd() < 0.5 ? "#fff7d42b" : "#6b5b2720";
            ctx.stroke();
          }
          if (rnd() < 0.23)
            for (let t = 0; t < 1; t += 0.06) {
              const [a, b] = pts;
              dot(
                ctx,
                a[0] + (b[0] - a[0]) * t,
                b[1] * t + a[1] * (1 - t),
                r * (0.025 + 0.042 * rnd()),
                "#5a613c90",
              );
            }
        }
      last = row;
    }
    ctx.restore();
    // Relief and grain over the fields. Elevation is interpolated from the game grid.
    const pixels = ctx.getImageData(0, 0, w, h),
      data = pixels.data,
      heights = new Float32Array(w * h);
    const sample = (x, y) =>
      m.tiles[Math.min(m.h - 1, Math.max(0, y)) * m.w + Math.min(m.w - 1, Math.max(0, x))].z;
    for (let y = 0; y < h; y++) {
      const row = y / (1.5 * r) - 2 / 3,
        j = Math.floor(row),
        f = row - j;
      for (let x = 0; x < w; x++) {
        const col = x / (Math.sqrt(3) * r) - 0.5 - 0.5 * (j & 1 ? 1 - f : f),
          i = Math.floor(col),
          a = col - i;
        heights[y * w + x] =
          (sample(i, j) * (1 - a) + sample(i + 1, j) * a) * (1 - f) +
          (sample(i, j + 1) * (1 - a) + sample(i + 1, j + 1) * a) * f;
      }
    }
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const k = y * w + x,
          idx = k * 4,
          z = heights[k];
        const slope = ((heights[k + 3 * w + 3] ?? z) - (heights[k - 3 * w - 3] ?? z)) * 310;
        const contour = (z * 11) % 1 < 0.045 && z > 0.42 ? -19 : 0;
        const tone =
          (rnd() - 0.5) * 22 +
          contour +
          Math.min(32, Math.max(-44, slope)) +
          noise(x * 0.075, y * 0.075, m.seed) * 10 -
          6;
        data[idx] += tone + z * 11;
        data[idx + 1] += tone + z * 5;
        data[idx + 2] += tone + z * 9;
      }
    ctx.putImageData(pixels, 0, 0);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (let i = 0; i < m.n; i++) {
      const t = m.tiles[i],
        [x, y] = xy(i);
      if (t.walled) {
        ctx.fillStyle = "#84924f";
        ctx.strokeStyle = "#975f49";
        ctx.lineWidth = r * 0.08;
        ctx.fillRect(x - r * 0.72, y - r * 0.62, r * 1.44, r * 1.24);
        ctx.strokeRect(x - r * 0.72, y - r * 0.62, r * 1.44, r * 1.24);
        for (let k = -2; k <= 2; k++)
          ink(
            ctx,
            [
              [x - r * 0.5, y + k * r * 0.22],
              [x + r * 0.5, y + k * r * 0.22],
            ],
            "#c4c07a",
            r * 0.065,
          );
      }
      if (t.marsh && !t.road) {
        hex(ctx, x, y, r);
        ctx.fillStyle = "#47695366";
        ctx.fill();
        for (const offset of [-0.34, 0, 0.4])
          ink(
            ctx,
            [
              [x - 0.4 * r, y + offset * r],
              [x + 0.36 * r, y + (offset - 0.1) * r],
            ],
            "#d9dab6ab",
            0.8,
          );
      }
      if (
        t.water &&
        m.spec.ponds?.some(
          ([a, b, c, d]) =>
            ((((i % m.w) * 63) / (m.w - 1) - a) / c) ** 2 +
              (((m.row(i) * 63) / (m.h - 1) - b) / d) ** 2 <
            1,
        )
      ) {
        hex(ctx, x, y, r * 1.07);
        ctx.fillStyle = "#7b9d9b";
        ctx.fill();
        for (let k = 0; k < 3; k++)
          ink(
            ctx,
            [
              [x - r * 0.4, y + r * k * 0.2],
              [x + r * rnd(), y + r * k * 0.2],
            ],
            "#cedcd495",
            0.9,
          );
      }
      if (!t.trees) continue;
      const g = ctx.createRadialGradient(x, y, 0, x, y, r * 1.45);
      g.addColorStop(0, "#4d623bbf");
      g.addColorStop(0.67, "#627345bb");
      g.addColorStop(1, "#6a793600");
      ctx.fillStyle = g;
      ctx.fillRect(x - r * 1.5, y - r * 1.5, r * 3, r * 3);
    }
    for (const line of m.rivers) {
      const pts = line.map(xy);
      ink(ctx, pts, "#b0b680", r * 0.86);
      ink(ctx, pts, "#536759", r * 0.52);
      ink(ctx, pts, "#87acb1", r * 0.43);
      ink(ctx, pts, "#6695a4", r * 0.24);
      ink(ctx, pts, "#deede3bb", r * 0.04, [r * 0.38, r * 0.25, r * 0.1, r * 0.18]);
    }
    for (const line of m.roads) {
      const pts = line.map(xy);
      ink(ctx, pts, "#6a49269c", r * 0.27);
      ink(ctx, pts, "#f5dea5", r * 0.18);
      ink(ctx, pts, "#91654496", r * 0.035, [r * 0.22, r * 0.12]);
      for (let j = 1; j < line.length - 1; j++)
        if (m.tiles[line[j]].water) {
          const [x, y] = pts[j],
            [a, b] = pts[j - 1],
            [u, v] = pts[j + 1];
          ctx.save();
          ctx.translate(x, y);
          ctx.rotate(Math.atan2(v - b, u - a));
          ctx.fillStyle = "#65492f";
          ctx.fillRect(-r * 0.51, -r * 0.2, r * 1.02, r * 0.4);
          for (let k = -5; k <= 5; k++) {
            ctx.fillStyle = "#d5ab70";
            ctx.fillRect(k * r * 0.09, -r * 0.14, r * 0.069, r * 0.28);
          }
          ctx.restore();
        }
    }
    // Saplings and tree crowns have individual cast shadows.
    const trees = [];
    for (let i = 0; i < m.n; i++) {
      const t = m.tiles[i],
        [x, y] = xy(i);
      if (t.road || t.water) continue;
      const n = t.trees ? 26 : Math.max(0, Math.floor(rnd() * 5) - 3);
      for (let j = 0; j < n; j++) {
        const a = rnd() * TAU,
          d = Math.sqrt(rnd()) * r * 1.03;
        trees.push([x + d * Math.cos(a), y + d * Math.sin(a), (0.12 + rnd() * 0.16) * r]);
      }
    }
    trees.sort((a, b) => a[1] - b[1]);
    for (const [x, y, s] of trees) {
      ctx.beginPath();
      ctx.ellipse(x + s * 0.76, y + s * 0.41, s * 1.45, s * 0.64, 0.48, 0, TAU);
      ctx.fillStyle = "#2f301e59";
      ctx.fill();
      dot(ctx, x, y, s, "#36432b");
      dot(ctx, x - s * 0.1, y - s * 0.24, s * 0.92, rnd() > 0.6 ? "#506436" : "#61773f");
      dot(
        ctx,
        x - s * 0.32,
        y - s * 0.48,
        s * 0.59,
        winter ? "#b5bea5" : rnd() > 0.4 ? "#829847" : "#97a35a",
      );
      dot(ctx, x - s * 0.57, y - s * 0.58, s * 0.21, "#d1ce8e");
    }
    for (const town of [...m.villages, ...m.goal]) {
      if (town.name === "Wellington’s elm") {
        const [x, y] = xy(town.i);
        dot(ctx, x + r * 0.19, y + r * 0.14, r * 0.44, "#41361d88");
        dot(ctx, x, y, r * 0.42, "#475733");
        dot(ctx, x - r * 0.12, y - r * 0.1, r * 0.31, "#789048");
        continue;
      }
      const [cx, cy] = xy(town.i),
        big = town.name === "Leipzig" || town.name === "Plancenoit";
      if (m.tiles[town.i].strongpoint) {
        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(-0.2);
        ctx.fillStyle = "#6a5137";
        ctx.fillRect(-r * 0.77, -r * 0.6, r * 1.54, r * 1.2);
        ctx.fillStyle = "#e3cc98";
        ctx.fillRect(-r * 0.69, -r * 0.52, r * 1.38, r * 1.04);
        for (const [x, y, w, h] of [
          [-0.75, -0.58, 1.5, 0.3],
          [-0.75, -0.3, 0.3, 0.85],
          [-0.75, 0.31, 1.5, 0.26],
          [0.46, -0.28, 0.29, 0.4],
        ]) {
          ctx.fillStyle = "#5e3526";
          ctx.fillRect(r * x, r * y, r * w, r * h);
          ctx.fillStyle = "#ac5639";
          ctx.fillRect(r * x, r * y, r * w, r * h * 0.6);
        }
        ctx.restore();
        continue;
      }
      for (let j = big ? (town.name === "Leipzig" ? 145 : 72) : town.value ? 18 : 10; j >= 0; j--) {
        const a = rnd() * TAU,
          d = j === 0 ? 0 : Math.sqrt(rnd()) * r * (big ? (m.geo ? 220 / m.geo.pitch : 3) : 1.08);
        const s = r * (j === 0 ? 0.38 : 0.15 + rnd() * 0.16);
        ctx.save();
        ctx.translate(cx + Math.cos(a) * d, cy + Math.sin(a) * d);
        ctx.rotate(0.6 * (rnd() - 0.5) + Math.floor(rnd() * 2) * 1.5);
        ctx.fillStyle = "#44352060";
        ctx.fillRect(-s * 0.5, -s * 0.25, s * 2.5, s * 1.9);
        ctx.fillStyle = "#f6e3b7";
        ctx.fillRect(-s, -s * 0.5, s * 2, s * 1.35);
        ctx.fillStyle = j === 0 ? "#323f41" : "#783e25";
        ctx.fillRect(-s, -s * 0.64, s * 2, s * 1.12);
        ctx.fillStyle = j === 0 ? "#657373" : "#b66540";
        ctx.fillRect(-s, -s * 0.62, s * 2, s * 0.52);
        if (j === 0)
          polygon(
            ctx,
            [
              [-s, -s * 0.4],
              [-s * 0.65, -s * 2.5],
              [-s * 0.2, -s * 0.4],
            ],
            "#35434a",
          );
        ctx.restore();
      }
    }
    return canvas;
  }
  window.Plate = { paint, hex, polygon, ink, dot };
})();
