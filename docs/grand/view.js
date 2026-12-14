(function () {
  "use strict";
  const { dot, polygon, hex, ink } = Plate;
  const { types } = GrandGame;
  const $ = (id) => document.getElementById(id);
  const bound = (n, l, h) => Math.max(l, Math.min(h, n));
  const colors = ["#1c4c83", "#aa3933"];
  function star(x, y, r) {
    return Array.from({ length: 10 }, (_, i) => [
      x + Math.sin((i * Math.PI) / 5) * r * (i % 2 ? 0.46 : 1),
      y - Math.cos((i * Math.PI) / 5) * r * (i % 2 ? 0.46 : 1),
    ]);
  }
  const symbols = {
    horse: new Path2D("M-9 9Q-9 4 -2 -1L-7 1 -11 -2 -4 -10 -4 -14 0 -11Q10 -10 10 9Z"),
    staff: new Path2D("M-7 10V-10M-7 -9Q-3 -12 1 -9T10 -9V2Q7 4 1 2T-7 2"),
    line: new Path2D("M-12 -8H12V8H-12ZM-12 -8L12 8M-12 8L12 -8"),
    light: new Path2D("M-10 1L0 -7L10 1M-10 9L0 1L10 9"),
  };
  function counter(c, x, y, z, u, selected, old, leader) {
    const r = Math.min(z * 0.79, 34),
      col = colors[u.side];
    if (r < 9) {
      dot(c, x, y, r, selected ? "#ffe27d" : "#ffebc2");
      dot(c, x, y, r * 0.8, col);
      return;
    }
    c.save();
    c.translate(x, y);
    c.scale(r / 20, r / 20);
    if (old) c.globalAlpha = 0.65;
    const g = c.createLinearGradient(0, -18, 0, 19);
    g.addColorStop(0, u.side ? "#cf5d48" : "#4773a5");
    g.addColorStop(0.52, col);
    g.addColorStop(1, u.side ? "#722425" : "#143158");
    c.shadowColor = "#251809b0";
    c.shadowBlur = 4;
    c.shadowOffsetY = 3;
    c.beginPath();
    c.roundRect(-20, -18, 40, 36, 4);
    c.fillStyle = g;
    c.fill();
    c.shadowColor = "transparent";
    c.lineWidth = 2;
    c.strokeStyle = "#302722";
    c.stroke();
    c.lineWidth = selected ? 2.8 : 1.5;
    c.strokeStyle = selected ? "#ffdb64" : "#f6e6c1";
    c.stroke();
    c.beginPath();
    c.roundRect(-17, -15, 34, 30, 2);
    c.lineWidth = 0.8;
    c.strokeStyle = "#ffeda880";
    c.stroke();
    c.fillStyle = c.strokeStyle = "#fff5db";
    c.lineWidth = 2.2;
    c.lineJoin = "round";
    c.lineCap = "round";
    c.translate(0, -1);
    if (old) {
      c.textAlign = "center";
      c.font = "bold 24px Georgia";
      c.fillText("?", 0, 9);
    } else {
      if (u.type === "guard") polygon(c, star(0, 0, 13), "#ffe49e");
      else if (u.type === "horse") {
        c.fill(symbols.horse);
        dot(c, -3, -6, 1.5, col);
      } else {
        if (u.type === "staff") c.fill(symbols.staff);
        c.stroke(symbols[u.type]);
      }
      if (u.type === "light") {
        c.lineWidth = 3;
        c.stroke(symbols.light);
      }
      c.fillStyle = "#131c26";
      c.fillRect(-15, 12, 30, 3);
      c.fillStyle = u.hp > 60 ? "#ffedbb" : u.hp > 30 ? "#ffbc49" : "#fc7255";
      c.fillRect(-15, 12, 0.3 * u.hp, 2);
      if (leader && z > 17) {
        c.fillStyle = "#19222b";
        c.strokeStyle = "#ecd19a";
        c.lineWidth = 1;
        c.beginPath();
        c.roundRect(-12, -29, 24, 13, 2);
        c.fill();
        c.stroke();
        c.fillStyle = "#f7d38d";
        c.font = "bold 12px Georgia";
        c.textAlign = "center";
        c.fillText(leader, 0, -18);
      }
      if (u.routed || u.disorder) {
        dot(c, -16, -14, 8, u.routed ? "#a83321" : "#9c5c13");
        c.textAlign = "center";
        c.fillStyle = "#fff2cd";
        c.font = "bold 12px sans-serif";
        c.fillText(u.routed ? "↓" : "!", -16, -10);
      }
      if (u.supplied === false) dot(c, 16, -14, 4, "#ff9037");
      else if (u.connected === false) dot(c, 16, -14, 4, "#f8db72");
    }
    c.restore();
  }
  function label(c, t, x, y, s) {
    c.font = "italic " + s + "px Georgia";
    c.lineWidth = 3;
    c.strokeStyle = "#efdfb2d9";
    c.strokeText(t, x, y);
    c.fillStyle = "#443324";
    c.fillText(t, x, y);
  }
  class BattleView {
    constructor(ui) {
      this.ui = ui;
      this.cv = $("map");
      this.c = this.cv.getContext("2d");
      this.hover = -1;
      this.mini = $("mini");
      this.mini.width = 400;
      this.mini.height = 328;
      this.bind();
      this.resize();
      new ResizeObserver(() => this.resize()).observe(this.cv);
    }
    resize() {
      const { clientWidth: w, clientHeight: h } = this.cv;
      this.w = w;
      this.h = h;
      this.d = Math.min(devicePixelRatio, 2);
      this.cv.width = w * this.d;
      this.cv.height = h * this.d;
      this.cx = w * 0.5;
      this.cy = h * 0.5 - (w < 740 ? 63 : 68);
      if (this.m) {
        this.z = Math.max(this.z, this.fit);
        this.move();
      }
    }
    init() {
      this.m = this.ui.g.map;
      this.art = Plate.paint(this.m);
      this.old = null;
      this.hover = -1;
      this.mw = (this.m.w + 0.5) * Math.sqrt(3);
      this.mh = this.m.h * 1.5 + 0.5;
      this.z = Math.min(39, Math.max(15, (this.h - 170) / 24.4), this.w / 17, (28 * 64) / this.m.h);
      if (this.m.geo) {
        this.z = Math.max(this.fit, Math.min(this.z, (this.h - 155) / 35, this.w / 21));
        this.center(this.m.geo.locate([this.w < 700 ? 115 : 0, -200]));
      } else this.center(this.m.place(32, 32));
    }
    get fit() {
      return Math.min(this.w / (this.mw + 3), Math.max(110, this.h - 222) / (this.mh + 3));
    }
    center(i) {
      [this.x, this.y] = this.m.xy(i);
      this.move();
    }
    move(dx = 0, dy = 0) {
      this.x = bound(this.x + dx / this.z, 0, this.mw);
      this.y = bound(this.y + dy / this.z, 0, this.mh);
      this.draw();
    }
    zoom(f, x = this.cx, y = this.cy) {
      const was = this.z;
      this.z = bound(this.z * f, this.fit, 58);
      this.move((x - this.cx) * (this.z / was - 1), (y - this.cy) * (this.z / was - 1));
    }
    pos(i) {
      const [x, y] = this.m.xy(i);
      return [this.cx + (x - this.x) * this.z, this.cy + (y - this.y) * this.z];
    }
    cell(x, y) {
      return this.m.at(this.x + (x - this.cx) / this.z, this.y + (y - this.cy) / this.z);
    }
    hide() {
      this.hover = -1;
      $("hover").hidden = true;
      clearTimeout(this.timer);
      this.draw();
    }
    inspect(x, y) {
      const i = this.cell(x, y);
      if (i === this.hover) return;
      this.hide();
      this.hover = i;
      if (i < 0) return;
      this.timer = setTimeout(() => {
        const box = $("hover"),
          g = this.ui.g,
          s = this.ui.side,
          t = this.m.tiles[i],
          u = g.units[g.occ[i]];
        const enemy = Object.values(g.memory[s]).find((v) => v.i === i);
        const info =
          u?.side === s
            ? g.corps[u.c].name +
              " · " +
              g.corps[u.c].role +
              " · " +
              types[u.type].name +
              " · " +
              u.hp +
              "% strength" +
              (u.stock != null
                ? " · " + (u.connected ? "Linked" : "Cut off") + " · " + u.stock * 5 + " min stock"
                : "") +
              (u.routed ? " · Retreat" : u.disorder ? " · Disorder" : "")
            : enemy
              ? types[enemy.type].name + " · " + enemy.hp + "% · seen turn " + enemy.turn
              : g.sight[s][i]
                ? "In sight"
                : "Beyond sight";
        box.innerHTML =
          "<b>" +
          t.kind +
          " · " +
          this.coord(i) +
          "</b>" +
          info +
          "<br>" +
          (t.cost
            ? "Move cost " + this.m.price(i, g.rain) + (t.z > 0.8 ? " · High ground" : "")
            : "Impassable");
        box.hidden = false;
        box.style.left = bound(x + 18, 5, this.w - box.offsetWidth - 5) + "px";
        box.style.top = Math.max(5, y - box.offsetHeight - 24) + "px";
      }, 440);
    }
    coord(i) {
      return (i % this.m.w) + 1 + " / " + (this.m.row(i) + 1);
    }
    bind() {
      const p = new Map(),
        cv = this.cv,
        pt = (e) => [e.clientX, e.clientY - cv.getBoundingClientRect().top];
      const gap = () => {
        const [a, b] = [...p.values()];
        return Math.hypot(a[0] - b[0], a[1] - b[1]);
      };
      let moved = false,
        origin;
      cv.onwheel = (e) => {
        e.preventDefault();
        this.hide();
        this.zoom(Math.exp(-bound(e.deltaY, -100, 100) * 0.0025), ...pt(e));
      };
      cv.onpointerdown = (e) => {
        if (e.button !== 0) return;
        cv.setPointerCapture(e.pointerId);
        this.hide();
        origin = pt(e);
        p.set(e.pointerId, origin);
        moved = p.size > 1;
      };
      cv.onpointermove = (e) => {
        const pos = pt(e),
          last = p.get(e.pointerId);
        if (!last) {
          if (e.pointerType === "mouse") this.inspect(...pos);
          return;
        }
        const prev = p.size === 2 ? gap() : 0;
        p.set(e.pointerId, pos);
        if (prev) {
          this.zoom(gap() / prev, ...pos);
          return;
        }
        if (Math.hypot(pos[0] - origin[0], pos[1] - origin[1]) > 5) moved = true;
        if (moved) {
          cv.classList.add("drag");
          this.move(last[0] - pos[0], last[1] - pos[1]);
        }
      };
      cv.onpointerup = (e) => {
        if (p.delete(e.pointerId) && !moved) this.ui.click(this.cell(...pt(e)));
        cv.classList.remove("drag");
      };
      cv.onpointercancel = (e) => {
        p.delete(e.pointerId);
        cv.classList.remove("drag");
      };
      cv.onpointerleave = () => this.hide();
      this.mini.onpointerdown = (e) => {
        this.mini.setPointerCapture(e.pointerId);
        this.jump(e);
      };
      this.mini.onpointermove = (e) => {
        if (e.buttons) this.jump(e);
      };
      for (const el of document.querySelectorAll("#layers input")) el.onchange = () => this.draw();
    }
    jump(e) {
      const b = this.mini.getBoundingClientRect();
      this.x = ((e.clientX - b.left) / b.width) * this.mw;
      this.y = ((e.clientY - b.top) / b.height) * this.mh;
      this.move();
    }
    snapshot() {
      this.old = new Map(
        this.visible()
          .filter((u) => !u.turn || u.turn === this.ui.g.turn)
          .map((u) => [u.id, u.i]),
      );
      this.start = performance.now();
      this.hide();
    }
    visible() {
      const { g, side } = this.ui;
      return g.team(side).concat(Object.values(g.memory[side]));
    }
    draw() {
      if (!this.frame)
        this.frame = requestAnimationFrame(() => {
          this.frame = null;
          if (this.art) this.render();
        });
    }
    render() {
      const { c, m, w, h, z } = this,
        { g, side, id, single, mode } = this.ui;
      const a = this.cx - this.x * z,
        b = this.cy - this.y * z;
      const selected = g.units[id],
        us = this.visible(),
        plans = g.plans[side],
        show = $("counters").checked;
      c.setTransform(this.d, 0, 0, this.d, 0, 0);
      const bg = c.createRadialGradient(this.cx, this.cy, 0, this.cx, this.cy, Math.hypot(w, h) * 0.55);
      bg.addColorStop(0, "#485451");
      bg.addColorStop(1, "#182328");
      c.fillStyle = bg;
      c.fillRect(0, 0, w, h);
      c.save();
      c.strokeStyle = "#d1bb8566";
      c.lineWidth = 1;
      for (const off of [3, 7, 9])
        c.strokeRect(a - off, b - off, this.mw * z + 2 * off, this.mh * z + 2 * off);
      c.restore();
      c.drawImage(this.art, a, b, this.mw * z, this.mh * z);
      c.textAlign = "center";
      c.lineJoin = "round";
      const cells = [];
      for (
        let r = Math.max(0, Math.floor((-b / z - 2) / 1.5));
        r <= Math.min(m.h - 1, (h - b) / z / 1.5 + 1);
        r++
      ) {
        for (
          let k = Math.max(0, Math.floor(-a / z / Math.sqrt(3) - 2));
          k <= Math.min(m.w - 1, (w - a) / z / Math.sqrt(3) + 1);
          k++
        ) {
          const i = m.id(k, r),
            [x, y] = this.pos(i);
          cells.push([i, x, y]);
        }
      }
      const lines = $("supply").checked;
      for (const [i, x, y] of cells) {
        const seen = g.sight[side][i];
        if (!seen || lines) {
          hex(c, x, y, z + 0.45);
          c.fillStyle = !seen ? "#23334c40" : g.lines[side][i] === 65535 ? "#862d2e66" : "#0a785142";
          c.fill();
        }
        if (z >= 11 && $("grid").checked) {
          hex(c, x, y, z);
          c.strokeStyle = "#47371742";
          c.lineWidth = 0.65;
          c.stroke();
        }
      }
      if (z > 13 && $("labels").checked)
        for (const v of m.villages) {
          if (m.geo && ((v.name === "La Haye" && z < 32) || (v.name === "Wellington’s elm" && z < 20)))
            continue;
          const [x, y] = this.pos(v.i);
          label(c, v.name, x, y + z * 1.1, Math.min(18, Math.max(12, z * 0.55)));
        }
      if (this.hover >= 0) {
        hex(c, ...this.pos(this.hover), z);
        c.fillStyle = "#ffefae55";
        c.fill();
        c.strokeStyle = "#fff3ba";
        c.lineWidth = 1.7;
        c.stroke();
      }
      const route = (u, t, preview) => {
        if (t == null || t < 0 || !u || u.i === t) return;
        const path = m.path(u.i, t, g.rain).map((i) => this.pos(i));
        if (path.length < 2) return;
        const [x, y] = path.at(-1),
          [l, k] = path.at(-2);
        ink(c, path, "#433012ba", preview ? 3 : 5);
        ink(c, path, preview ? "#fff2b5" : "#ffd466", preview ? 1.8 : 3, [6, 4]);
        c.save();
        c.translate(x, y);
        c.rotate(Math.atan2(y - k, x - l));
        polygon(
          c,
          [
            [5, 0],
            [-8, -6],
            [-5, 0],
            [-8, 6],
          ],
          "#ffdc74",
          "#473627",
        );
        c.restore();
      };
      if ($("routes").checked && show) {
        for (const corps of g.corps.filter((t) => t.side === side && !g.broken(t))) {
          const members = g.members(corps.id),
            plan = plans.find((o) => o.c === corps.id && o.unit == null);
          route(members[0], (plan || corps.pending || corps.order).target);
          for (const u of members)
            route(u, (plans.find((o) => o.unit === u.id) || (!plan && (u.pending || u.order)))?.target);
        }
      }
      if (
        show &&
        !g.done &&
        selected &&
        this.hover >= 0 &&
        ["march", "press", "screen", "withdraw"].includes(mode)
      )
        route(selected, this.hover, true);
      const post = g.commands?.[side];
      if (post && (post.status !== "normal" || $("supply").checked)) {
        const [x, y] = this.pos(post.backup);
        dot(
          c,
          x,
          y,
          Math.max(4, Math.min(15, z * 0.6)),
          post.status === "relocated" ? colors[side] : "#594b38",
        );
        if (z > 14) {
          c.font = "bold 11px Georgia";
          c.fillStyle = "#fff1b3";
          c.fillText("R", x, y + 4);
        }
      }
      for (const i of g.hq) {
        const [x, y] = this.pos(i);
        dot(c, x, y, Math.max(4, Math.min(15, z * 0.6)), colors[Number(i === g.hq[1])]);
        if (z > 14) {
          c.font = "bold 11px Georgia";
          c.fillStyle = "#fff1b3";
          c.fillText("HQ", x, y + 4);
        }
      }
      for (const goal of g.goals) {
        if (goal.radius) {
          for (const i of m.disk(goal.i, goal.radius)) {
            const [xx, yy] = this.pos(i);
            hex(c, xx, yy, z * 0.95);
            c.fillStyle = "#d6a04038";
            c.fill();
            c.strokeStyle = "#785122aa";
            c.lineWidth = 1;
            c.stroke();
          }
        }
        const [x, y] = this.pos(goal.i),
          r = bound(z * 0.57, 6, 20),
          col = colors[goal.owner] || "#624422";
        polygon(
          c,
          [
            [x, y - r],
            [x + r, y],
            [x, y + r],
            [x - r, y],
          ],
          col,
          "#fff2bb",
          2,
        );
        polygon(c, star(x, y, r * 0.62), "#ffe398");
        if (z > 10 && $("labels").checked) {
          const size = bound(z * 0.58, 12, 18);
          c.font = "bold " + size + "px Georgia";
          const width = c.measureText(goal.name).width + 39,
            yy = y - z * 0.87 - size * 0.5;
          c.save();
          c.translate(x, yy);
          c.shadowColor = "#2a210780";
          c.shadowBlur = 4;
          c.shadowOffsetY = 2;
          c.beginPath();
          c.roundRect(-width / 2, -size * 0.84, width, size * 1.68, 3);
          c.fillStyle = "#f9e7be";
          c.fill();
          c.shadowColor = "transparent";
          c.strokeStyle = "#614d31";
          c.lineWidth = 1.5;
          c.stroke();
          c.fillStyle = "#38291c";
          c.fillText(goal.name, -10, size * 0.33);
          dot(c, width * 0.5 - 15, 0, size * 0.64, col);
          c.fillStyle = "#fff4cb";
          c.font = "bold " + Math.round(size * 0.86) + "px Georgia";
          c.fillText(goal.value, width * 0.5 - 15, size * 0.31);
          c.restore();
        }
      }
      const t = this.old ? Math.min(1, (performance.now() - this.start) / 400) : 1;
      if (show)
        for (const u of us) {
          let [x, y] = this.pos(u.i);
          const old = u.turn && u.turn < g.turn;
          if (!old && this.old?.has(u.id)) {
            const [a, b] = this.pos(this.old.get(u.id));
            x += (a - x) * (1 - t) ** 2;
            y += (b - y) * (1 - t) ** 2;
          }
          const pick = selected && (single ? u.id === id : u.c === selected.c);
          if (pick) {
            hex(c, x, y, z * 0.98);
            c.strokeStyle = "#715121";
            c.lineWidth = 5;
            c.stroke();
            c.fillStyle = "#ffda7899";
            c.fill();
            c.strokeStyle = "#ffe080";
            c.lineWidth = 3;
            c.stroke();
          }
          const leader =
            u.side === side && g.members(u.c)[0] === u
              ? m.geo
                ? g.corps[u.c].name.slice(0, 3)
                : GrandGame.roman[g.corps[u.c].number]
              : null;
          counter(c, x, y, z, u, pick, old, leader);
        }
      if (t < 1) this.draw();
      else this.old = null;
      const mini = this.mini.getContext("2d"),
        sx = 400 / this.mw,
        sy = 328 / this.mh;
      if (this.mini.clientWidth) {
        mini.drawImage(this.art, 0, 0, 400, 328);
        mini.fillStyle = "#201b1055";
        mini.fillRect(0, 0, 400, 328);
        for (const obj of [...g.goals, ...(show ? us : [])]) {
          const [x, y] = m.xy(obj.i);
          dot(
            mini,
            x * sx,
            y * sy,
            obj.value ? 7 : 4.3,
            obj.value ? "#fff1ad" : obj.side ? "#ff7459" : "#65b6ff",
          );
        }
        mini.strokeStyle = "#fff1c6";
        mini.lineWidth = 3;
        mini.strokeRect((-a * sx) / z, (-b * sy) / z, (w * sx) / z, (h * sy) / z);
      }
      $("coords").textContent = this.hover < 0 ? m.w + " × " + m.h : "Hex " + this.coord(this.hover);
      $("scale").textContent = Math.round((z * 100) / 28) + "%";
    }
  }
  window.BattleView = BattleView;
})();
