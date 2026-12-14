"""Richer pure-public fog-of-war board renderer & briefing for independent v2.

Still strictly fog-of-war: never exposes corps.goal, historical names, seed,
or private simulator state. Adds public unit types, readiness/supply cues, and
numeric corps labels on the board so the VLM can ground actor slots visually.
"""
from __future__ import annotations

import numpy as np

from research.independent.observation import terrain_image

RULES_V2 = (
    "Play a simultaneous 64x64 hex campaign. Blue/cyan pieces are yours "
    "(square=line, diamond=light, triangle=horse, white-edge=guard, cross=staff; "
    "dim=low morale/fatigue or unsupplied); numbered labels mark your corps groups. "
    "Red circles are reported opposition (bright=fresh, muted=stale), dim terrain is unseen, "
    "yellow rings are objectives. Coordinates are zero-based (x east, y south). "
    "Issue legal orders to groups or pieces, or end planning. Orders persist across turns. "
    "Modes: march, press, screen, rally, hold, reserve, withdraw. "
    "Only an organized side can win; otherwise higher sustained objective value wins."
)


def _unit_color(u: dict) -> tuple[str, str | None]:
    utype = u.get("type", "line")
    ready = bool(u.get("supplied")) and u.get("morale", 100) >= 45 and u.get("fatigue", 0) <= 60
    if utype == "guard":
        return ("#5ce1e6" if ready else "#3c8594", "#ffffff")
    if utype == "horse":
        return ("#7dd3fc" if ready else "#467091", None)
    if utype == "light":
        return ("#38bdf8" if ready else "#35668a", None)
    if utype == "staff":
        return ("#e0f2fe" if ready else "#7b93a8", "#1e3a8a")
    return ("#51bfff" if ready else "#3d5e99", None)


def draw_v2(obs: dict, terrain: np.ndarray, board_mode: str = "intact", seed: int = 0):
    from PIL import Image, ImageDraw

    w, h = int(obs["width"]), int(obs["height"])
    visible = np.asarray(obs["visible"]).reshape(h, w)
    rgb = np.where(visible[:, :, None], terrain, terrain // 2)
    image = Image.new("RGB", (w * 6 + 3, h * 6))
    for y in range(h):
        row = Image.fromarray(rgb[y : y + 1]).resize((w * 6, 6), Image.Resampling.NEAREST)
        image.paste(row, (3 * (y & 1), y * 6))
    d = ImageDraw.Draw(image)

    def center(i: int) -> tuple[int, int]:
        y, x = divmod(int(i), w)
        return x * 6 + 3 + 3 * (y & 1), y * 6 + 3

    # Enemy contacts (red circles, brighter if seen this turn)
    for ct in obs["contacts"]:
        cx, cy = center(ct["i"])
        fill = "#ff4d4d" if ct.get("turn") == obs["turn"] else "#a3676a"
        d.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=fill)

    # Friendly units encoded by public type + readiness
    for u in obs["units"]:
        cx, cy = center(u["i"])
        fill, outline = _unit_color(u)
        utype = u.get("type", "line")
        if utype == "light":
            d.polygon([(cx, cy - 3), (cx + 3, cy), (cx, cy + 3), (cx - 3, cy)], fill=fill)
        elif utype == "horse":
            d.polygon([(cx, cy - 3), (cx + 3, cy + 2), (cx - 3, cy + 2)], fill=fill)
        elif utype == "staff":
            d.line((cx - 3, cy, cx + 3, cy), fill=fill, width=2)
            d.line((cx, cy - 3, cx, cy + 3), fill=fill, width=2)
        else:
            d.rectangle((cx - 2, cy - 2, cx + 2, cy + 2), fill=fill, outline=outline)

    # Objectives (yellow rings + value pips)
    for g in obs["goals"]:
        cx, cy = center(g["i"])
        r = 6 + min(int(g.get("value", 1)), 4)
        color = "#4ade80" if g.get("owner") == obs["side"] else "#ffdb49" if g.get("owner", -1) < 0 else "#f97316"
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=2)

    # Public numeric corps index labels at each active corps' lead piece (0..N)
    units_by_id = {u["id"]: u for u in obs["units"]}
    for idx, c in enumerate(obs["corps"]):
        active = [units_by_id[uid] for uid in c["ids"] if uid in units_by_id]
        if active:
            cx, cy = center(active[0]["i"])
            d.text((max(0, cx - 3), max(0, cy - 11)), str(idx), fill="#ffffff")

    out = image.resize((384, 384), Image.Resampling.NEAREST)
    if board_mode == "intact":
        return out
    arr = np.asarray(out)
    if board_mode == "blank":
        return Image.fromarray(np.full_like(arr, 96))
    if board_mode == "shuffled":
        patch = 16
        hh, ww, cc = arr.shape
        blocks = arr.reshape(hh // patch, patch, ww // patch, patch, cc).transpose(0, 2, 1, 3, 4)
        flat = blocks.reshape(-1, patch, patch, cc)
        rng = np.random.default_rng([seed, int(obs["turn"]), int(obs["side"]), 7919])
        perm = rng.permutation(len(flat))
        shuf = flat[perm].reshape(hh // patch, ww // patch, patch, patch, cc).transpose(0, 2, 1, 3, 4).reshape(hh, ww, cc)
        return Image.fromarray(shuf)
    raise ValueError(f"Unsupported board_mode: {board_mode}")


def prompt_v2(obs: dict, limit: int) -> str:
    w = int(obs["width"])

    def xy(i: int) -> str:
        return f"{i % w},{i // w}"

    def fmt_order(o: dict) -> str:
        return o["mode"] + ("@" + xy(o["target"]) if o.get("target", -1) >= 0 else "")

    lines = [f'Turn {obs["turn"]}/{limit} {obs["weather"]} contacts={len(obs["contacts"])}. Goals (x,y val owner)']
    for g in obs["goals"]:
        owner = "neutral" if g["owner"] < 0 else "ours" if g["owner"] == obs["side"] else "theirs"
        lines.append(f'{xy(g["i"])} {g["value"]} {owner}')

    lines.append("Friendly armies (status coh% ready%)")
    for i, a in enumerate(obs["strategy"]["armies"]):
        committed = max(float(a.get("committed", 1)), 1.0)
        ready_pct = int(round(100.0 * float(a.get("ready", 0)) / committed))
        lines.append(f'{i} {a["status"]} {a["cohesion"]}% {ready_pct}%')

    lines.append("Group n types hp% mor% sup lead order")
    units = {u["id"]: u for u in obs["units"]}
    for i, c in enumerate(obs["corps"]):
        active = [units[k] for k in c["ids"] if k in units]
        if not active:
            continue
        counts: dict[str, int] = {}
        for u in active:
            code = u.get("type", "line")[0]
            counts[code] = counts.get(code, 0) + 1
        mix = "".join(f"{k}{v}" for k, v in sorted(counts.items()))
        hp = int(round(np.mean([u.get("hp", 0) for u in active])))
        mor = int(round(np.mean([u.get("morale", 0) for u in active])))
        sup = sum(1 for u in active if u.get("supplied"))
        pending = c.get("pending")
        suffix = f' -> {fmt_order(pending)} t{pending["at"]}' if pending else ""
        lines.append(f'{i} {len(active)} {mix} {hp} {mor} {sup}/{len(active)} {xy(active[0]["i"])} {fmt_order(c["order"])}{suffix}')
    return "\n".join(lines)


__all__ = ["RULES_V2", "draw_v2", "prompt_v2", "terrain_image"]
