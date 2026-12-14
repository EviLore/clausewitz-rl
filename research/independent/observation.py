"""Seat-limited board and rule text. Do not serialize raw engine objects to the model."""
import numpy as np

RULES = (
    "Play a simultaneous hex board game. Blue is yours, red is reported opposition, "
    "dim cells are unseen, yellow rings are goals. Coordinates are zero based, x east, y south. "
    "Each turn submit up to five orders to groups or pieces, or end planning. Orders persist. "
    "Modes: march, press, screen, rally, hold, reserve, withdraw. Orders can be delayed. "
    "Only an organized side can win. If both stay organized, higher sustained goal value wins. "
    "A goal needs ownership and supplied ready strength at least half the opponent's nearby "
    "on four of the final six checks including the last. Equal points or mutual collapse draw."
)


def terrain_image(tiles, width):
    rgb = []
    for t in tiles:
        rgb.append((45, 70, 104) if not t["cost"] else
                   (184, 151, 102) if t.get("village") else
                   (200, 188, 150) if t.get("road") else
                   (51, 99, 73) if t.get("trees") else
                   (int(82+60*t["z"]), int(105+55*t["z"]), 85))
    return np.clip(np.array(rgb).reshape(-1, width, 3), 0, 255).astype(np.uint8)


def draw(obs, terrain):
    from PIL import Image, ImageDraw

    w, h = obs["width"], obs["height"]
    visible = np.array(obs["visible"]).reshape(h, w)
    rgb = np.where(visible[:, :, None], terrain, terrain // 2)
    image = Image.new("RGB", (w*6+3, h*6))
    for y in range(h):
        row = Image.fromarray(rgb[y:y+1]).resize((w*6, 6), Image.Resampling.NEAREST)
        image.paste(row, (3*(y&1), y*6))
    d = ImageDraw.Draw(image)

    def box(i, r):
        y, x = divmod(i, w)
        x, y = x*6+3+3*(y&1), y*6+3
        return (x-r, y-r, x+r, y+r)

    for u in obs["contacts"]:
        d.ellipse(box(u["i"], 2), fill="#ff5252" if u["turn"] == obs["turn"] else "#a77073")
    for u in obs["units"]:
        d.rectangle(box(u["i"], 2), fill="#51bfff" if u["supplied"] else "#4162a6")
    for g in obs["goals"]:
        d.ellipse(box(g["i"], 6), outline="#ffdb49", width=2)
    return image.resize((384, 384), Image.Resampling.NEAREST)


def prompt(obs, limit):
    def xy(i):
        return f'{i%obs["width"]},{i//obs["width"]}'
    def order(o):
        return o["mode"] + ("@"+xy(o["target"]) if o.get("target", -1) >= 0 else "")
    text = [f'Turn {obs["turn"]}/{limit} {obs["weather"]}. Goals (x,y value owner)']
    for g in obs["goals"]:
        owner = "neutral" if g["owner"] < 0 else "ours" if g["owner"] == obs["side"] else "theirs"
        text.append(f'{xy(g["i"])} {g["value"]} {owner}')
    text.append("Friendly armies (cohesion)")
    for i, a in enumerate(obs["strategy"]["armies"]):
        text.append(f'{i} {a["status"]} {a["cohesion"]}%')
    text.append("Group, pieces, first position, current order, pending")
    units = {u["id"]: u for u in obs["units"]}
    for i, c in enumerate(obs["corps"]):
        active = [units[k] for k in c["ids"] if k in units]
        if active:
            pending = c["pending"]
            suffix = f' -> {order(pending)} t{pending["at"]}' if pending else ""
            text.append(f'{i} {len(active)} {xy(active[0]["i"])} {order(c["order"])}{suffix}')
    return "\n".join(text)
