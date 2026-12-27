"""Editorial brutalism: a gig poster on a hard grid. Cut-outs in black and white tiles, a date on its side, one word stacked
until it runs off the top, its last letter falling down the edge, small print and a round badge.

Look and steps from a reel by Charles Liu (@charles.unemployed), measured from its last frames; the words are ours.
All numbers in GRID are parts of the poster's width; the poster is 1 wide and 4/3 high."""
from __future__ import annotations

import datetime
import itertools
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import cut, draw, look
from .draw import rgb
from .pics import PhotoError, files, load, ready, save, see

INK, PAPER = "#050507", "#f3f3f6"
# ground, type, the two big tiles, the two tall tiles
TONES = {
    "dark": (INK, PAPER, PAPER, INK),
    "light": (PAPER, INK, INK, INK),
    "yellow": (INK, PAPER, "#f4ee1e", INK),
    "orange": (INK, "#f08a24", PAPER, INK),
    "pink": (PAPER, INK, "#f23d8e", INK),
    "blue": (INK, PAPER, "#2f4bff", INK),
}
#        x0     y0     x1     y1       (tiles)
GRID = {
    "tall": (.2360, 0, .4377, .4090),
    "big": (.1062, .4375, .6122, .9214),
    "slim": (.6280, .3740, .8927, .9214),
    "wide": (.4375, .9378, 1.0, 1.3334),
}
WORDS = (("SHADOWS", "HOLLOW"), ("MOTIONS", "SLOWER"), ("WINDOWS", "DISTANT"), ("ANSWERS", "FADING"), ("MOMENTS", "BETWEEN"), ("SIGNALS", "HUSHED"))


# ---------- type: every piece is a left origin on a baseline, so Photoshop can set the same line ----------
def _face(size: int):
    return draw.font("helvetica light", size)


def _wide(text: str, size: float, track: float) -> tuple[float, float, list[float]]:
    """Ink left, ink right and the origin of each letter, for a size in pixels. track in thousandths of the size."""
    f = _face(1000)
    xs, x = [], 0.0
    for i, ch in enumerate(text):
        xs.append(x)
        nxt = text[i + 1] if i + 1 < len(text) else ""
        x += f.getlength(ch + nxt) - (f.getlength(nxt) if nxt else 0) + track
    k = size / 1000
    return f.getbbox(text[0], anchor="ls")[0] * k, (xs[-1] + f.getbbox(text[-1], anchor="ls")[2]) * k, [v * k for v in xs]


CAP = .714                                                       # capitals of Helvetica Neue, in parts of the size


def _fit(text: str, width: float, cap: float, track: float) -> float:
    """Size at which the capitals are `cap` high, or smaller if the line would be wider than `width`."""
    size = cap / CAP
    a, b, _ = _wide(text, size, track)
    return size * min(1.0, width / max(1e-6, b - a))


def _line(text: str, x: float, y: float, size: float, track: float = -18, right: bool = False, turn: bool = False) -> dict:
    """x: ink edge (left, or right with right=True), y: baseline. turn: reads upwards; then x is the baseline and y the lower ink edge."""
    a, b, xs = _wide(text, size, track)
    return {"text": text, "x": x if turn else (x - b if right else x - a), "y": y + a if turn else y, "size": size, "track": track, "turn": turn, "ink": (a, b)}


def words(w: float, date: str, word: str, second: str, small: list[str]) -> list[dict]:
    L, R, T = .0197 * w, .9805 * w, []
    if date:
        size = _fit(date, .381 * w, .196 * w, -25)
        T.append(_line(date, L + size * CAP, .4085 * w, size, -25, turn=True))
    if word:
        a, b, _ = _wide(word[-1], 1, 0)
        size = min(_fit(word, .5248 * w, .115 * w, -18), .076 * w / (b - a))      # the falling letter stays clear of the slim tile
        step = size * CAP * 1.132
        y = .3545 * w
        while y > 0:
            T.append(_line(word, R, y, size, right=True))
            y -= step
        y = .3545 * w + step
        while y < .885 * w:
            T.append(_line(word[-1], R, y, size, right=True))
            y += step
    if second:
        a, b, _ = _wide(second[0], 1, 0)
        size = min(_fit(second, .390 * w, .088 * w, -18), .078 * w / (b - a))
        step = size * CAP * 1.17
        y = 1.039 * w
        T.append(_line(second, L, y, size))
        y -= step
        while y - size * CAP > .4375 * w:
            T.append(_line(second[0], L, y, size))
            y -= step
    for text, y, cap in zip(small, (1.078, 1.1565, 1.2784, 1.308), (.0118, .037, .0148, .0148)):
        if text:
            T.append(_line(text, L, y * w, _fit(text, .39 * w, cap * w, -10), -10))
    return T


def typeset(h: int, w: int, lines: list[dict]) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    for t in lines:
        big = 4 if t["size"] < 120 else 2
        f = _face(max(4, round(t["size"] * big)))
        _, b, xs = _wide(t["text"], t["size"], t["track"])
        up, down = math.ceil(t["size"] * .95), math.ceil(t["size"] * .3)
        pad = 4
        one = Image.new("L", (math.ceil(b + 2 * pad + t["size"] * .1) * big, (up + down) * big), 0)
        d = ImageDraw.Draw(one)
        fx, fy = (0, 0) if t["turn"] else (t["x"] % 1, t["y"] % 1)
        for ch, x in zip(t["text"], xs):
            d.text(((pad + x + fx) * big, (up + fy) * big), ch, font=f, fill=255, anchor="ls")
        one = one.resize((one.width // big, one.height // big), Image.Resampling.BOX)
        if t["turn"]:
            one = one.rotate(90, expand=True)
            at = (round(t["x"]) - up, round(t["y"]) + pad - one.height)
        else:
            at = (math.floor(t["x"]) - pad, math.floor(t["y"]) - up)
        im.paste(255, at, one)
    return np.asarray(im, np.float32) / 255


def badge(d: int, text: str) -> tuple[np.ndarray, np.ndarray]:
    """Round badge: (dark disc with letters round it, light star). Letters stand on a ring and repeat until it is full."""
    s = 2
    n = d * s
    c, r = n / 2, n * .365
    ink = Image.new("L", (n, n), 0)
    ImageDraw.Draw(ink).ellipse((c - r, c - r, c + r, c + r), fill=255)
    if text:
        f = draw.font("helvetica medium", round(n * .108))
        unit = f"{text} • "
        turns = max(1, round(2 * math.pi * r * 1.13 / (f.getlength(unit) * 1.12)))
        full = unit * turns
        wide = [f.getlength(ch) for ch in full]
        k = 2 * math.pi / sum(wide)
        at = -math.pi / 2 - .55
        for ch, v in zip(full, wide):
            mid = at + v * k / 2
            g = Image.new("L", (n, n), 0)
            ImageDraw.Draw(g).text((c, c - r * 1.11), ch, font=f, fill=255, anchor="ms")
            ink.paste(255, (0, 0), g.rotate(-math.degrees(mid) - 90, resample=Image.Resampling.BICUBIC, center=(c, c)))
            at += v * k
    star = Image.new("L", (n, n), 0)
    sd = ImageDraw.Draw(star)
    for i in range(4):
        a = i * math.pi / 4
        x, y = math.cos(a) * r * .56, math.sin(a) * r * .56
        sd.line((c - x, c - y, c + x, c + y), fill=255, width=max(2, round(n * .010)))
    small = lambda q: np.asarray(q.resize((d, d), Image.Resampling.LANCZOS), np.float32) / 255
    return small(ink), small(star)


# ---------- the pictures ----------
def subject(path: Path, seen: dict) -> dict:
    a = load(path)
    c = cut.subject(path)
    if c is None:
        raise PhotoError(f"nothing stands out in {path.name}: this look needs a person or a thing that can be cut out")
    q = cv2.imread(str(c), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    if q.shape[:2] != a.shape[:2]:
        q = cv2.resize(q, a.shape[1::-1], interpolation=cv2.INTER_AREA)
    m = q[..., 3]
    n, lab, st, _ = cv2.connectedComponentsWithStats((m > .4).astype(np.uint8))
    if n > 2:                                                      # loose bits go
        keep = np.isin(lab, [i for i in range(1, n) if st[i, 4] > .20 * st[1:, 4].max()]).astype(np.uint8)
        m = m * cv2.dilate(keep, np.ones((9, 9), np.uint8))
        m = m * (cv2.dilate((m > .4).astype(np.uint8) * keep, np.ones((9, 9), np.uint8)) > 0)
    ys, xs = np.where(m > .5)
    H, W = m.shape
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    v = look.lum(q[..., 2::-1])
    s = v[m > .8]
    lo, hi = np.percentile(s, [1.5, 98.5])
    v = np.clip((v - lo) / max(.05, hi - lo), 0, 1)
    mid = float(np.median(v[m > .8]))
    faces = [f for f in seen["faces"] if m[min(H - 1, int((f[1] + f[3] / 2) * H)), min(W - 1, int((f[0] + f[2] / 2) * W))] > .5]
    f = max(faces, key=lambda f: f[2] * f[3], default=None)
    head = None
    if f:
        z = v[int((f[1] + .15 * f[3]) * H): int((f[1] + .85 * f[3]) * H), int((f[0] + .2 * f[2]) * W): int((f[0] + .8 * f[2]) * W)]
        mid = float(np.median(z)) if z.size else mid               # the face decides, not the clothes
        cx = (f[0] + f[2] / 2) * W
        near = m[: int((f[1] + f[3]) * H), max(0, int(cx - .5 * f[2] * W)): int(cx + .5 * f[2] * W) + 1]
        rows = np.where((near > .5).any(1))[0]
        top = max(rows[0] if len(rows) else 0, (f[1] - .75 * f[3]) * H)
        head = (cx, float(top), (f[1] + f[3]) * H)                 # middle, top, chin
    v = v ** (math.log(.5 * mid + .5 * .48) / math.log(min(.97, max(.03, mid))))      # half way to an even middle tone
    touch = {"left": x0 <= 2, "right": x1 >= W - 2, "bottom": y1 >= H - 2 or (m[y1 - 3] > .5).sum() > .30 * (x1 - x0)}
    if touch["bottom"]:                                            # the lowest row that is still a full cut, not a loose fringe
        wide = (m > .5).sum(1)
        y1 = int(np.where(wide >= .7 * wide[int(y1 - .12 * (y1 - y0)):y1].max())[0][-1])
    return {"v": v, "m": m, "box": (x0, y0, x1, y1), "head": head, "touch": touch, "name": path.name}


def full_body(p: dict) -> bool:
    x0, y0, x1, y1 = p["box"]
    return (y1 - y0) / (x1 - x0) > 1.75 and not p["touch"]["bottom"]


def place(p: dict, tile: str, w: int, close: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """The cut-out in its tile: (grey, mask, how much it was enlarged). Straight edges, where the photo ended, are kept at the edge of the tile."""
    gx0, gy0, gx1, gy1 = GRID[tile]
    tw, th = round(gx1 * w) - round(gx0 * w), round(gy1 * w) - round(gy0 * w)
    x0, y0, x1, y1 = p["box"]
    if tile in ("tall", "slim") and full_body(p) and not close:
        k = min(.86 * th / (y1 - y0), .88 * tw / (x1 - x0))
        ox, oy = tw / 2 - k * (x0 + x1) / 2, .94 * th - k * y1
        if tile == "tall":
            oy = .925 * th - k * y1
    else:
        size, top, mid = {"big": (.50, .225, .46), "wide": (.86, .09, .73) if close else (.60, .13, .70), "tall": (.27, .14, .5), "slim": (.24, .13, .5)}[tile]
        head = p["head"] or ((x0 + x1) / 2, y0, y0 + (y1 - y0) * (.16 if full_body(p) else .42))
        long = max(1, head[2] - head[1])
        low = {"big": .38, "wide": .52, "tall": .22, "slim": .22}[tile]
        size = max(min(size, low), min(size, 1.7 * long / th))     # a small head is not blown up until it turns soft
        k = size * th / long
        if p["touch"]["left"] and p["touch"]["right"]:             # both sides are cut by the photo: fill the tile from side to side
            k = max(k, tw / (x1 - x0))
        for _ in range(12):                                        # no cut edge may show: slide first, then come closer
            up = min(top, max(.05, .55 * (1 - k * long / th)))     # a larger head sits higher, so the chin stays in
            ox, oy = mid * tw - k * head[0], max(up * th - k * head[1], th - k * y1)
            if p["touch"]["left"]:
                ox = min(ox, -k * x0)
            if p["touch"]["right"]:
                ox = max(ox, tw - k * x1)
            if oy + k * head[1] <= .34 * th and not (p["touch"]["left"] and ox + k * x0 > 1):
                break
            k *= 1.07
    M = np.float32([[k, 0, ox], [0, k, oy]])
    v, m = p["v"], p["m"]
    if k < .6:                                                     # shrink without shimmer
        s = 1.6 * k
        size = (max(1, round(v.shape[1] * s)), max(1, round(v.shape[0] * s)))
        v, m = (cv2.resize(q, size, interpolation=cv2.INTER_AREA) for q in (v, m))
        M[:, :2] /= size[0] / p["v"].shape[1]
    v = cv2.warpAffine(v, M, (tw, th), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(m, M, (tw, th), flags=cv2.INTER_LINEAR)
    return np.clip(v, 0, 1), np.clip(m, 0, 1), k


def choose(ps: list[dict]) -> dict[str, tuple[int, bool]]:
    """Which photo goes in which tile, and whether that tile comes closer. Every photo is used before one is used twice."""
    def fits(p, tile):
        face = (p["head"][2] - p["head"][1]) if p["head"] else 0
        if tile in ("tall", "slim"):
            return 2.0 * full_body(p) + .3 * (not p["touch"]["left"]) + .3 * (not p["touch"]["right"])
        return min(2.0, face / 350) + .4 * bool(p["head"])
    n = min(len(ps), 8)
    tiles = list(GRID)
    best = max(itertools.product(range(n), repeat=4), key=lambda c: sum(fits(ps[i], t) for i, t in zip(c, tiles)) + 20 * len(set(c)) - .5 * (c[0] == c[2]) - .5 * (c[1] == c[3]))
    return {t: (i, t == "slim" and i == best[0] or t == "wide" and i == best[1]) for i, t in zip(best, tiles)}


def dots(h: int, w: int, dens: np.ndarray | float, g: float, seed: int) -> np.ndarray:
    """Spray of single dots, g pixels wide; dens: how many, 0..1."""
    hh, ww = max(1, round(h / g)), max(1, round(w / g))
    if isinstance(dens, np.ndarray):
        dens = cv2.resize(dens, (ww, hh), interpolation=cv2.INTER_AREA)
    r = np.random.default_rng(seed)
    a = (r.random((hh, ww)) < dens) * r.uniform(.45, 1, (hh, ww))
    return np.clip(cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)


def spray(tile: str, h: int, w: int) -> np.ndarray | float:
    if tile in ("tall", "slim"):
        return .035
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x, y = x / w, y / h
    if tile == "big":
        d = np.hypot(x / .42, (y - .30) / .52)                     # from the left edge
        return .42 * np.clip(1 - d, 0, 1) ** 1.2
    return .40 * np.clip(1 - y / .52 - .25 * np.abs(x - .45), 0, 1) ** 1.3       # from the top edge


def layers(ps: list[dict], w: int, tone: str, date: str, word: str, second: str, small: list[str], ring: str, seed: int = 4, log=print) -> dict:
    """Everything on the poster, bottom to top; `paint` flattens it and psd.build_steps makes a Photoshop file of it."""
    h = round(w * 4 / 3)
    ground, ink, light, dark = TONES[tone]
    u = w / 1080
    L = {"w": w, "h": h, "ground": ground, "ink": ink, "tiles": [], "type": words(w, date, word, second, small)}
    who = choose(ps)
    for i, t in enumerate(GRID):
        x0, y0, x1, y1 = (round(v * w) for v in GRID[t])
        n, close = who[t]
        v, m, k = place(ps[n], t, w, close)
        if k > 1.7:
            log(f"  {ps[n]['name']} is enlarged {k:.1f} times in the {t} tile: a larger photo would be sharper")
        th, tw = v.shape
        colour = light if t in ("big", "wide") else dark
        bright = float(look.lum(rgb(colour).reshape(1, 1, 3))[0, 0]) > .5
        v = v + (v - cv2.GaussianBlur(v, (0, 0), 14 * u)) * .35    # stone-like relief
        v = np.clip(v, 0, 1) * .88 + .03 if bright else np.clip(v, 0, 1) * .84 + .11      # on black the dark clothes still show
        g = np.random.default_rng(seed + i).normal(0, 1, (max(1, round(th / (1.2 * u))), max(1, round(tw / (1.2 * u))))).astype(np.float32)
        v = np.clip(v + cv2.resize(g, (tw, th), interpolation=cv2.INTER_CUBIC) * .022, 0, 1)
        L["tiles"].append({"name": t, "at": (x0, y0, x1, y1), "colour": colour, "spray": dots(th, tw, spray(t, th, tw), 1.4 * u, seed + 10 + i), "spray_colour": INK if bright else PAPER, "grey": v, "mask": m})
    # the dark spray also lies behind the date
    x1, y1 = round(GRID["tall"][0] * w), round(GRID["tall"][3] * w)
    if ground == dark:
        L["tiles"].insert(0, {"name": "date", "at": (0, 0, x1, y1), "colour": dark, "spray": dots(y1, x1, .035, 1.4 * u, seed + 9), "spray_colour": PAPER, "grey": None, "mask": None})
    if ring:
        t = L["tiles"][-1]                                         # the place in the wide tile where it covers least of the picture
        sat = cv2.integral(t["mask"])
        for size in (.164, .132, .106):                            # smaller if there is little room, and none if there is no room
            d = round(size * w)
            covers = lambda x, y: float(sat[y + d, x + d] - sat[y, x + d] - sat[y + d, x] + sat[y, x]) / d ** 2
            edge = round(.012 * w)
            spots = [(covers(x, y) + .15 * math.hypot((x + d / 2) / w - .1345, (y + d / 2) / w - .294), x, y) for x in range(edge, t["mask"].shape[1] - d - edge, max(1, w // 60)) for y in range(edge, t["mask"].shape[0] - d - edge, max(1, w // 60))]
            _, bx, by = min(spots)
            if covers(bx, by) < .01:
                break
        else:
            return L
        bx, by = bx + t["at"][0], by + t["at"][1]
        disc, star = badge(d, ring)
        b = float(look.lum(rgb(light).reshape(1, 1, 3))[0, 0]) > .5
        L["badge"] = {"at": (bx, by, bx + d, by + d), "disc": disc, "star": star, "colours": (INK, light) if b else (PAPER, light)}
    return L


def paint(L: dict) -> np.ndarray:
    a = np.zeros((L["h"], L["w"], 3), np.float32) + rgb(L["ground"])
    over = lambda at, m, c: a.__setitem__((slice(at[1], at[3]), slice(at[0], at[2])), a[at[1]:at[3], at[0]:at[2]] * (1 - m[..., None]) + c * m[..., None])
    for t in L["tiles"]:
        x0, y0, x1, y1 = t["at"]
        a[y0:y1, x0:x1] = rgb(t["colour"])
        over(t["at"], t["spray"], rgb(t["spray_colour"]))
        if t["mask"] is not None:
            over(t["at"], t["mask"], t["grey"][..., None])
    if "badge" in L:
        b = L["badge"]
        over(b["at"], b["disc"], rgb(b["colours"][0]))
        over(b["at"], b["star"], rgb(b["colours"][1]))
    m = typeset(L["h"], L["w"], L["type"])[..., None]
    return a * (1 - m) + rgb(L["ink"]) * m


def run(target: str | list, tones: str = "dark", width: int = 2160, date: str | None = None, word: str | None = None, second: str | None = None, small: list[str] | None = None, ring: str | None = None,
        seed: int = 4, together: bool = False, name: str | None = None, out: Path | None = None, psd: bool = False, layers_only: bool = False, log=print) -> list[Path]:
    """One poster for every photo, or one for all of them with together=True."""
    from .make import OUT, one_at_a_time, retire
    from .make import small as post
    out = out or OUT / "brutal"
    todo = list(TONES) if tones == "all" else [t.strip() for t in tones.split(",")]
    for t in todo:
        if t not in TONES:
            raise PhotoError(f"no colour called {t}. Ready: {', '.join(TONES)}")
    photos = []
    for t in [target] if isinstance(target, str) else target:
        p = Path(t).expanduser()
        photos += files(p) if p.is_dir() else [p]
    if not photos:
        raise PhotoError(f"no photos in {target}")
    date, word, second, ring = (" ".join(t.split()) if t else t for t in (date, word, second, ring))      # no line breaks or doubled spaces
    now = datetime.date.today()
    date = f"{now.month}.{now.day}" if date is None else date
    made = []
    with one_at_a_time():
        cache = out / "work" / "cache"
        got = []
        for f in photos:
            r = ready(f, cache)
            try:
                got.append((f, subject(r, see([r], cache)[0])))
            except PhotoError as e:
                if len(photos) == 1:
                    raise
                log(f"  skipped: {e}")
        if not got:
            raise PhotoError("none of these photos has something that can be cut out")
        sets = [(name or f"{got[0][0].stem}-and-{len(got) - 1}", [p for _, p in got])] if together and len(got) > 1 else [(name or f.stem, [p]) for f, p in got]
        for i, (stem, ps) in enumerate(sets):
            t0 = time.time()
            a, b = WORDS[(seed + i) % len(WORDS)]
            one, two = (a if word is None else word.upper()), (b if second is None else second.upper())
            fine = [s.upper() for s in small] if small is not None else ["PHOTOGRAPHS / BLACK AND WHITE", "VOLUME ONE", "PRINTED AT HOME", f"NO. {i + 1:02d}"]
            for t in todo:
                L = layers(ps, width, t, date, one, two, fine, "LOOK TWICE" if ring is None else ring.upper(), seed + i, log if t == todo[0] else lambda *_: None)
                fn = f"{stem}_{t}.jpg"
                b8 = paint(L)
                for q, how in ((out / fn, save), (out / "to-post-1080" / fn, post)):
                    retire(q)
                    how(b8, q)
                made.append(out / fn)
                if (psd or layers_only) and t == todo[0]:
                    from .psd import brutal
                    made.append(brutal(L, out / f"{stem}_{t}.psd", out / "work" / "psd" / stem, log, show=layers_only, start=not layers_only))
            log(f"  {stem}: {', '.join(todo)}  {width} x {round(width * 4 / 3)}  {time.time() - t0:.0f} s")
    return made
