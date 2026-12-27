"""Combo: the shape comes from one world, the material from another. One photo becomes four posters:
  foil    a line engraving stamped in holographic foil on black
  chrome  the photo mirrored in a drop of liquid chrome on grey paper
  gold    the person in front of an embossed gold leaf disc
  glass   an ink wash with a red sun, a third of it behind ribbed glass

Idea from a reel by Charles Liu (@charles.unemployed), measured from its frames; pictures, words and ornaments are ours.
Positions are parts of the poster's width; the poster is 1 wide and 4/3 high.
Every poster is a list of layers. `paint` and the Photoshop file both use that same list."""
from __future__ import annotations

import datetime
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import brutal, draw, look
from .draw import rgb
from .fade import warp, worms
from .look import lum, smooth
from .pics import PhotoError, files, load, ready, save, see

MATERIALS = ("foil", "chrome", "gold", "glass")
FACES = {"old italic": "HoeflerText-Italic", "old": "HoeflerText-Regular", "basker italic": "Baskerville-SemiBoldItalic", "helvetica black": "HelveticaNeue-CondensedBlack", "helvetica medium": "HelveticaNeue-Medium",
         "helvetica bold": "HelveticaNeue-Bold", "mono": "Menlo-Regular", "mincho": "HiraMinProN-W6"}
# title, then the small texts in the order in which --lines replaces them
WORDS = {"foil": ("Drawn\nby the\nlight", "tilt it,\nit answers", "plate I\nafter a\nphotograph", "LINE ENGRAVING · HOLOGRAPHIC FOIL\nONE INK, EVERY COLOUR"),
         "chrome": ("MOLTEN", "MATERIAL\nLIQUID CHROME", "SOURCE\nONE PHOTOGRAPH", "SURFACE\nPOLISHED", "DATE\n{date}"),
         "gold": ("Gilded", "GOLD LEAF\nPRESSED BY HAND", "ONE PORTRAIT\nON BLACK", "NO. 01\nONE OF ONE", "BEST SEEN\nBY LOW\nLIGHT"),
         "glass": ("Half Seen", "INK ON PAPER,\nTHEN RIBBED GLASS", "BEST LIGHT, LAST HOUR", "KEEP DRY", "静寂", "墨と硝子")}


# ---------------------------------------------------------------- type and layers

def text(s: str, x: float, y: float, size: float, face: str, ink, w: int, align: str = "l", track: float = 0, sx: float = 1.0) -> dict:
    """x, y (baseline) and size in parts of the width; track in thousandths of the size, as in Photoshop."""
    f = draw.font(face, 1000)
    long = (f.getlength(s) + track * max(0, len(s) - 1)) / 1000 * size * sx
    return {"text": s, "x": (x - {"l": 0, "r": long, "c": long / 2}[align]) * w, "y": y * w, "size": size * w, "sx": sx, "track": track, "face": face, "font": FACES[face], "ink": rgb(ink)}


def rows(s: str, x: float, y: float, step: float, size: float, face: str, ink, w: int, align: str = "l", track: float = 0, sx: float = 1.0, wide: float | None = None) -> list[dict]:
    """Lines under each other; long ones get smaller so that they stay on the poster (or within `wide`)."""
    f = draw.font(face, 1000)
    room = wide or {"l": .975 - x, "r": x - .025, "c": 2 * min(x, 1 - x) - .05}[align]
    long = max(((f.getlength(r) + track * max(0, len(r) - 1)) / 1000 * size * sx for r in s.split("\n")), default=0)
    size *= min(1, room / max(long, 1e-6))
    return [text(r, x, y + i * step, size, face, ink, w, align, track, sx) for i, r in enumerate(s.split("\n")) if r.strip()]


def typeset(h: int, w: int, t: dict) -> np.ndarray:
    big = 2 if t["size"] > 150 else 4
    f = draw.font(t["face"], round(t["size"] * big))
    pad = math.ceil(t["size"] * .4)
    up, down = math.ceil(t["size"] * 1.1), math.ceil(t["size"] * .4)
    step = t["track"] / 1000 * t["size"] * big
    im = Image.new("L", (math.ceil(f.getlength(t["text"]) + step * len(t["text"])) + 2 * pad * big, (up + down) * big), 0)
    d = ImageDraw.Draw(im)
    if step:
        for i, ch in enumerate(t["text"]):
            d.text((pad * big + f.getlength(t["text"][:i + 1]) - f.getlength(ch) + i * step, (up + t["y"] % 1) * big), ch, font=f, fill=255, anchor="ls")
    else:
        d.text((pad * big, (up + t["y"] % 1) * big), t["text"], font=f, fill=255, anchor="ls")
    im = im.resize((max(1, round(im.width / big * t["sx"])), up + down), Image.Resampling.LANCZOS)
    out = Image.new("L", (w, h), 0)
    out.paste(im, (round(t["x"] - pad * t["sx"]), math.floor(t["y"]) - up))
    return np.asarray(out, np.float32) / 255


def lay(name: str, colour, alpha=None, mode: str = "normal", clip: bool = False) -> dict:
    return {"name": name, "rgb": colour, "a": alpha, "mode": mode, "clip": clip}


def paint(L: dict) -> np.ndarray:
    h, w = L["h"], L["w"]
    a, base = np.zeros((h, w, 3), np.float32), np.ones((h, w), np.float32)
    for q in L["stack"]:
        if "text" in q:
            m, c, mode = typeset(h, w, q), q["ink"], q.get("mode", "normal")
        else:
            m, c, mode = (np.ones((h, w), np.float32) if q["a"] is None else np.clip(q["a"], 0, 1)), np.clip(q["rgb"], 0, 1), q["mode"]
        if q.get("clip"):
            m = m * base
        else:
            base = m
        c = a * c if mode == "multiply" else 1 - (1 - a) * (1 - c) if mode == "screen" else c
        a = a + (c - a) * m[..., None]
    return np.clip(a, 0, 1)


# ---------------------------------------------------------------- the photo

def subject(path: Path, seen: dict) -> dict:
    p = brutal.subject(path, seen)
    p["rgb"] = load(path)
    H, W = p["m"].shape
    y, x = np.mgrid[:H, :W].astype(np.float32)
    if p["touch"]["left"]:                                         # where the photo ends in the middle of a body it fades out instead of showing a cut
        p["m"] = p["m"] * smooth(x, 0, .07 * W)
    if p["touch"]["right"]:
        p["m"] = p["m"] * smooth(W - x, 0, .07 * W)
    return p


def place(p: dict, w: int, top: float, foot: float, cx: float, head: float, wide: float = .9, whole: bool = True) -> tuple[float, float, float]:
    """Scale and position: the head at most `head` high, the body down to `foot`; whole: also fit the full figure."""
    x0, y0, x1, y1 = p["box"]
    q = p["head"]
    tall = (q[2] - q[1]) if q else (y1 - y0) * (.15 if brutal.full_body(p) else .34)
    k = head * w / max(1, tall)
    if whole or not q:
        k = min(k, (foot - top) * w / (y1 - y0) if not p["touch"]["bottom"] else 9e9, wide * w / (x1 - x0))
    k = min(k, 3.4 * max(1, w / 2160))
    if p["touch"]["bottom"] or not whole:
        k = max(k, (foot - top) * w / (y1 - y0) * (.80 if whole else 1.0))
        oy = max(top * w - k * y0, foot * w - k * y1)
    else:
        oy = foot * w - k * y1
    mid = q[0] if q and (p["touch"]["bottom"] or not whole) else (x0 + x1) / 2
    return k, cx * w - k * mid, oy


def tone(p: dict, k: float, ox: float, oy: float, w: int, h: int, clip: float = 2.2) -> tuple[np.ndarray, np.ndarray]:
    v, m = warp(p["v"].astype(np.float32), k, ox, oy, w, h), warp(p["m"], k, ox, oy, w, h)
    g = cv2.createCLAHE(clip, (6, 8)).apply((v * 255).astype(np.uint8)).astype(np.float32) / 255
    return .5 * v + .5 * g, m


# ---------------------------------------------------------------- foil

def engrave(v: np.ndarray, m: np.ndarray, pitch: float, w: int) -> np.ndarray:
    """White lines on black: they bend with the form and get wider with the light; a second set crosses in the brightest parts."""
    h = v.shape[0]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    form = cv2.GaussianBlur(v, (0, 0), .008 * w)
    fine = np.clip(v + 1.1 * (v - cv2.GaussianBlur(v, (0, 0), .0035 * w)) + .5 * (v - cv2.GaussianBlur(v, (0, 0), .02 * w)), 0, 1)
    out = np.zeros_like(v)
    for turn, bend, cut in ((-18, .052, 0.0), (58, -.030, .60)):
        a = math.radians(turn)
        f = (y * math.cos(a) + x * math.sin(a) + bend * w * form) / pitch
        wave = np.abs(2 * (f - np.floor(f)) - 1)                   # 1 in the middle of a line, 0 between two
        t = np.clip((fine - cut) / (1 - cut), 0, 1)
        t = .05 * (cut == 0) + .80 * t ** 1.15
        out = np.maximum(out, np.clip((wave - (1 - t)) * pitch / 2 + .5, 0, 1) * smooth(t, .02, .09))
    b = cv2.GaussianBlur(m, (0, 0), max(.8, .0009 * w))
    edge = np.clip(4 * b * (1 - b), 0, 1) ** 2 * smooth(v, .0, .5) * .8
    return np.maximum(out * m, edge * .9)


def spectrum(t: np.ndarray) -> np.ndarray:
    """0..1: orange, yellow, green, cyan, blue, violet, as light on a foil."""
    at = np.float32([0, .16, .34, .52, .72, 1])
    c = np.stack([rgb(q) for q in ("#ff6a1f", "#ffd23a", "#4dff6a", "#2ff0ff", "#4a66ff", "#a04dff")])
    return np.stack([np.interp(t, at, c[:, i]) for i in range(3)], -1).astype(np.float32)


def foil(p: dict, w: int, words: list[str], seed: int) -> list[dict]:
    h, u = round(w * 4 / 3), w / 1080
    y, x = np.mgrid[:h, :w].astype(np.float32) / w
    k, ox, oy = place(p, w, .385, 1.197, .575, .37)
    v, m = tone(p, k, ox, oy, w, h)
    m = m * (y < 1.1975)
    line = engrave(v, m, 4.6 * u, w)
    form = cv2.GaussianBlur(v, (0, 0), .022 * w)
    b = 1.75 * (x * .80 + y * .60) + .42 * form + .20 * look.noise(h, w, .24 * w, seed)
    b = b - np.floor(b)
    amount = smooth(b, .02, .10) * (1 - smooth(b, .50, .62))
    colour = spectrum(np.clip((b - .04) / .54, 0, 1))
    sheen = .30 + .62 * smooth(form + .25 * look.noise(h, w, .16 * w, seed + 1), .15, .75)
    silver = sheen[..., None] * rgb("#e6e6ee")
    ground = np.clip(rgb("#070707") * (1 + .35 * look.noise(h, w, .03 * w, seed + 2)[..., None] * .4) + look.noise(h, w, 1.3 * u, seed + 3)[..., None] * .004, 0, 1)
    glow = cv2.GaussianBlur(line * amount, (0, 0), .008 * w) * .34
    title, a, c, f = words
    big = rows(title, .057, .172, .110, .108, "old italic", "#8d8d95", w)
    st = [lay("Black paper", ground), lay("Glow of the foil", colour, glow, "screen"), lay("Engraving, silver", silver, line), lay("Holographic colour", colour, amount * .96, clip=True)]
    shine = .5 + .5 * np.sin((x * .8 + y * 1.3) * 17 + 1.2 * look.noise(h, w, .2 * w, seed + 4))
    for t in big:
        st += [t, lay("Sheen", rgb("#d6d6de"), shine * .42, clip=True)]
    st += rows(a, .943, .114, .029, .0235, "old italic", "#dcdcda", w, "r") + rows(c, .057, 1.105, .0285, .0235, "old italic", "#dcdcda", w)
    st += [lay("Rule", rgb("#bdbdba"), draw.box((h, w), .057 * w, 1.2005 * w, .886 * w, max(1, 1.1 * u)))]
    return st + rows(f, .057, 1.244, .0295, .0172, "old", "#dcdcda", w, track=110)


# ---------------------------------------------------------------- chrome

def studio(t: np.ndarray) -> np.ndarray:
    """What polished metal shows of a photo studio; t: -1 looks up, 1 looks down."""
    v = np.interp(t, [-1, -.72, -.45, -.30, -.12, -.03, .05, .22, .45, .70, 1], [.98, .92, .50, .80, .97, .30, .04, .10, .55, .86, .30])
    return v.astype(np.float32)


def chrome(p: dict, w: int, words: list[str], seed: int) -> list[dict]:
    h, u = round(w * 4 / 3), w / 1080
    y, x = np.mgrid[:h, :w].astype(np.float32) / w
    paper = np.clip(rgb("#d9d6cc") * (1 + .012 * look.noise(h, w, .08 * w, seed)[..., None] + .020 * look.noise(h, w, 1.5 * u, seed + 1)[..., None]), 0, 1)
    H, W = p["m"].shape
    a = p["rgb"]
    # the photo lies behind the drop at a size where a middle part of it keeps its own shape
    cx, cy, rx, ry = .5, .672, .418, .412
    q = p["head"]
    x0, y0, x1, y1 = p["box"]
    cover = max(2.28 * rx * w / W, 2.28 * ry * w / H)
    k = max(cover, min(.30 * w / max(1, q[2] - q[1]) if q else 9e9, 1.45 * ry * w / (y1 - y0), 1.6 * cover))
    fx, fy = (q[0], q[2] + .25 * (q[2] - q[1])) if q else ((x0 + x1) / 2, (y0 + y1) / 2)
    fy = max(fy, y0 + (ry * .80) * w / k)
    fx, fy = (min(max(v, 1.10 * r * w / k), n - 1.10 * r * w / k) if 2.2 * r * w / k < n else n / 2 for v, r, n in ((fx, rx, W), (fy, ry, H)))
    if q:                                                          # a large head stays whole inside the drop; above the photo its upper edge simply goes on
        fy = min(fy, q[1] + .66 * ry * w / k)
    small = min(1.0, 1.7 * k)
    src = cv2.resize(a, None, fx=small, fy=small, interpolation=cv2.INTER_AREA) if small < 1 else a
    pick = lambda X, Y: np.clip(cv2.remap(src, (X * small).astype(np.float32), (Y * small).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1)      # beyond the photo its edge goes on: a mirror would show a second face

    out, cover_m, lip = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    drops = [(cx, cy, rx, ry, True), (.083, .985, .034, .040, False), (.145, 1.060, .017, .015, False), (.932, .345, .028, .024, False)]
    for n, (X, Y, RX, RY, main) in enumerate(drops):
        th = np.arctan2(y - Y, x - X)
        wob = 1 + (.034 * np.sin(2 * th + .6) + .024 * np.sin(3 * th + 2.1) + .010 * np.sin(5 * th + 4)) * (1 if main else 1.6)
        pw = 2.35 if main else 2.0
        d = ((np.abs(x - X) / RX) ** pw + (np.abs(y - Y) / RY) ** pw) ** (1 / pw) / wob
        m = np.clip((1 - d) * RX * w + .5, 0, 1)
        if main:                                                   # the middle keeps its shape, towards the rim more and more of the scene is squeezed in
            push = 1 + .62 * smooth(d, .62, 1.0) * d ** 6
            c = pick(fx + (x - X) * w / k * push, fy + (y - Y) * w / k * push)
            c = c + (c - .5) * .16 * (1 - np.abs(2 * c - 1))
        else:
            c = pick(W / 2 + (x - X) / RX * W * .5 * (1 + .5 * d ** 3), H / 2 + (y - Y) / RY * H * .5 * (1 + .5 * d ** 3))
        t = np.clip(np.sin(th) * smooth(d, .55, 1.02) + .10 * look.noise(h, w, .10 * w, seed + 5 + n), -1, 1)
        metal = studio(t)[..., None] * rgb("#f2f4f8")
        rim = smooth(d, .885 if main else .50, .985)
        c = c * (1 - .50 * smooth(d, .70, .95))[..., None]
        c = c * (1 - rim[..., None]) + metal * rim[..., None]
        c = c * (1 - .75 * smooth(d, .975, 1.0))[..., None]
        # a window light, bent like the surface
        gx, gy = (x - X) / RX, (y - Y) / RY
        r, g = np.hypot(gx, gy), np.degrees(np.arctan2(-gy, gx))
        win = smooth(r, .74, .765) * (1 - smooth(r, .845, .87)) * smooth(g, 28, 30) * (1 - smooth(g, 62, 64)) * (1 - .9 * (np.abs(g - 45) < 1.0))
        win2 = smooth(r, .80, .83) * (1 - smooth(r, .86, .89)) * smooth(g, -158, -150) * (1 - smooth(g, -120, -112)) * .55
        c = c + (1 - c) * np.clip(win * .86 + win2, 0, 1)[..., None]
        out = out * (1 - m[..., None]) + np.clip(c, 0, 1) * m[..., None]
        cover_m = np.maximum(cover_m, m)
    sh = cv2.warpAffine(cover_m, np.float32([[1, 0, .006 * w], [0, 1, .016 * w]]), (w, h))
    shadow = (.52 * cv2.GaussianBlur(sh, (0, 0), .010 * w) + .26 * cv2.GaussianBlur(sh, (0, 0), .035 * w)) * (1 - cover_m)
    # around it the same photo as a pale pencil print
    kb = max(1.0 * w / W, .896 * w / H) * 1.04
    g = warp(lum(a), kb, w / 2 - kb * (x0 + x1) / 2 if abs(kb * W - w) > w * .4 else (w - kb * W) / 2, (.670 * w - kb * H / 2), w, h)
    lines = np.clip(.5 + 5 * (cv2.GaussianBlur(g, (0, 0), .004 * w) - g), 0, 1)
    ink = np.clip(.40 * smooth(1 - g, .45, 1.0) + .60 * smooth(lines, .56, .95), 0, 1)
    ink = ink * (.55 + .45 * (worms(h, w, 2.4 * u, seed + 9) < .35 + .6 * ink)) * draw.box((h, w), 0, .222 * w, w, .896 * w) * .58
    st = [lay("Grey paper", paper), lay("The photo as a pencil print", rgb("#3a3833"), ink), lay("Shadow", rgb("#1c1b1a"), shadow, "multiply"), lay("Liquid chrome", out / np.maximum(cover_m, 1e-3)[..., None], cover_m)]
    title, *table = words
    f = draw.font("helvetica black", 1000)
    long = f.getlength(title) / 1000
    size = .150 / .714
    sx = .894 / (long * size)
    if sx > 1.42:
        sx = 1.42
    if sx < .78:
        size *= sx / .78
        sx = .78
    t = text(title, .5, .235, size, "helvetica black", "#14110e", w, "c", sx=sx)
    t["mode"] = "multiply"
    worn = np.clip(look.noise(h, w, 1.7 * u, seed + 11) * .5 - .10, 0, .30)
    st += [t, lay("Dry print", rgb("#d9d6cc"), worn, clip=True)]
    ys = [1.1405, 1.1795, 1.218, 1.2565, 1.295]
    rule = np.zeros((h, w), np.float32)
    for i, q in enumerate(ys):
        rule = np.maximum(rule, draw.box((h, w), .053 * w, q * w, .892 * w, (2.4 if i == 0 else 1.0) * u))
    st.append(lay("Rules", rgb("#1a1815"), rule))
    for i, r in enumerate(table[:4]):
        l, _, v = r.partition("\n")
        st += rows(l, .053, ys[i] + .0285, 0, .0232, "helvetica medium", "#1a1815", w, track=25, wide=.43) + rows(v, .499, ys[i] + .0285, 0, .0268, "helvetica bold", "#14110e", w, wide=.445)
    return st


# ---------------------------------------------------------------- gold

def ornament(n: int = 512) -> np.ndarray:
    """One repeat of our own scroll border, as a height."""
    im = np.zeros((n, 2 * n), np.uint8)
    at = lambda pts: (np.float32(pts) * 16 * n).astype(np.int32).reshape(-1, 1, 2)
    for s, cx, cy in ((1, .5, .56), (-1, 1.5, .44)):               # two spirals, up and down, joined by a wave
        a = np.linspace(0, 3.6 * math.pi, 160)
        r = .055 + .27 * (a / a[-1]) ** .9
        cv2.polylines(im, [at(np.stack([cx + r * np.cos(a * s - .8), cy + s * r * np.sin(a) * .95], 1))], False, 255, max(2, n // 22), cv2.LINE_AA, 4)
        cv2.circle(im, (int(cx * n * 16), int(cy * n * 16)), int(.055 * n * 16), 255, -1, cv2.LINE_AA, 4)
        for g in range(5):                                         # leaves on the outside
            b = math.radians(-150 + 62 * g)
            x, y = cx + .40 * math.cos(b), cy + .40 * math.sin(b)
            cv2.ellipse(im, (int(x * n), int(y * n)), (int(.085 * n), int(.034 * n)), math.degrees(b) + 35 * s, 0, 360, 235, -1, cv2.LINE_AA)
    t = np.linspace(0, 2, 200)
    cv2.polylines(im, [at(np.stack([t, .5 + .44 * np.sin(t * math.pi)], 1))], False, 210, max(2, n // 30), cv2.LINE_AA, 4)
    for x in (0, 1, 2):
        cv2.circle(im, (x * n, n // 2), int(.05 * n), 255, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(im.astype(np.float32) / 255, (0, 0), n / 70)


def leaf(height: np.ndarray, u: float, seed: int, light=(-.55, -.62)) -> np.ndarray:
    """A height map as beaten gold, light from the upper left."""
    h, w = height.shape
    z = height + .20 * look.noise(h, w, 46 * u, seed) + .075 * look.noise(h, w, 9 * u, seed + 1) + .022 * look.noise(h, w, 2.4 * u, seed + 2)
    gx, gy = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8
    s = (gx * -light[0] + gy * -light[1]) * 5.4 * u                # a slope that faces the light is bright
    y, x = np.mgrid[:h, :w].astype(np.float32) / w
    sheen = .50 + .13 * np.sin((x * .9 - y * .7) * 5.2 + .9) + .05 * look.noise(h, w, 150 * u, seed + 3)
    t = np.clip(sheen + .62 * np.tanh(1.5 * s), 0, 1)
    at = [0, .18, .40, .60, .80, 1]
    c = np.stack([rgb(q) for q in ("#1c1104", "#5a3c0e", "#a37a26", "#c99d3c", "#ecca6c", "#fff3c0")])
    return np.stack([np.interp(t, at, c[:, i]) for i in range(3)], -1).astype(np.float32)


def disc(h: int, w: int, X: float, Y: float, R: float) -> tuple[np.ndarray, np.ndarray]:
    """Height and outline of the round plate: beads, scrolls, a ring of dots, rays."""
    y, x = np.mgrid[:h, :w].astype(np.float32)
    dx, dy = x - X * w, y - Y * w
    r, th = np.hypot(dx, dy) / (R * w), np.arctan2(dy, dx) / (2 * math.pi) + .5
    ring = lambda at, wide: np.exp(-((r - at) / wide) ** 2)
    beads = lambda at, n, size: np.clip(1 - np.hypot((r - at), (th * n - np.floor(th * n) - .5) / n * 2 * math.pi * at) / size, 0, 1) ** .5
    z = .9 * ring(.985, .008) + .7 * ring(.905, .006) + .7 * ring(.655, .006) + .9 * beads(.945, 120, .021) + .8 * beads(.625, 96, .016)
    t = ornament()
    n = 14
    X1, Y1 = (th * n - np.floor(th * n)) * (t.shape[1] - 1), np.clip((r - .668) / (.892 - .668), 0, 1) * (t.shape[0] - 1)
    z = z + 1.0 * cv2.remap(t, X1.astype(np.float32), Y1.astype(np.float32), cv2.INTER_LINEAR) * ((r > .668) & (r < .892))
    stipple = beads(.68, 200, .006) + beads(.88, 240, .006)
    ray = np.abs(np.sin(th * math.pi * 72))
    z = z + .5 * stipple + .55 * ray * smooth(r, .05, .35) * (1 - smooth(r, .585, .60))
    return z.astype(np.float32), np.clip((1 - r) * R * w + .5, 0, 1)


def gold(p: dict, w: int, words: list[str], seed: int) -> list[dict]:
    h, u = round(w * 4 / 3), w / 1080
    y, x = np.mgrid[:h, :w].astype(np.float32) / w
    k, ox, oy = place(p, w, .50, 4 / 3 + .003, .45, .40, whole=False)
    fig, m = warp(p["rgb"], k, ox, oy, w, h), warp(p["m"], k, ox, oy, w, h)
    q = p["head"]
    X, Y = ((ox + k * q[0]) / w, (oy + k * (q[1] + .50 * (q[2] - q[1]))) / w) if q else (.45, (oy + k * p["box"][1]) / w + .20)
    R = min(.44, max(.36, 1.02 * k * (q[2] - q[1]) / w if q else .38))
    Y = max(Y, .415 + R)                                           # the plate stays below the title
    z, plate = disc(h, w, X, Y, R)
    metal = leaf(z, u, seed)
    # hairline cracks, as in old leaf
    rng = np.random.default_rng(seed + 20)
    crack = np.zeros((h, w), np.uint8)
    for _ in range(9):
        a, r0 = rng.uniform(0, 2 * math.pi), rng.uniform(.62, .95) * R
        at = np.array([X + r0 * math.cos(a), Y + r0 * math.sin(a)])
        pts = [at]
        for _ in range(12):
            a += rng.normal(0, .5)
            pts.append(pts[-1] + .010 * np.array([math.cos(a), math.sin(a)]))
        cv2.polylines(crack, [(np.float32(pts) * w * 16).astype(np.int32).reshape(-1, 1, 2)], False, 255, max(1, round(1.1 * u)), cv2.LINE_AA, 4)
    metal = metal * (1 - .62 * crack[..., None].astype(np.float32) / 255)
    ground = np.clip(rgb("#0b0a09") + .010 * look.noise(h, w, .06 * w, seed + 5)[..., None] * rgb("#c8a878") + .006 * look.noise(h, w, 1.4 * u, seed + 6)[..., None], 0, 1)
    near = cv2.GaussianBlur(plate, (0, 0), .05 * w) * (1 - plate) * .16
    # the person: a little deeper and warmer, darker towards the foot, a touch of gold light on the outline
    c = np.clip(fig + (fig - .5) * .22 * (1 - np.abs(2 * fig - 1)), 0, 1) ** 1.08 * np.float32([1.0, .965, .90])
    c = c * (1 - .42 * smooth(y, 1.02, 4 / 3))[..., None]
    inner = np.clip(m - cv2.GaussianBlur(m, (0, 0), .010 * w), 0, 1) * 2 * plate * .45
    c = c + (1 - c) * inner[..., None] * rgb("#d9a441")
    cast = np.clip(cv2.GaussianBlur(cv2.warpAffine(m, np.float32([[1, 0, .008 * w], [0, 1, .010 * w]]), (w, h)), (0, 0), .012 * w), 0, 1) * plate * .62
    title, a, b, d, side = words
    f = draw.font("basker italic", 1000)
    l, top, r, _ = f.getbbox(title, anchor="ls")
    size = min(.880 / ((r - l) / 1000), .200 / (-top / 1000))
    t = text(title, .056 - l / 1000 * size, .366, size, "basker italic", "#b08a35", w)
    word = leaf(np.zeros((h, w), np.float32), u, seed + 30) * .93
    st = [lay("Black paper", ground), lay("Light round the plate", rgb("#c9963a"), near, "screen"), lay("Gold leaf plate", metal, plate), lay("Shadow on the plate", rgb("#1a0e02"), cast * (1 - m), "multiply"), lay("Person, cut out", c, m),
          t, lay("Gold leaf in the title", word, np.ones((h, w), np.float32), clip=True)]
    s = lambda q, x, y, al="l": rows(q, x, y, .0252, .0186, "mono", "#e6e3da", w, al, track=70)
    st += s(a, .054, .1105) + s(b, .360, .1105) + s(d, .946, .1105, "r")
    clear = float(m[round(.50 * w):round(.64 * w), round(.80 * w):round(.96 * w)].mean() + plate[round(.50 * w):round(.64 * w), round(.80 * w):round(.96 * w)].mean())
    if clear < .03:                                                # only where nothing is behind it
        cross = np.maximum(draw.box((h, w), .915 * w, .534 * w, .031 * w, 1.2 * u), draw.box((h, w), .930 * w, .519 * w, 1.2 * u, .031 * w))
        st += [lay("Cross", rgb("#e6e3da"), cross)] + s(side, .946, .580, "r")
    return st


# ---------------------------------------------------------------- glass

def glass(p: dict, w: int, words: list[str], seed: int) -> list[dict]:
    h, u = round(w * 4 / 3), w / 1080
    y, x = np.mgrid[:h, :w].astype(np.float32) / w
    paper = np.clip(rgb("#ebe2cf") * (1 + .014 * look.noise(h, w, .10 * w, seed)[..., None] + .014 * look.noise(h, w, 1.4 * u, seed + 1)[..., None]), 0, 1)
    k, ox, oy = place(p, w, .30, 1.165, .475, .34, wide=.80)
    v, m = tone(p, k, ox, oy, w, h, 3.0)
    # the red sun, printed a little unevenly
    X, Y, R = .490, .596, .314
    r = np.hypot(x - X, y - Y) + .0012 * look.noise(h, w, .012 * w, seed + 2)
    sun = np.clip((R - r) * w + .5, 0, 1) * (.95 + .05 * look.noise(h, w, .05 * w, seed + 3))
    # ink: dark tones run together, half tones come from a dry brush
    streak = cv2.GaussianBlur(np.random.default_rng(seed + 4).normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=1.0 * u, sigmaY=5.5 * u)
    streak /= streak.std()
    fine = np.clip(v + 1.0 * (v - cv2.GaussianBlur(v, (0, 0), .004 * w)), 0, 1)
    dark = 1 - fine
    wash = smooth(dark, .34, .92) * .80
    brush = smooth(dark + .085 * streak, .56, .66)
    line = smooth(cv2.GaussianBlur(v, (0, 0), .0045 * w) - cv2.GaussianBlur(v, (0, 0), .0012 * w), .012, .06) * .75
    b = cv2.GaussianBlur(m, (0, 0), .0016 * w)
    outline = np.clip(4 * b * (1 - b), 0, 1) ** 2 * .62 * smooth(streak, -1.3, .2)
    ink = np.maximum(np.maximum(np.maximum(wash, brush * .95), line) * m, outline)
    end = 1.118 + .020 * look.noise(h, w, .03 * w, seed + 6)
    if p["touch"]["bottom"]:                                       # the brush runs dry before the lower edge of the photo
        ink = ink * (1 - smooth(y + .030 * streak, end - .13, end))
    kb = max(1.0 * w / p["m"].shape[1], .90 * w / p["m"].shape[0])
    g = warp(lum(p["rgb"]), kb, (w - kb * p["m"].shape[1]) / 2, .70 * w - kb * p["m"].shape[0] / 2, w, h)
    mist = smooth(1 - g + .10 * streak, .62, .95) * smooth(look.noise(h, w, .13 * w, seed + 7), -.1, .7) * (1 - m) * .26 * smooth(y, .25, .36) * (1 - smooth(y, 1.04, 1.13)) * smooth(x, .10, .2)
    # what lies under the glass, seen through ribs
    red, black = rgb("#d5301f"), rgb("#12100e")
    under = paper + (paper * red / rgb("#ebe2cf") - paper) * sun[..., None]
    under = under * (1 - mist[..., None] * (1 - black))
    under = under * (1 - ink[..., None] * (1 - black))
    left, pitch = .6245, .0302
    n = (x - left) / pitch
    c = (n - np.floor(n) - .5) * 2                                 # -1..1 over one rib
    sx = left + (np.floor(n) + .5) * pitch + pitch * (.5 * c + 1.05 * c * np.abs(c))
    soft = cv2.GaussianBlur(under, (0, 0), sigmaX=.0035 * w, sigmaY=.0085 * w)
    seen = cv2.remap(soft, (sx * w).astype(np.float32), (y * w).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    light = np.interp(c, [-1, -.86, -.55, -.15, .35, .80, .95, 1], [.62, .90, 1.10, 1.02, .93, .80, .66, .50]).astype(np.float32)
    seen = seen * (.86 * rgb("#e6ebe2") + .06) * light[..., None]
    gleam = np.exp(-((c + .52) / .13) ** 2) * (.24 + .12 * look.noise(h, w, .5 * w, seed + 8))
    seen = seen + (1 - seen) * np.clip(gleam, 0, 1)[..., None]
    pane = np.clip((x - left) * w + .5, 0, 1)
    edge = np.exp(-((x - left - .0010) / .0016) ** 2) * .85
    inner = np.exp(-((x - left - .0085) / .0022) ** 2) * .55
    fall = np.clip(1 - (left - x) / .022, 0, 1) ** 2 * (x < left) * .20
    title, a, foot, right, big, small = words
    f = draw.font("helvetica bold", 1000)
    size = min(.0665, .50 / (f.getlength(title) / 1000))
    st = [lay("Cream paper", paper), lay("Red sun", red, sun, "multiply"), lay("Mist (the background in ink)", black, mist, "multiply"), lay("Ink", black, ink, "multiply"), lay("Shadow of the glass", rgb("#4a463c"), fall, "multiply"),
          lay("Ribbed glass", np.clip(seen, 0, 1), pane), lay("Glass edge", rgb("#5fc7b0"), edge), lay("Light in the edge", rgb("#ffffff"), inner, "screen"),
          text(title, .055, .134, size, "helvetica bold", "#171310", w, track=-20)]
    st += rows(a, .056, .184, .0268, .0186, "mono", "#231f1a", w, track=50)
    step = min(.160, .47 / max(1, len(big)))
    st += [text(ch, .863, .204 + i * step, .152 * min(1, step / .160), "mincho", "#14110e", w, "c") for i, ch in enumerate(big)]
    low = .204 + (len(big) - 1) * step + .070
    st += [text(ch, .863, low + i * .0372, .0300, "mincho", "#14110e", w, "c") for i, ch in enumerate(small)]
    st += [text(foot, .056, 1.2275, .0186, "mono", "#231f1a", w, track=50), text(right, .943, 1.2275, .0186, "mono", "#231f1a", w, "r", track=50)]
    # the scale: the hours of a day, the last one of the sun marked
    x0, x1, y0 = .056, .571, 1.2535
    ruler = draw.box((h, w), x0 * w, y0 * w, (x1 - x0) * w, 1.2 * u)
    hours = range(6, 19)
    for i in range(len(hours)):
        ruler = np.maximum(ruler, draw.box((h, w), (x0 + (x1 - x0) * i / (len(hours) - 1)) * w - .5 * u, (y0 - .008) * w, 1.2 * u, .008 * w))
    st += [lay("Scale", rgb("#231f1a"), ruler), lay("Marked hour", red, draw.box((h, w), (x1 - (x1 - x0) / 12) * w, (y0 - .008) * w, (x1 - x0) / 12 * w, .008 * w), "multiply")]
    st += [text(str(q), x0 + (x1 - x0) * i / (len(hours) - 1), y0 + .0265, .0172, "mono", "#231f1a", w, "l" if i == 0 else "c") for i, q in enumerate(hours)]
    return st


# ---------------------------------------------------------------- run

def say(material: str, title: str | None, lines: str | None) -> list[str]:
    """The ready words of a material, with the title and any small texts replaced; ` / ` separates texts, \\n starts a new line."""
    t = [q.replace("{date}", datetime.date.today().strftime("%-d %B %Y").upper()) for q in WORDS[material]]
    if title:
        s = " ".join(title.split()) if material != "foil" else "\n".join(" ".join(r.split()) for r in title.replace("\\n", "\n").split("\n"))
        if material == "foil" and "\n" not in s:                   # up to three short lines
            parts = s.split(" ")
            s = "\n".join(parts if len(parts) <= 3 else [" ".join(q) for q in np.array_split(parts, 3)])
        t[0] = s.upper() if material == "chrome" else s
    for i, q in enumerate((lines or "").split("/")[:len(t) - 1]):
        if q.strip():
            t[i + 1] = "\n".join(r.strip() for r in q.replace("\\n", "\n").split("\n"))
    return t


def layers(p: dict, w: int, material: str, title: str | None = None, lines: str | None = None, seed: int = 4) -> dict:
    st = {"foil": foil, "chrome": chrome, "gold": gold, "glass": glass}[material](p, w, say(material, title, lines), seed)
    return {"w": w, "h": round(w * 4 / 3), "stack": st, "material": material}


def run(target: str | list, material: str = "all", title: str | None = None, lines: str | None = None, width: int = 2160, seed: int = 4, out: Path | None = None, psd: bool = False, layers_only: bool = False, log=print) -> list[Path]:
    from .make import OUT, one_at_a_time, retire
    from .make import small as post
    out = out or OUT / "combo"
    want = MATERIALS if material == "all" else tuple(q.strip() for q in material.split(",") if q.strip())
    bad = [q for q in want if q not in MATERIALS]
    if bad or not want:
        raise PhotoError(f"no material called {', '.join(bad) or '(empty)'}. Ready: {', '.join(MATERIALS)}, or all")
    photos = []
    for t in [target] if isinstance(target, str) else target:
        f = Path(t).expanduser()
        photos += files(f) if f.is_dir() else [f]
    if not photos:
        raise PhotoError(f"no photos in {target}")
    made = []
    with one_at_a_time():
        cache = out / "work" / "cache"
        for i, f in enumerate(photos):
            t0, r = time.time(), ready(f, cache)
            try:
                p = subject(r, see([r], cache)[0])
            except PhotoError as e:
                if len(photos) == 1:
                    raise
                log(f"  skipped: {e}")
                continue
            for q in want:
                L = layers(p, width, q, title, lines, seed + i)
                a, name = paint(L), f"{f.stem}_{q}"
                for d, how in ((out / f"{name}.jpg", save), (out / "to-post-1080" / f"{name}.jpg", post)):
                    retire(d)
                    how(a, d)
                made.append(out / f"{name}.jpg")
                if psd or layers_only:
                    from .psd import combo
                    made.append(combo(L, out / f"{name}.psd", out / "work" / "psd" / name, log, show=layers_only, start=not layers_only))
            log(f"  {f.stem}: {', '.join(want)}  {width} x {round(width * 4 / 3)}  {time.time() - t0:.0f} s")
    return made
