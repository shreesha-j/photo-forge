"""Sixteen poster styles for one photo, after the style names in a reel by @vinny_creative ("New visual styles remix 3").
Only the ideas behind the names are used; every layout, word and ornament here is ours. The seventeenth name, Morphed
Identity, melts faces, so it is left out. Built on the layer list of combo.py: the Photoshop file has the same layers."""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import combo, draw, look
from .combo import engrave, lay, place, subject, text, tone, typeset
from .draw import rgb
from .fade import halftone, warp, worms
from .look import lum, smooth
from .pics import PhotoError, files, ready, save, see

combo.FACES.update({"luminari": "Luminari-Regular", "georgia": "Georgia", "georgia bold": "Georgia-Bold", "georgia italic": "Georgia-Italic", "impact": "Impact", "snell": "SnellRoundhand-Black",
                    "sign": "SignPainter-HouseScriptSemibold", "helvetica": "HelveticaNeue", "helvetica light": "HelveticaNeue-Light", "heavy": "AvenirNext-Heavy", "times italic": "TimesNewRomanPS-ItalicMT"})
combo.FACES["hand"] = "BradleyHandITCTT-Bold"

# name: title, then the small texts in the order --lines replaces them
WORDS = {"gilded-folk": ("Wayfarer", "KEEPER OF THE ROAD", "26-12-01"), "soft-future": ("Go where\nit glows", "STAY OPEN.", "LOOK UP."), "field-theory": ("out\nthere", "26.12", "OPEN AIR", "NO SIGNAL"),
         "data-poetry": ("every point is a small yes", "SHEET 01"), "dream-digitalism": ("aura", "soft signal", "always on"), "type-riot": ("MAKE SOME NOISE", "ONE NIGHT", "LOUD"),
         "paper-trail": ("case no. 26", "keep this one", "FILE COPY"), "xerox-brutalism": ("COPY OF A COPY", "RUN IT AGAIN UNTIL IT MELTS"), "glue-theory": ("STICK TO IT", "cut. paste. repeat."),
         "ink-draft": ("slow", "TAKE THE LONG WAY", "HOME"), "dot-matrix": ("low light", "FRAME 26\nROW 12", "PLEASE STAND BY"), "soft-science": ("CALM", "daily formula\napply slowly,\nrepeat often", "[quiet]\n[water]\n[time]"),
         "frame-error": ("Signal\nlost:", "Try again\nlater", "Hold\nthe line"), "liminal-blur": ("in between", "LAST TRAIN\nPLATFORM 4", "NOT HERE YET,\nNOT THERE ANY MORE"),
         "type-spectrum": ("One colour\nis enough", "Loud and\nclear", "26\n12"), "cloud-core": ("drift", "you are here", "ALTITUDE / OPEN SKY")}
NAMES = tuple(WORDS)


class Board:
    """The empty poster: sizes, coordinates and the small tools every style uses. Lengths are parts of the width."""

    def __init__(self, p: dict, w: int, t: list[str], seed: int):
        self.p, self.w, self.h, self.u, self.t, self.seed = p, w, round(w * 4 / 3), w / 1080, t, seed
        self.y, self.x = np.mgrid[:self.h, :w].astype(np.float32) / w
        self.rng = np.random.default_rng(seed)
        self.st: list[dict] = []

    def add(self, *q):
        self.st += q

    def noise(self, size: float, n: int = 0) -> np.ndarray:
        return look.noise(self.h, self.w, max(1.2, size * self.w), self.seed + n)

    def paper(self, colour, k: float = .014, name: str = "Paper"):
        self.add(lay(name, np.clip(rgb(colour) * (1 + k * self.noise(.09)[..., None] + k * self.noise(.0014, 1)[..., None]), 0, 1)))

    def box(self, x0, y0, x1, y1, r=0) -> np.ndarray:
        return draw.box((self.h, self.w), x0 * self.w, y0 * self.w, (x1 - x0) * self.w, (y1 - y0) * self.w, r * self.w)

    def say(self, s: str, x, y, size, face, ink, align="l", track=0, sx=1.0, step=None, wide=None):
        self.add(*combo.rows(s, x, y, step or size * 1.32, size, face, ink, self.w, align, track, sx, wide))

    def fit(self, s: str, x, y, wide, cap, face, ink, align="l", lo=.75, hi=1.25) -> dict:
        """One line, `cap` high, made as wide as asked by stretching a little."""
        f = draw.font(face, 1000)
        l, top, r, _ = f.getbbox(s, anchor="ls")
        size = cap / (-f.getbbox("H", anchor="ls")[1] / 1000)
        sx = wide / ((r - l) / 1000 * size)
        if sx < lo:
            size, sx = size * sx / lo, lo
        sx = min(sx, hi)
        t = text(s, 0, y, size, face, ink, self.w, sx=sx)
        ink_w = (r - l) / 1000 * size * sx
        t["x"] = ({"l": x, "r": x - ink_w, "c": x - ink_w / 2}[align] - l / 1000 * size * sx) * self.w
        return t

    def mask(self, t: dict) -> np.ndarray:
        return typeset(self.h, self.w, t)

    def path(self, pts, wide: float, closed=False) -> np.ndarray:
        """A line through points, wide in thousandths of the width."""
        im = np.zeros((self.h * 2, self.w * 2), np.uint8)
        cv2.polylines(im, [(np.float32(pts) * self.w * 2 * 16).astype(np.int32).reshape(-1, 1, 2)], closed, 255, max(1, round(wide * self.w / 500)), cv2.LINE_AA, 4)
        return cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

    def shape(self, pts) -> np.ndarray:
        im = np.zeros((self.h * 2, self.w * 2), np.uint8)
        cv2.fillPoly(im, [(np.float32(pts) * self.w * 2 * 16).astype(np.int32).reshape(-1, 1, 2)], 255, cv2.LINE_AA, 4)
        return cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

    def full(self, head: float, hy: float, hx: float = .5) -> tuple[np.ndarray, np.ndarray, tuple]:
        """The whole photo over the whole poster; the head about `head` high with its middle at hx, hy."""
        p, w, h = self.p, self.w, self.h
        H, W = p["m"].shape
        x0, y0, x1, y1 = p["box"]
        q = p["head"] or ((x0 + x1) / 2, y0, y0 + .20 * (y1 - y0))
        cover = max(w / W, h / H)
        k = max(cover, min(head * w / max(1, q[2] - q[1]), 2.6 * cover, 3.2 * max(1, w / 2160)))
        ox = min(0, max(w - k * W, hx * w - k * q[0]))
        oy = min(0, max(h - k * H, hy * w - k * (q[1] + q[2]) / 2))
        at = ((ox + k * q[0]) / w, (oy + k * q[1]) / w, (oy + k * q[2]) / w)
        return warp(p["rgb"], k, ox, oy, w, h), warp(p["m"], k, ox, oy, w, h), at

    def cut(self, *a, **k) -> tuple[np.ndarray, np.ndarray]:
        z = place(self.p, self.w, *a, **k)
        self.at = z
        return warp(self.p["rgb"], *z, self.w, self.h), warp(self.p["m"], *z, self.w, self.h)


def pop(a: np.ndarray, k: float) -> np.ndarray:
    return np.clip(a + (a - .5) * k * (1 - np.abs(2 * a - 1)), 0, 1)


def ramp(v: np.ndarray, *colours) -> np.ndarray:
    at, c = np.linspace(0, 1, len(colours)), np.stack([rgb(q) for q in colours])
    return np.stack([np.interp(v, at, c[:, i]) for i in range(3)], -1).astype(np.float32)


def melt(m: np.ndarray, fat: float, round_: float) -> np.ndarray:
    """Letters grow by `fat` pixels and run together with round corners."""
    if fat < .5:
        return m
    d = cv2.distanceTransform((m < .5).astype(np.uint8), cv2.DIST_L2, 5)
    b = cv2.GaussianBlur((d < fat).astype(np.float32), (0, 0), max(1, round_))
    return np.clip((b - .5) * max(2.0, round_ * 1.6) + .5, 0, 1)


def dotted(m: np.ndarray, pitch: float, r: float = .46, lo: float = .42) -> np.ndarray:
    """A mask rebuilt from round lamps on a grid."""
    h, w = m.shape
    ny, nx = int(h / pitch), int(w / pitch)
    c = cv2.resize(m[:int(ny * pitch), :int(nx * pitch)], (nx, ny), interpolation=cv2.INTER_AREA)
    big = cv2.resize((c > lo).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) if abs(ny * pitch - h) < 1 else cv2.warpAffine((c > lo).astype(np.float32), np.float32([[pitch, 0, (pitch - 1) / 2], [0, pitch, (pitch - 1) / 2]]), (w, h), flags=cv2.INTER_NEAREST)
    return halftone(h, w, pitch, np.full((h, w), r, np.float32), 0) * big


def puffy(m: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray]:
    """Soft blown-up letters: shade and shine from the distance to the edge."""
    d = cv2.distanceTransform((m > .5).astype(np.uint8), cv2.DIST_L2, 5)
    z = cv2.GaussianBlur(np.sqrt(np.clip(d / px, 0, 1)), (0, 0), px * .16) * px
    gx, gy = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8
    s = (gx + gy) / 1.4
    return np.clip(.86 + .30 * s, 0, 1), np.clip(s - .45, 0, 1) * 1.6


def empty(a: np.ndarray, m: np.ndarray) -> np.ndarray:
    """The background with the person painted away (soft, only meant to be half seen)."""
    h, w = m.shape
    k = 240 / w
    s = (cv2.resize(a, (240, round(h * k)), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
    hole = cv2.dilate((cv2.resize(m, (240, round(h * k)), interpolation=cv2.INTER_AREA) > .02).astype(np.uint8), np.ones((9, 9), np.uint8))
    fill = cv2.resize(cv2.GaussianBlur(cv2.inpaint(s, hole, 5, cv2.INPAINT_TELEA), (0, 0), 1.5).astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_CUBIC)
    g = cv2.GaussianBlur(cv2.resize(hole.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), .006 * w)[..., None]
    return np.clip(a * (1 - g) + fill * g, 0, 1)


def star(x: float, y: float, R: float, r: float, n: int, rng, turn: float = 0) -> list:
    a = np.linspace(0, 2 * math.pi, 2 * n, endpoint=False) + turn
    q = np.where(np.arange(2 * n) % 2 == 0, R, r) * (rng.uniform(.72, 1.18, 2 * n) if rng is not None else 1)
    return np.stack([x + q * np.cos(a), y + q * np.sin(a)], 1).tolist()


def sheet(b: Board, img: np.ndarray, cx: float, cy: float, wide: float, turn: float) -> tuple[np.ndarray, np.ndarray]:
    """A picture as a turned piece of paper on the poster."""
    H, W = img.shape[:2]
    k = wide * b.w / W
    if k < .7:
        img = cv2.resize(img, None, fx=1.4 * k, fy=1.4 * k, interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        k = wide * b.w / W
    M = cv2.getRotationMatrix2D((W / 2, H / 2), turn, k)
    M[:, 2] += (cx * b.w - W / 2, cy * b.w - H / 2)
    c = cv2.warpAffine(img, M, (b.w, b.h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(c, 0, 1), np.clip(cv2.warpAffine(np.ones((H, W), np.float32), M, (b.w, b.h), flags=cv2.INTER_LINEAR), 0, 1)


def shadow(b: Board, m: np.ndarray, dx: float, dy: float, soft: float, k: float) -> dict:
    s = cv2.warpAffine(m, np.float32([[1, 0, dx * b.w], [0, 1, dy * b.w]]), (b.w, b.h))
    return lay("Shadow", rgb("#000000"), cv2.GaussianBlur(s, (0, 0), soft * b.w) * k, "multiply")


# ---------------------------------------------------------------- the styles

def gilded_folk(b: Board):
    b.paper("#f2b8ea")
    z = place(b.p, b.w, .075, .845, .5, .33)
    v, m = tone(b.p, *z, b.w, b.h)
    m = m * (1 - smooth(b.y + .012 * b.noise(.02, 5), .815, .850))
    b.add(lay("Engraving", rgb("#17101a"), engrave(np.clip(1.06 - v, 0, 1), m, 4.4 * b.u, b.w)))
    b.add(b.fit(b.t[0], .5, 1.005, .885, .120, "luminari", "#e8402a", "c"))
    b.add(b.fit(b.t[1], .5, 1.080, .885, .040, "old", "#17101a", "c", .6, 1.3))
    small = np.zeros((14, 200), np.uint8)
    im = Image.fromarray(small)
    ImageDraw.Draw(im).text((2, 12), b.t[2], font=draw.font("mono", 13), fill=255, anchor="ls")
    g = (np.asarray(im) > 110).astype(np.float32)
    xs = np.where(g.any(0))[0]
    g = g[np.where(g.any(1))[0][0]: np.where(g.any(1))[0][-1] + 1, xs[0]:xs[-1] + 1]
    k = max(1, int(min(.62 * b.w / g.shape[1], .062 * b.w / g.shape[0])))
    g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    px, (y0, x0) = np.zeros((b.h, b.w), np.float32), (round(1.108 * b.w), round(.0575 * b.w))
    px[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g
    b.add(lay("Pixel number", rgb("#17101a"), px))
    # a row of small signs: sun, moon, eye, arch, checks, star
    icon, Y, s = np.zeros((b.h, b.w), np.float32), 1.243, .036
    X = [.0575 + s + i * .1605 for i in range(6)]
    icon = np.maximum(icon, b.shape(star(X[0], Y, s, s * .62, 12, None)))
    icon = np.maximum(icon, b.shape(star(X[1], Y, s, s, 40, None)) * (1 - b.shape(star(X[1] + .016, Y - .008, s * .86, s * .86, 40, None))))
    a = np.linspace(-1, 1, 40)
    eye = np.concatenate([np.stack([X[2] + a * s * 1.25, Y - (1 - a ** 2) * s * .72], 1), np.stack([X[2] - a * s * 1.25, Y + (1 - a ** 2) * s * .72], 1)])
    icon = np.maximum(icon, b.shape(eye) * (1 - b.shape(star(X[2], Y, s * .5, s * .5, 30, None))) + b.shape(star(X[2], Y, s * .25, s * .25, 30, None)))
    icon = np.maximum(icon, b.box(X[3] - s, Y - s, X[3] + s, Y + s, 0) * (1 - b.box(X[3] - s * .5, Y - s * .5, X[3] + s * .5, Y + 2 * s, s * .5) * (b.y < Y + s)))
    q = s / 2.5
    icon = np.maximum(icon, b.box(X[4] - s, Y - s, X[4] + s, Y + s) * ((np.floor((b.x - X[4] + s) / q) + np.floor((b.y - Y + s) / q)) % 2 == 0))
    icon = np.maximum(icon, b.shape(star(X[5], Y, s * 1.12, s * .34, 4, None)))
    b.add(lay("Small signs", rgb("#17101a"), icon))


def soft_future(b: Board):
    a, m, at = b.full(.25, .52)
    X, Y = at[0], (at[1] + at[2]) / 2 + .10
    s = cv2.resize(a, (b.w // 3, b.h // 3), interpolation=cv2.INTER_AREA) ** 2.6
    acc = np.zeros_like(s)
    for i in range(26):                                            # the scene rushes outwards
        k = 1 + .55 * (i / 25) ** 1.3
        acc += cv2.warpAffine(s, np.float32([[k, 0, X * b.w / 3 * (1 - k)], [0, k, Y * b.w / 3 * (1 - k)]]), (s.shape[1], s.shape[0]), borderMode=cv2.BORDER_REFLECT_101)
    rush = cv2.resize((acc / 26) ** (1 / 2.6), (b.w, b.h), interpolation=cv2.INTER_CUBIC)
    r = np.hypot(b.x - X, (b.y - Y) * .86)
    g = lum(rush)
    cool = np.clip(ramp(np.clip(g * 1.04, 0, 1), "#04130f", "#0e4a3c", "#3f9a86", "#b5e6cf", "#fbffe9") * .55 + rush * .45, 0, 1)
    b.add(lay("Rushing background", np.clip(cool * (1 - .55 * smooth(r, .35, .95))[..., None], 0, 1)))
    rays = np.random.default_rng(b.seed).normal(0, 1, 720).astype(np.float32)
    rays = np.convolve(np.r_[rays[-3:], rays, rays[:3]], [.1, .25, .3, .25, .1], "same")[3:-3]
    ang = (np.arctan2(b.y - Y, b.x - X) / (2 * math.pi) + .5) * 719
    ray = smooth(rays[ang.astype(int)] * (1 - ang % 1) + rays[np.minimum(ang.astype(int) + 1, 719)] * (ang % 1), .25, 1.4)
    b.add(lay("Rays", rgb("#d6ffe0"), ray * smooth(r, .16, .42) * (1 - smooth(r, .5, 1.0)) * .55, "screen"))
    b.add(lay("Light behind", rgb("#f6ffd2"), np.clip(np.exp(-(r / .30) ** 2.4) * .96, 0, 1), "screen"))
    b.add(lay("Person", pop(a, .10) * np.float32([.96, 1.0, .96]), m))
    b.add(lay("Mist at the foot", rgb("#1d5a63"), smooth(b.y, .86, 1.30) * .78))
    size = min(.108, .84 / max(draw.font("georgia bold", 1000).getlength(q) / 1000 for q in b.t[0].split("\n")))
    n = b.t[0].count("\n")
    b.say(b.t[0], .5, 1.170 - n * size * .92, size, "georgia bold", "#f4fff0", "c", -30, step=size * .92)
    for s, x, y, al in ((b.t[1], .045, .060, "l"), (b.t[2], .955, .060, "r"), (b.t[2], .045, 1.297, "l"), (b.t[1], .955, 1.297, "r")):
        b.say(s, x, y, .0195, "mono", "#e9fff0", al, 60)
    b.add(lay("Star", rgb("#e9fff0"), np.maximum(b.shape(star(.5, .053, .019, .0045, 4, None)), b.shape(star(.5, 1.290, .019, .0045, 4, None)))))


def field_theory(b: Board):
    a, m, at = b.full(.15, .66, .46)
    v = lum(a)[..., None]
    g = pop(np.clip(a + (a - v) * .10, 0, 1), .20)
    g = g * (rgb("#dfeef5") * (1 - v) + rgb("#fff7ea") * v) * (1 - .30 * smooth(np.abs(b.y - .70), .30, .72))[..., None]
    b.add(lay("Photo", np.clip(g, 0, 1)))
    L, R, T, B, c = .050, .950, .048, 1.285, .030
    arc = lambda x, y, a0: [(x + c * math.cos(math.radians(a0 + i * 9)), y + c * math.sin(math.radians(a0 + i * 9))) for i in range(11)]
    one = [(L, .62)] + [(L, .16)] + arc(L + c, .10 + c, 180) + [(.145, .10)] + [(.175, T)] + [(.70, T)]
    two = [(.80, T), (R - c, T)] + arc(R - c, T + c, 270) + [(R, .40)]
    hx, hy = min(.70, at[0] + .62 * (at[2] - at[1])), max(.20, at[1] + .01)
    tx = max(.845, hx + .10)
    lead = [(hx, hy), (hx + .05, hy + .05), (tx - c, hy + .05)] + arc(tx - c, hy + .05 + c, 270) + [(tx, 1.075)]
    three = [(L, .74), (L, B - c)] + [(L + c - c * math.cos(math.radians(i * 9)), B - c + c * math.sin(math.radians(i * 9))) for i in range(11)] + [(.30, B)]
    ink = np.zeros((b.h, b.w), np.float32)
    for q in (one, two, lead, three):
        ink = np.maximum(ink, b.path(q, 2.6))
    tip = lambda x, y, a: b.shape([(x + .015 * math.cos(math.radians(a + t)) * k, y + .015 * math.sin(math.radians(a + t)) * k) for t, k in ((0, 1.3), (140, 1), (220, 1))])
    for q in (tip(L, .62, 90), tip(.70, T, 0), tip(R, .40, 90), tip(tx, 1.075, 90), tip(.30, B, 0), b.shape(star(hx, hy, .010, .010, 24, None))):
        ink = np.maximum(ink, q)
    b.add(lay("Route lines", rgb("#ffffff"), ink * .95))
    b.say(b.t[1], .058, .078, .034, "helvetica medium", "#ffffff")
    b.say(b.t[2], .935, .100, .0215, "helvetica medium", "#ffffff", "r", 40)
    b.say(b.t[3], .070, 1.262, .0215, "helvetica medium", "#ffffff", "l", 40)
    rows = b.t[0].lower().split("\n")
    size = min(.125, .265 * 1000 / max(draw.font("heavy", 1000).getlength(q) for q in rows))
    b.say("\n".join(rows), .680, 1.270 - (len(rows) - 1) * size * .86, size, "heavy", "#ffffff", step=size * .86, track=-10)


def data_poetry(b: Board):
    blue = "#1a2fd0"
    b.add(lay("Blue", rgb(blue) * np.ones((b.h, b.w, 1), np.float32)))
    v, m = tone(b.p, *place(b.p, b.w, .085, 1.335, .5, .44), b.w, b.h, 3)
    n = 104
    pitch = b.w / n
    rows = round(b.h / pitch)
    c, k = (cv2.resize(q, (n, rows), interpolation=cv2.INTER_AREA) for q in (v, m))
    c = np.clip(c + .6 * (c - cv2.GaussianBlur(c, (0, 0), 2)), 0, 1)
    level = np.where(k > .5, 1 + np.minimum(5, (np.clip(c * 1.06, 0, .999) * 6).astype(int)), 0)
    j, i = np.minimum((b.y * n).astype(int), rows - 1), np.minimum((b.x * n).astype(int), n - 1)
    lv = level[j, i]
    dx, dy = np.abs(b.x * n - i - .5), np.abs(b.y * n - j - .5)
    d, e = np.maximum(dx, dy), pitch
    soft = lambda q: np.clip(q * e + .5, 0, 1)
    sq = lambda r: soft(r - d)
    grid = soft(d - .455)
    marks = [grid * .22, sq(.10) * .85 + grid * .22, np.maximum(soft(.09 - np.minimum(dx, dy)) * sq(.30), 0), sq(.40) - sq(.24), sq(.43) - soft(.17 - np.hypot(dx, dy)), sq(.43), sq(.475)]
    ink = np.zeros_like(d)
    for q, mk in enumerate(marks):
        ink = np.where(lv == q, mk, ink)
    b.add(lay("Signs, one per cell", rgb("#f3f5ff"), ink))
    b.say(b.t[0], .040, .052, .0215, "mono", "#ffffff")
    b.say(b.t[1], .960, .052, .0215, "mono", "#ffffff", "r")


def dream(b: Board):
    t = .5 + .5 * np.sin((b.y * 5.0 + .5 * np.sin(b.x * 4.2 + .6)) + .25 * b.noise(.3))
    g = ramp(np.clip(t, 0, 1), "#7fe3ee", "#c9c6f6", "#f29be6")
    b.add(lay("Pastel ground", np.clip(g + .035 * b.noise(.0016, 1)[..., None], 0, 1)))
    a, m = b.cut(.335, 1.165, .5, .34)
    m = m * (1 - smooth(b.y, 1.06, 1.17))
    v = lum(a)
    lo, hi = np.percentile(v[m > .6], [2, 97]) if (m > .6).any() else (0, 1)
    v = np.clip((v - lo) / max(.1, hi - lo), 0, 1)
    halo = cv2.GaussianBlur(m, (0, 0), .035 * b.w)
    b.add(lay("Glow", rgb("#ffffff"), np.clip(halo * 1.25, 0, 1) * .85, "screen"))
    soft = cv2.GaussianBlur(v, (0, 0), .008 * b.w)
    b.add(lay("Person in pink light", np.clip(ramp(v, "#c2338f", "#f07fc4", "#fbc8ea", "#ffffff") + .20 * soft[..., None], 0, 1), m * .97))
    # half an ornament, mirrored: long curls and small ones
    lines = np.zeros((b.h, b.w), np.float32)

    def curl(x, y, a0, turn, long, n=90):
        s = np.linspace(0, 1, n)
        th = a0 + turn * s ** 1.6
        return np.stack([x + np.cumsum(np.cos(th) * long / n * (1 - .72 * s)), y + np.cumsum(np.sin(th) * long / n * (1 - .72 * s))], 1)
    for x, y, a0, turn, long in ((.09, .40, -1.5, 5.4, .42), (.09, .42, 1.6, -5.2, .40), (.06, .80, -1.3, 5.6, .36), (.06, .82, 1.4, -5.6, .36), (.08, 1.20, -1.2, 6.0, .34), (.12, 1.24, -.1, -5.4, .36), (.30, 1.25, 0, -4.8, .22), (.10, .10, 1.5, -5.8, .30), (.14, .30, .1, 5.0, .20)):
        c = curl(x, y, a0, turn, long)
        lines = np.maximum(lines, b.path(c, 5.0))
        lines = np.maximum(lines, b.path(c * [-1, 1] + [1, 0], 5.0))
    for q in (.036, .050):
        lines = np.maximum(lines, b.box(q, q, 1 - q, 4 / 3 - q, .03) - b.box(q + .004, q + .004, 1 - q - .004, 4 / 3 - q - .004, .027))
    z = cv2.GaussianBlur(lines, (0, 0), 1.6 * b.u)
    e = (cv2.Sobel(z, cv2.CV_32F, 1, 0) + cv2.Sobel(z, cv2.CV_32F, 0, 1)) * b.u
    b.add(lay("Shade of the ornament", rgb("#a35bbf"), np.clip(cv2.GaussianBlur(cv2.warpAffine(lines, np.float32([[1, 0, 3 * b.u], [0, 1, 4 * b.u]]), (b.w, b.h)), (0, 0), 2.5 * b.u), 0, 1) * .45, "multiply"))
    b.add(lay("Ornament", np.clip(rgb("#f6f2ff") + .10 * e[..., None], 0, 1), lines))
    s = b.fit(b.t[0].lower(), .5, .285, .72, .150, "heavy", "#ffffff", "c", .8, 1.4)
    fat = melt(b.mask(s), 9 * b.u, 5 * b.u)
    shade, shine = puffy(fat, 26 * b.u)
    b.add(shadow(b, fat, .004, .008, .008, .35))
    b.add(lay("Puffy title", np.clip(ramp(1 - shade, "#ffffff", "#e6b8f4", "#9d7be0") + shine[..., None], 0, 1), fat))
    glow = np.zeros((b.h, b.w), np.float32)
    for x, y, r in ((.075, .075, .030), (.925, .075, .030), (.075, 1.258, .030), (.925, 1.258, .030), (.19, .50, .018), (.81, .50, .018), (.86, .96, .022), (.14, .96, .022)):
        glow = np.maximum(glow, b.shape(star(x, y, r, r * .16, 4, None)))
    b.add(lay("Sparkle", rgb("#ffffff"), np.clip(glow + 1.4 * cv2.GaussianBlur(glow, (0, 0), .008 * b.w), 0, 1), "screen"))
    b.say(b.t[1], .5, 1.215, .034, "georgia italic", "#8a3fae", "c")
    b.say(b.t[2], .5, 1.255, .022, "mono", "#8a3fae", "c", 120)


def type_riot(b: Board):
    b.add(lay("Blue", np.clip(ramp(np.clip(b.y * .75, 0, 1), "#0b3a86", "#0d4aa0", "#0a3478") + .012 * b.noise(.0015)[..., None], 0, 1)))
    a, m = b.cut(.755, 4 / 3 + .004, .52, .42, whole=False)
    red = "#f4211c"
    words = b.t[0].upper().split()
    rows = words if len(words) <= 4 else [" ".join(q) for q in np.array_split(words, 4)]
    top = max(.62, min(.98, (b.at[2] + b.at[0] * (b.p["head"][1] if b.p["head"] else b.p["box"][1])) / b.w + .06))
    pitch = min(.235, (top - .115) / len(rows))
    cap = pitch * .915
    side = ["l", "r", "l", "r"]
    for i, r in enumerate(rows):
        f = draw.font("impact", 1000)
        wide = min(.90, f.getlength(r) / 1000 * cap / .79 * 1.12)
        t = b.fit(r, {"l": .05, "r": .95}[side[i % 4]], .115 + pitch * i + cap, wide, cap, "impact", red, side[i % 4], .55, 1.5)
        b.add(t)
    fr = b.box(.05, 1.272, .95, 1.304) - b.box(.0525, 1.2745, .9475, 1.3015)
    b.add(lay("Red frame", rgb(red), fr))
    b.say(" · ".join([b.t[1], b.t[2]] * 4), .5, 1.2945, .0170, "helvetica bold", red, "c", 40)
    v = lum(a)[..., None]
    b.add(shadow(b, m, -.006, .004, .012, .35))
    b.add(lay("Person", np.clip(pop(np.clip(v + (a - v) * 1.12, 0, 1), .38) * np.float32([1.04, .98, .90]), 0, 1), m))
    b.say(b.t[1], .05, .066, .0225, "helvetica bold", red, "l", 20)
    b.say(b.t[2], .95, .066, .0225, "helvetica bold", red, "r", 20)


def paper_trail(b: Board):
    b.add(lay("Scanner black", np.clip(rgb("#0a0a0a") + .008 * b.noise(.0016)[..., None], 0, 1)))
    p = b.p
    H, W = p["m"].shape
    q = p["head"] or ((p["box"][0] + p["box"][2]) / 2, p["box"][1], p["box"][1] + .25 * (p["box"][3] - p["box"][1]))

    def crop(ratio, k):                                            # part of the photo round the head, k head heights wide
        cw = min(W, k * (q[2] - q[1]), H * ratio)
        ch = cw / ratio
        x0, y0 = min(max(0, q[0] - cw / 2), W - cw), min(max(0, (q[1] + q[2]) / 2 - ch * .40), H - ch)
        return p["rgb"][int(y0):int(y0 + ch), int(x0):int(x0 + cw)]

    def card(img, border, tint="#f4f2ec"):
        e = max(2, int(img.shape[1] * border))
        return cv2.copyMakeBorder(img, e, e, e, e, cv2.BORDER_CONSTANT, value=[float(v) for v in rgb(tint)])

    def blank(ratio, colour, n):
        z = np.zeros((900, int(900 * ratio), 3), np.float32) + rgb(colour)
        return np.clip(z * (1 + .02 * look.noise(z.shape[0], z.shape[1], 90, n)[..., None] + .012 * look.noise(z.shape[0], z.shape[1], 2, n + 1)[..., None]), 0, 1)
    text_page = blank(.74, "#e9e6de", 3)
    for i in range(24):                                            # lines of typing, only as texture
        x = 50
        while x < 560:
            n = int(b.rng.integers(14, 70))
            text_page[70 + i * 32:78 + i * 32, x:min(x + n, 610)] *= .42
            x += n + 12
        if i % 7 == 6:
            continue
    bw = lambda im, k=.25: np.repeat(pop(lum(im), k)[..., None], 3, 2) * rgb("#fbf8f0")
    pile = [("Folder", blank(.80, "#d8cfb4", 5), .52, .66, .86, 1.5), ("Typed page", text_page, .36, .60, .60, 5), ("White page", blank(.72, "#f3f1ea", 7), .60, .70, .66, -4), ("Wide view", card(p["rgb"] if W >= H * .9 else crop(1.2, 8), .035), .665, .325, .56, 4.5),
            ("Red card", blank(1.25, "#c2261d", 9), .815, 1.105, .27, -7), ("Close view", card(crop(.8, 1.7), .04), .200, 1.060, .285, 8), ("Print", card(bw(crop(.76, 3.0)), .050), .490, .735, .600, -5)]
    for name, im, x, y, wide, turn in pile:
        c, m = sheet(b, im, x, y, wide, turn)
        b.add(shadow(b, m, .006, .010, .010, .62), lay(name, c, m))
    # yellow note, clips
    c, m = sheet(b, blank(1.5, "#f2df62", 11), .790, .930, .235, 6)
    b.add(shadow(b, m, .004, .008, .006, .5), lay("Yellow note", c, m))
    b.say(b.t[1], .79, .925, .036, "hand", "#2a2418", "c")
    clip = np.zeros((b.h, b.w), np.float32)
    for x, y, s, a in ((.262, .350, .062, -14), (.735, .840, .050, 80)):
        k = [(-.30, 1), (-.30, -.72)] + [(-.30 + .30 - .30 * math.cos(t), -.72 - .30 * math.sin(t)) for t in np.linspace(0, math.pi, 12)] + [(.30, .86)] + [(.08 + .22 * math.cos(t), .86 + .22 * math.sin(t)) for t in np.linspace(0, math.pi, 12)] + [(-.14, -.50)] + [(-.14 + .14 - .14 * math.cos(t), -.50 - .14 * math.sin(t)) for t in np.linspace(0, math.pi, 10)] + [(.14, .60)]
        r = math.radians(a)
        clip = np.maximum(clip, b.path([(x + s * (px * math.cos(r) - py * math.sin(r)), y + s * (px * math.sin(r) + py * math.cos(r))) for px, py in k], 4.4))
    z = cv2.GaussianBlur(clip, (0, 0), 1.2 * b.u)
    b.add(shadow(b, clip, .002, .004, .002, .6), lay("Paper clips", np.clip(rgb("#b9bcc2") + (.35 * b.u * (cv2.Sobel(z, cv2.CV_32F, 1, 0) + cv2.Sobel(z, cv2.CV_32F, 0, 1)))[..., None], 0, 1), clip))
    body = b.shape([(.405, .150), (.560, .150), (.580, .232), (.385, .232)])
    loop = b.path([(.445, .150), (.432, .092), (.448, .074), (.517, .074), (.533, .092), (.520, .150)], 6)
    b.add(shadow(b, np.maximum(body, loop), .004, .008, .006, .7), lay("Clip wire", rgb("#c9ccd1"), loop), lay("Binder clip", np.clip(rgb("#17171a") + .22 * np.exp(-((b.y - .172) / .008) ** 2)[..., None], 0, 1), body))
    b.say(b.t[0], .055, 1.292, .030, "mono", "#e9e6de")
    b.say(b.t[2], .945, 1.292, .0195, "mono", "#e9e6de", "r", 80)


def xerox(b: Board):
    ink, ground = "#f1f0ea", "#1b3a9c"
    b.add(lay("Blue", np.clip(rgb(ground) * (1 + .05 * b.noise(.05)[..., None] + .05 * b.noise(.0018, 1)[..., None]), 0, 1)))
    v, m = tone(b.p, *place(b.p, b.w, .560, 4 / 3 + .004, .5, .42, whole=False), b.w, b.h, 3.5)
    fine = np.clip(v + .9 * (v - cv2.GaussianBlur(v, (0, 0), .006 * b.w)), 0, 1)
    toner = np.clip((fine - .40 - .34 * (worms(b.h, b.w, 3.4 * b.u, b.seed) - .5)) * 6 + .5, 0, 1)
    streak = 1 - .55 * smooth(look.noise(1, b.w, .012 * b.w, 8)[0], .9, 1.6)
    b.add(lay("Black of the copy", rgb("#0c1c56"), m * .94), lay("White of the copy", rgb(ink), toner * m * streak[None]))
    t = b.t[0].upper()
    rows, y = 8, .128
    for i in range(rows):
        q = b.fit(t, .5, y, .90, .074, "helvetica bold", ink, "c", .6, 1.35)
        if i == 0:
            b.add(q)
        else:
            grow = melt(b.mask(q), (1.4 * i ** 1.28) * b.u, (1.0 + .8 * i) * b.u)
            b.add(lay(f"Copy {i + 1}", rgb(ink), grow * (1 - m * smooth(b.y, .5, .56) * .999)))
        y += .0665 - .0012 * i
    b.say(b.t[1], .05, .034, .0160, "helvetica medium", ink, "l", 30)
    dust = (b.noise(.0022, 5) > 3.1).astype(np.float32)
    b.add(lay("Dust", rgb(ink), cv2.GaussianBlur(dust, (0, 0), .7 * b.u) * .8))


def glue(b: Board):
    b.paper("#efe9da", .02, "Cream paper")
    a, m, _ = b.full(.20, .5)
    a = np.clip(empty(a, m) + .035 * b.noise(.0018, 7)[..., None], 0, 1)      # no second person behind the first
    grey = np.repeat(pop(lum(a), .5)[..., None], 3, 2)
    rag = lambda pts, n: b.shape(np.concatenate([np.linspace(p, q, 26, endpoint=False) + b.rng.normal(0, .0026, (26, 2)) for p, q in zip(pts, pts[1:] + pts[:1])]))
    torn = [("Photo piece, black and white", grey * rgb("#f2efe8"), [(.0, .0), (.56, .0), (.53, .47), (.0, .52)]), ("Pink", rgb("#f59ab5"), [(.50, -.01), (1.01, -.01), (1.01, .60), (.55, .55)]), ("Black", rgb("#111111"), [(-.01, .50), (.40, .47), (.44, 1.35), (-.01, 1.35)]),
            ("Photo piece, yellow", ramp(lum(a), "#17130a", "#c79a08", "#ffe32e"), [(.50, .74), (1.01, .70), (1.01, 1.35), (.46, 1.35)])]
    for name, c, pts in torn:
        k = rag(pts, 0)
        lip = np.clip(cv2.GaussianBlur(k, (0, 0), .003 * b.w) * 3, 0, 1)
        b.add(shadow(b, lip, .003, .005, .006, .4), lay("Torn edge", rgb("#fbf8f0"), lip), lay(name, c, k))
    for x, y, R, n, c, s in ((.80, .27, .225, 11, "#e8202a", 1), (.175, .955, .200, 9, "#ffe32e", 2), (.885, .800, .120, 10, "#ff6a1f", 5)):
        k = b.shape(star(x, y, R, R * .46, n, np.random.default_rng(b.seed + s), .3 * s))
        b.add(shadow(b, k, .003, .005, .004, .35), lay("Burst", rgb(c), k))
    fig, m = b.cut(.255, 4 / 3 + .004, .5, .36, whole=False)
    d = cv2.distanceTransform((m < .5).astype(np.uint8), cv2.DIST_L2, 5)
    edge = np.clip(.013 * b.w * (1 + .25 * b.noise(.03, 3)) - d + .5, 0, 1)
    v = lum(fig)[..., None]
    dots = halftone(b.h, b.w, 6.2 * b.u, .60 * np.sqrt(np.clip(1.02 - pop(v[..., 0], .4), 0, 1)), 45)
    b.add(shadow(b, edge, .006, .010, .008, .5), lay("White cut edge", rgb("#fdfbf5"), edge), lay("Person, printed", np.clip(.62 * pop(v, .5) + .42 * (1 - dots)[..., None], 0, 1) * rgb("#f7f4ec"), m))
    marks = np.zeros((b.h, b.w), np.float32)
    for x, y, r, s in ((.105, .590, .066, 7), (.915, 1.070, .070, 8), (.10, .12, .055, 9)):
        q = star(x, y, r, r * .45, 8, np.random.default_rng(b.seed + s))
        marks = np.maximum(marks, b.path(q + q[:1], 4.2))
    b.add(lay("Pen bursts", rgb("#101010"), marks * (b.x > .42)), lay("Chalk bursts", rgb("#ffffff"), marks * (b.x <= .42)))
    s = np.linspace(0, 1, 400)
    b.add(lay("Scribble", rgb("#2438e0"), b.path(np.stack([.66 + .28 * s + .030 * np.cos(s * 70), .665 + .032 * np.sin(s * 70) - .03 * s], 1), 3.6)))
    # letters cut from different papers
    t = b.t[0].upper()
    words = t.split()
    rows = words if len(words) <= 3 else [" ".join(q) for q in np.array_split(words, 3)]
    rows = [" ".join(rows[:-1]), rows[-1]] if len(rows) == 3 and len(rows[1]) <= 3 else rows
    faces, papers = ("impact", "georgia bold", "heavy", "mono", "helvetica black", "old italic"), (("#111111", "#ffffff"), ("#ffffff", "#111111"), ("#e8202a", "#ffffff"), ("#ffe32e", "#111111"), ("#2438e0", "#ffffff"), ("#f5efe0", "#e8202a"))
    pile, over, n = np.zeros((b.h, b.w, 3), np.float32), np.zeros((b.h, b.w), np.float32), 0
    for i, r in enumerate(rows):
        step = min(.148, .90 / max(1, len(r)))
        x = .5 - step * (len(r) - 1) / 2
        for ch in r:
            if ch != " ":
                ground, fg = papers[(n * 5 + i) % 6]
                side = 260
                im = Image.new("RGB", (int(side * b.rng.uniform(.80, 1.0)), side), ground)
                f = draw.font(faces[(n * 7 + i) % 6], 230)
                ImageDraw.Draw(im).text((im.width / 2, 130), ch, font=f, fill=fg, anchor="mm")
                c, k = sheet(b, np.asarray(im, np.float32) / 255, x, 1.105 + (i - len(rows) + 1) * .155 + .115 + float(b.rng.uniform(-.008, .008)), step * .98 * im.width / side, float(b.rng.uniform(-9, 9)))
                sh = cv2.GaussianBlur(cv2.warpAffine(k, np.float32([[1, 0, .003 * b.w], [0, 1, .005 * b.w]]), (b.w, b.h)), (0, 0), .003 * b.w) * .5
                pile = pile * (1 - (sh * (1 - k))[..., None])
                over = np.maximum(over, sh * (1 - k) * (over < .01))
                pile, over = pile * (1 - k[..., None]) + c * k[..., None], np.maximum(over, k)
                n += 1
            x += step
    b.add(lay("Cut letters", pile, over))
    b.say(b.t[1], .955, .048, .026, "mono", "#111111", "r")


def ink_draft(b: Board):
    a, m, at = b.full(.30, .62)
    v = pop(lum(a), .35)
    tint = lambda v: ramp(v, "#1c0903", "#6e2c08", "#a8541a", "#e2a56c")
    b.add(lay("Photo in rust", tint(.78 * v)))
    word = b.t[0].lower()
    pale = "#ece6da"
    for i, y in enumerate((.225, .765, 1.305)):
        t = b.fit(word, .5, y, .90, .240, "snell", pale, "c", .8, 1.5)
        k = melt(b.mask(t), 7.5 * b.u, 8 * b.u)
        b.add(lay(f"Brush word {i + 1}", rgb(pale), k))
        if i == 1:
            b.add(lay("Person in front", tint(.92 * v), m * (1 - smooth(b.y, 1.0, 1.08))))
    f = lambda s, y: [text(q, .06 + .88 * i / max(1, len(s) - 1), y, .0225, "helvetica bold", pale, b.w, "l" if i == 0 else "r" if i == len(s) - 1 else "c", 60) for i, q in enumerate(s)]
    b.add(*f(b.t[1].split(), .345), *f([b.t[2], "—", b.t[2]], .905))


def dot_matrix(b: Board):
    a, m, at = b.full(.32, .50)
    s = cv2.GaussianBlur(a, (0, 0), .0030 * b.w)
    v = lum(s)[..., None]
    g = np.clip((v + (s - v) * .62) * rgb("#f4e2ea") * 1.10 + .02, 0, 1)
    b.add(lay("Soft photo", np.clip(g + .045 * b.noise(.0018)[..., None] + .02 * b.noise(.0045, 1)[..., None], 0, 1)))
    pitch = 8.0 * b.u
    lamps = halftone(b.h, b.w, pitch, np.full((b.h, b.w), .40, np.float32), 0)
    b.add(lay("Lamp grid", rgb("#15101a"), (1 - lamps) * .28, "multiply"))
    t = b.fit(b.t[0].lower(), .5, .985, .88, .110, "helvetica medium", "#ffffff", "c", .8, 1.25)
    k = b.mask(t)
    b.add(lay("Glow", rgb("#ffd9ea"), cv2.GaussianBlur(k, (0, 0), .012 * b.w) * .55, "screen"), lay("Lamp title", rgb("#ffffff"), dotted(k, pitch, .50, .38)))
    q = b.fit(b.t[2], .5, 1.250, .88, .044, "helvetica bold", "#ffffff", "c", .8, 1.2)
    k = b.mask(q)
    b.add(lay("Red glow", rgb("#ff2a1c"), cv2.GaussianBlur(k, (0, 0), .012 * b.w) * .75, "screen"), lay("Lamp line", rgb("#ff8a78"), dotted(k, pitch * .62, .50, .36)))
    b.say(b.t[1], .06, .072, .0225, "helvetica medium", "#ffffff", step=.029)


def soft_science(b: Board):
    a, m, at = b.full(.33, .56)
    v = lum(a)[..., None]
    pale = np.clip((v + (a - v) * .28) * .62 + .36, 0, 1) * rgb("#eef2f2")
    frost = cv2.GaussianBlur(pale, (0, 0), .020 * b.w) * .82 + .16
    r = np.random.default_rng(b.seed)
    b.add(lay("Frosted view", np.clip(frost + .012 * b.noise(.0016)[..., None], 0, 1)))
    # a clear pool in the frost, small bubbles round it
    th = np.arctan2(b.y - .655, b.x - at[0])
    R = .345 * (1 + .10 * np.sin(2 * th + 1.2) + .06 * np.sin(3 * th + .4) + .035 * np.sin(5 * th + 2))
    d = np.hypot(b.x - at[0], (b.y - .655) * .78)
    pool = np.clip((R - d) * b.w + .5, 0, 1)
    rim = np.exp(-((d - R) / .0045) ** 2)
    b.add(lay("Shadow of the pool", rgb("#5b6b70"), np.exp(-(np.clip(d - R, 0, 1) / .014) ** 2) * (1 - pool) * .30, "multiply"), lay("Clear pool", np.clip(pop(np.clip((v + (a - v) * .42) * .86 + .12, 0, 1), .15) * rgb("#f2f6f6"), 0, 1), pool))
    side = np.cos(th + 2.3)
    b.add(lay("Rim, light", rgb("#ffffff"), rim * np.clip(side, 0, 1) * .95), lay("Rim, dark", rgb("#53646a"), rim * np.clip(-side, 0, 1) * .55, "multiply"))
    lightm, darkm = np.zeros((b.h, b.w), np.float32), np.zeros((b.h, b.w), np.float32)
    for _ in range(520):
        x, y, q = r.uniform(0, 1), r.uniform(0, 4 / 3), .0022 + .013 * r.random() ** 4
        i, j = min(b.w - 1, int(x * b.w)), min(b.h - 1, int(y * b.w))
        if pool[j, i] > 0 or R[j, i] + .15 * r.random() < d[j, i] - .11 or d[j, i] < R[j, i] + q + .004:
            continue
        n = int((q + .004) * b.w) + 2
        ys, xs = slice(max(0, j - n), j + n), slice(max(0, i - n), i + n)
        e = np.hypot(b.x[ys, xs] - x, b.y[ys, xs] - y)
        ring, t2 = np.exp(-((e - q) / (.0008 + .06 * q)) ** 2), (b.x[ys, xs] - x + b.y[ys, xs] - y) / np.maximum(e, 1e-6)
        lightm[ys, xs] = np.maximum(lightm[ys, xs], np.maximum(ring * np.clip(-t2, 0, 1), np.exp(-(np.hypot(b.x[ys, xs] - x + q * .4, b.y[ys, xs] - y + q * .4) / (q * .2)) ** 2)))
        darkm[ys, xs] = np.maximum(darkm[ys, xs], ring * np.clip(t2 * .7 + .25, 0, 1))
    b.add(lay("Bubbles, dark", rgb("#4c5c63"), darkm * .50, "multiply"), lay("Bubbles, light", rgb("#ffffff"), lightm))
    b.add(b.fit(b.t[0].upper(), .055, .128, .46, .078, "helvetica light", "#1c2427", "l", .8, 1.15))
    lab = b.box(.055, 1.150, .945, 1.268)
    b.add(shadow(b, lab, .002, .006, .008, .22), lay("Label", rgb("#ddd3b6"), lab))
    b.say(b.t[2], .080, 1.186, .0180, "helvetica medium", "#2b2a24", step=.027)
    b.say(b.t[1], .400, 1.186, .0180, "helvetica medium", "#2b2a24", step=.027)
    bars, x = np.zeros((b.h, b.w), np.float32), .765
    while x < .915:
        n = r.choice([.0016, .0030, .0046])
        bars = np.maximum(bars, b.box(x, 1.172, x + n, 1.246))
        x += n + r.choice([.0018, .0032])
    b.add(lay("Bar code", rgb("#2b2a24"), bars))


def frame_error(b: Board):
    red = "#e4232b"
    a, m, at = b.full(.34, .72)
    b.add(lay("Photo", pop(a, .22)))
    n = 27
    ry = round(n * 4 / 3)
    r = b.rng
    # blocks that jumped sideways, never across the face
    j, i = (b.y * n).astype(int), (b.x * n).astype(int)
    fx, f0, f1 = at[0] * n, (at[1] - .02) * n, (at[2] + .02) * n
    fw = max(3, (at[2] - at[1]) * n * .48)
    sx, sy, jump = np.zeros((ry + 1, n + 1), np.float32), np.zeros((ry + 1, n + 1), np.float32), np.zeros((ry + 1, n + 1), bool)
    hole = np.zeros((ry + 1, n + 1), np.float32)
    clear = lambda x0, y0, x1, y1: x1 < fx - fw or x0 > fx + fw or y1 < f0 or y0 > f1
    for _ in range(70):
        ww, hh = int(r.integers(2, 9)), int(r.integers(1, 4))
        x0, y0 = int(r.integers(0, n - ww + 1)), int(r.integers(5, ry - hh))
        jx, jy = int(r.integers(-7, 8)), int(r.integers(-2, 3))
        if clear(x0, y0, x0 + ww, y0 + hh) and clear(x0 + jx, y0 + jy, x0 + ww + jx, y0 + hh + jy):      # and no second copy of the face either
            sx[y0:y0 + hh, x0:x0 + ww], sy[y0:y0 + hh, x0:x0 + ww], jump[y0:y0 + hh, x0:x0 + ww] = jx / n, jy / n, True
    b.add(lay("Moved blocks", pop(cv2.remap(a, ((b.x + sx[j, i]) * b.w).astype(np.float32), ((b.y + sy[j, i]) * b.w).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101), .22), jump[j, i].astype(np.float32)))
    N = 81                                                         # the red eats in from the sides in small squares
    J, I = (b.y * N).astype(int), (b.x * N).astype(int)
    field = look.noise(int(4 / 3 * N) + 1, N + 1, 9, b.seed + 2) * .10 + look.noise(int(4 / 3 * N) + 1, N + 1, 2.2, b.seed + 3) * .045
    cx, cy = (np.arange(N + 1) + .5) / N, (np.arange(int(4 / 3 * N) + 1)[:, None] + .5) / N
    far = np.maximum(np.abs(cx - at[0]) / .56, np.abs(cy - (at[1] + at[2]) / 2 - .06) / .56) + field
    hole = (far > .84).astype(np.float32)
    red_m = hole[np.minimum(J, hole.shape[0] - 1), np.minimum(I, N)]
    red_m = np.maximum(red_m, (b.y < 27 / N) * 1.0)
    low = max(1.035, at[2] + .03) + look.noise(1, N + 1, 3, b.seed + 5)[0] * .022 if "\n" in b.t[2] else np.full(N + 1, 1.16)      # a red floor for the last words
    red_m = np.maximum(red_m, ((J + .5) / N > low[np.minimum(I, N)]) * 1.0)
    b.add(lay("Red", rgb(red), red_m))
    dots = halftone(b.h, b.w, 13 * b.u, .10 + .42 * smooth(b.y, 1.00, 1.32), 45)
    b.add(lay("Dark dots", rgb("#a90f18"), dots * red_m * (b.y > 1.0)))
    b.add(lay("White box", rgb("#fbf7f2"), b.box(.63, 0, 1.0, 27 / N)))
    b.say(b.t[0], .045, .135, .142, "helvetica medium", "#ffffff", track=-30, step=.140, wide=.565)
    b.say(b.t[1], .660, .072, .050, "helvetica medium", red, track=-15, step=.054)
    t = b.t[2]
    b.say(t, .045, 1.170 if "\n" in t else 1.290, .142, "helvetica medium", "#ffffff", track=-30, step=.128)


def liminal(b: Board):
    a, m, at = b.full(.17, .52, .58)
    mono = lambda q: ramp(np.clip(lum(q) * 1.05, 0, 1), "#021418", "#0b4a58", "#3d9fb0", "#b6e4e6", "#f6ffff")
    tint = lambda q: np.clip(.70 * mono(q) + .30 * q, 0, 1)

    def drag(q, long):                                             # a slow shutter: even trail to both sides
        n = max(3, int(long * b.w)) | 1
        k = np.hanning(n + 2)[1:-1].astype(np.float32)
        return cv2.filter2D(q, -1, (k / k.sum())[None], borderType=cv2.BORDER_REFLECT_101)
    back = empty(a, m)                                             # without the person, so that no ghost stands in the streaks
    b.add(lay("Moving background", tint(np.clip(drag(back, .22), 0, 1))))
    mm = drag(m, .085)
    b.add(lay("Trail", tint(np.clip(drag(a * m[..., None], .085) / np.maximum(mm, .02)[..., None], 0, 1)), mm * .92), lay("Person, a moment sharp", tint(a), m * .62))
    b.add(lay("Dark above and below", rgb("#01090c"), np.clip(1 - smooth(b.y, .02, .34), 0, 1) * .50 + smooth(b.y, 1.02, 1.36) * .55), lay("Grain", rgb("#ffffff"), np.clip(b.noise(.0016, 3) * .06, 0, .2), "screen"))
    b.add(lay("White margin", rgb("#f3f5f4"), b.box(0, 0, .130, 4 / 3)))
    b.add(b.fit(b.t[0].lower(), .165, .112, .785, .052, "helvetica medium", "#f4ffff", "l", .9, 1.5))
    b.say(b.t[1], .945, .200, .0300, "helvetica medium", "#f4ffff", "r", 20, step=.040)
    b.say(b.t[2], .165, 1.258, .0205, "helvetica medium", "#f4ffff", "l", 60, step=.030)
    b.add(lay("Mark", rgb("#101414"), np.maximum(b.shape(star(.065, 1.160, .026, .026, 40, None)) * (1 - b.shape(star(.075, 1.152, .015, .015, 30, None))), b.box(.040, 1.215, .090, 1.2165))))
    b.say("26\n12", .040, 1.250, .0230, "helvetica bold", "#101414", step=.028)


def spectrum(b: Board):
    blue = "#0f12f2"
    b.add(lay("White", rgb("#f6f6f4") * np.ones((b.h, b.w, 1), np.float32)))
    a, m, at = b.full(.36, .37)
    v = pop(lum(a), .45)
    dots = halftone(b.h, b.w, 7.6 * b.u, .74 * np.sqrt(np.clip(1.0 - v, 0, 1)), 30)
    pic = b.shape([(.0, .0), (1.0, .0), (1.0, .752), (.0, .744)])
    b.add(lay("Photo in one colour", rgb(blue), dots * pic))
    y = .752
    r1, r2, r3 = b.t[0].split("\n"), b.t[1].split("\n"), b.t[2].split("\n")
    s = .108
    fit = lambda rows, wide, size: min(size, wide * 1000 / max(draw.font("helvetica", 1000).getlength(q) for q in rows))
    s1, s2 = fit(r1, .52, s), fit(r2, .47, s)
    b.say("\n".join(r1[:2]), .012, y + s1 * .80, s1, "helvetica", blue, track=-35, step=s1 * .95)
    e1 = y + s1 * (.80 + .95 * (min(2, len(r1)) - 1)) + s1 * .045     # the next block cuts into the tails of the letters
    b.add(lay("Block 1", rgb(blue), b.shape([(.545, y - .006), (1.0, y), (1.0, e1 - .020), (.545, e1 - .012)])))
    b.say("\n".join(r2[:2]), .535, e1 + s2 * .80, s2, "helvetica", blue, track=-35, step=s2 * .95)
    e2 = e1 + s2 * (.80 + .95 * (min(2, len(r2)) - 1)) + s2 * .045
    b.add(lay("Block 2", rgb(blue), b.shape([(.0, e1), (.520, e1 + .006), (.520, e2 + .010), (.0, e2)])))
    b.say("\n".join(r3[:2]), .012, e2 + s * .90, s, "helvetica", blue, track=-35, step=s * .90)
    b.add(lay("Block 3", rgb(blue), b.shape([(.155, e2 + .012), (1.0, e2), (1.0, 4 / 3), (.165, 4 / 3)])))


def cloud(b: Board):
    a, m, at = b.full(.27, .74, .42)
    v = pop(lum(a), .20)
    tint = ramp(np.clip(v * .92 + .08, 0, 1), "#082063", "#2458b4", "#5f98dc", "#b4d4f6", "#f4faff")
    b.add(lay("Photo in blue", tint))
    b.add(lay("Deep blue at the foot", rgb("#0c2f7c"), smooth(b.y, .80, 1.26) * .82))
    haze = np.clip(np.exp(-(np.hypot(b.x - .06, b.y - .05) / .62) ** 2) * .95 + .20 * (1 - smooth(b.y, 0, .8)), 0, 1)
    b.add(lay("Light from the corner", ramp(np.clip(haze, 0, 1), "#9fc4f2", "#f1d9f2", "#ffffff"), haze, "screen"))
    flare = np.zeros((b.h, b.w), np.float32)
    for x, y, r, k in ((.255, .235, .070, .42), (.40, .37, .030, .55), (.56, .53, .115, .20), (.86, .83, .050, .34)):
        d = np.hypot(b.x - x, b.y - y)
        flare = np.maximum(flare, (np.clip((r - d) * b.w, 0, 1) * .30 + np.exp(-((d - r) / .0016) ** 2)) * k)
    b.add(lay("Lens rings", rgb("#ffffff"), flare, "screen"))
    line = np.zeros((b.h, b.w), np.float32)
    for y in (.150, 1.020):
        line = np.maximum(line, b.box(.045, y, .955, y + .0013))
    for x in (.150, .800):
        line = np.maximum(line, b.box(x, .045, x + .0013, 1.288))
    for x, y in ((.150, .150), (.800, .150), (.150, 1.020), (.800, 1.020)):
        line = np.maximum(line, b.box(x - .009, y - .009, x + .0103, y + .0103) - b.box(x - .007, y - .007, x + .0083, y + .0083))
    b.add(lay("Fine lines", rgb("#ffffff"), line * .70))
    sq, c = np.zeros((b.h, b.w), np.float32), .026
    for j in range(7):
        for i in range(9):
            if b.rng.random() < (i + j * .8) / 12.5:
                x, y = 1.0 - (9 - i) * c, 4 / 3 - (7 - j) * c
                sq = np.maximum(sq, b.box(x + .002, y + .002, x + c - .002, y + c - .002, .004))
    b.add(lay("Pixels", rgb("#ffffff"), sq * .94))
    t = b.t[0].lower()
    f = draw.font("helvetica light", 1000)
    size = .150
    track = min(420, max(0, (.60 - f.getlength(t) / 1000 * size) / max(1, len(t) - 1) / size * 1000))
    size = min(size, size * .66 / (f.getlength(t) / 1000 * size + track / 1000 * size * (len(t) - 1)))
    b.say(t, .042, 1.165, size, "helvetica light", "#ffffff", track=track)
    b.say(b.t[1], .782, .182, .0215, "helvetica medium", "#0d3a8c", "r", 120)
    b.say(b.t[2], .048, 1.215, .0170, "helvetica medium", "#ffffff", "l", 160)


MAKE = {"gilded-folk": gilded_folk, "soft-future": soft_future, "field-theory": field_theory, "data-poetry": data_poetry, "dream-digitalism": dream, "type-riot": type_riot, "paper-trail": paper_trail, "xerox-brutalism": xerox,
        "glue-theory": glue, "ink-draft": ink_draft, "dot-matrix": dot_matrix, "soft-science": soft_science, "frame-error": frame_error, "liminal-blur": liminal, "type-spectrum": spectrum, "cloud-core": cloud}


# ---------------------------------------------------------------- run

def say(style: str, title: str | None, lines: str | None) -> list[str]:
    """The ready words of a style with the title and small texts replaced; ` / ` separates texts, \\n starts a new line."""
    t = list(WORDS[style])
    clean = lambda q: "\n".join(" ".join(r.split()) for r in q.replace("\\n", "\n").split("\n") if r.strip())
    if title and title.strip():
        t[0] = clean(title)
        if "\n" in WORDS[style][0] and "\n" not in t[0] and " " in t[0]:      # this style sets the title in two lines
            q = t[0].split(" ")
            t[0] = "\n".join(" ".join(r) for r in np.array_split(q, 2))
        elif "\n" not in WORDS[style][0]:
            t[0] = t[0].replace("\n", " ")
    for i, q in enumerate((lines or "").split("/")[:len(t) - 1]):
        if q.strip():
            t[i + 1] = clean(q)
    return t


def layers(p: dict, w: int, style: str, title: str | None = None, lines: str | None = None, seed: int = 4) -> dict:
    b = Board(p, w, say(style, title, lines), seed)
    MAKE[style](b)
    return {"w": w, "h": b.h, "stack": b.st, "style": style}


def run(target: str | list, style: str = "all", title: str | None = None, lines: str | None = None, width: int = 2160, seed: int = 4, out: Path | None = None, psd: bool = False, layers_only: bool = False, log=print) -> list[Path]:
    from .make import OUT, one_at_a_time, retire
    from .make import small as post
    out = out or OUT / "poster"
    want = NAMES if style == "all" else tuple(q.strip().lower().replace(" ", "-") for q in style.split(",") if q.strip())
    bad = [q for q in want if q not in MAKE]
    if bad or not want:
        raise PhotoError(f"no style called {', '.join(bad) or '(empty)'}. Ready: {', '.join(NAMES)}, or all")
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
                a, name = combo.paint(L), f"{f.stem}_{q}"
                for d, how in ((out / f"{name}.jpg", save), (out / "to-post-1080" / f"{name}.jpg", post)):
                    retire(d)
                    how(a, d)
                made.append(out / f"{name}.jpg")
                if psd or layers_only:
                    from .psd import combo as build
                    made.append(build(L, out / f"{name}.psd", out / "work" / "psd" / name, log, show=layers_only, start=not layers_only))
            log(f"  {f.stem}: {len(want)} style(s)  {width} x {round(width * 4 / 3)}  {time.time() - t0:.0f} s")
    return made
