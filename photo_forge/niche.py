"""Niche photo processes, picked at random but with an eye for what suits each photo.

Nothing here is copied from one picture: each style follows how the real process works (light, chemistry, paper)."""
from __future__ import annotations

import time
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from . import cut, draw, look
from .draw import rgb
from .effects import blur, crisp, even, head_mask, mix, noise, place, ramp, stroke
from .look import smooth
from .pics import PhotoError, files, focus, load, ready, save, see

STYLES = {}
MONO = "/System/Library/Fonts/Menlo.ttc"


def style(name: str, about: str, need: int = 1, suits=lambda s: 0.0):
    def add(fn):
        STYLES[name] = (fn, about, need, suits)
        return fn
    return add


class Shot:
    """One photo; the cut-out is only worked out when a style asks for it."""

    def __init__(self, path: Path, name: str, seen: dict):
        self.path, self.name, self.seen, self.a = path, name, seen, load(path)
        h, w = self.a.shape[:2]
        self.faces = sorted(([float(v) for v in q[:4]] for q in seen["faces"]), key=lambda q: -q[2] * q[3])
        self.at = focus(seen)
        s = cv2.resize(self.a, (160, round(160 * h / w)), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(s, cv2.COLOR_RGB2HSV)
        y = look.lum(s)
        self.green = float(((hsv[..., 0] > 48) & (hsv[..., 0] < 170) & (hsv[..., 1] > .14) & (hsv[..., 2] > .08)).mean())
        self.dark = float((y < .22).mean())
        self.lamps = float(np.clip(((y > .85) & (blur(y, 12) < .45)).mean() * 40, 0, 1))
        self.person = float(max([q[2] * q[3] for q in (list(map(list, seen["people"])) or [[0, 0, 0, 0]])]))
        self.warm = float(np.clip((s[..., 0] - s[..., 2]).mean() * 4, -1, 1))
        self.detail = float(np.clip(np.abs(y - blur(y, 2)).mean() * 25, 0, 1))

    @cached_property
    def own(self):
        c = cut.subject(self.path)
        if c is None:
            return None
        q = cv2.imread(str(c), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
        return q if q.shape[:2] == self.a.shape[:2] else cv2.resize(q, self.a.shape[1::-1], interpolation=cv2.INTER_AREA)

    def fit(self, h: int, w: int, zoom: float = 1.0, at=None, what=None) -> np.ndarray:
        """The photo (or `what`, a layer of the same size) cropped round its subject to h x w."""
        a = self.a if what is None else what
        H, W = self.a.shape[:2]
        x0, y0, cw, ch = self.box(h / w, zoom, at)
        c = a[int(y0 * H):int(y0 * H) + max(2, int(ch * H)), int(x0 * W):int(x0 * W) + max(2, int(cw * W))]
        return np.clip(cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA if c.shape[1] > w else cv2.INTER_CUBIC), 0, 1)

    def box(self, ratio: float, zoom: float = 1.0, at=None) -> tuple[float, float, float, float]:
        H, W = self.a.shape[:2]
        cw = min(W, H / ratio) / zoom
        ch = cw * ratio
        ax, ay = at or self.at
        x0, y0 = np.clip(ax * W - cw / 2, 0, W - cw), np.clip(ay * H - ch * .5, 0, H - ch)
        return x0 / W, y0 / H, cw / W, ch / H

    def mask(self, h: int, w: int, **k) -> np.ndarray:
        return np.zeros((h, w), np.float32) if self.own is None else self.fit(h, w, what=self.own[..., 3], **k)

    def spots(self, ratio: float, **k) -> list:
        x0, y0, cw, ch = self.box(ratio, **k)
        return [[(f[0] - x0) / cw, (f[1] - y0) / ch, f[2] / cw, f[3] / ch] for f in self.faces]


# ---------- shared pieces ----------
def leak(h: int, w: int, seed: int, side: float) -> np.ndarray:
    """Light that crept into the camera from one side."""
    x = np.linspace(0, 1, w)[None] if side > .5 else np.linspace(1, 0, w)[None]
    wob = cv2.resize(np.random.default_rng(seed).uniform(-.10, .16, (6, 1)).astype(np.float32), (1, h), interpolation=cv2.INTER_CUBIC)
    v = smooth(x + wob, .80, 1.05).astype(np.float32)
    return v[..., None] * rgb("#ff5a1c") * .95 + (v ** 2.6)[..., None] * rgb("#ffd36a") * .7


def screen(a, b):
    return 1 - (1 - np.clip(a, 0, 1)) * (1 - np.clip(b, 0, 1))


def lay(page: np.ndarray, pic: np.ndarray, cx: float, cy: float, deg: float, u: float, shade: float = .45, alpha: np.ndarray | None = None) -> None:
    """Put a print on the page (in place): turned a little, with its shadow. cx, cy: its centre in pixels."""
    H, W = page.shape[:2]
    h, w = pic.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1)
    M[:, 2] += (cx - w / 2, cy - h / 2)
    r = int(np.hypot(h, w) / 2 + 40 * u)
    x0, y0, x1, y1 = max(0, int(cx - r)), max(0, int(cy - r)), min(W, int(cx + r)), min(H, int(cy + r))
    if x1 <= x0 or y1 <= y0:
        return
    M[:, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    k = cv2.warpAffine(np.ones((h, w), np.float32) if alpha is None else alpha, M, size, flags=cv2.INTER_LINEAR)
    p = cv2.warpAffine(pic, M, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    sh = cv2.warpAffine(k, np.float32([[1, 0, 4 * u], [0, 1, 7 * u]]), size)
    part = page[y0:y1, x0:x1]
    part *= (1 - np.maximum(blur(sh, 12 * u) * shade, blur(sh, 3 * u) * shade * .6))[..., None]
    part[:] = np.clip(mix(part, p, k), 0, 1)


def film(a: np.ndarray, u: float, seed: int, warm: float = 1.0) -> np.ndarray:
    """A plain colour negative look: soft shoulder, warm light, green-blue shadows."""
    y = look.lum(a)[..., None]
    b = y + (a - y) * .92
    b = np.clip(b, 0, 1) ** 1.05
    b = b * .90 + .035 + (b * b * (3 - 2 * b) - b) * .35
    b = b + np.float32([.020, .006, -.030]) * warm * y + np.float32([-.012, .006, .014]) * (1 - y)
    return np.clip(b + (noise(*a.shape[:2], 1.3 * u, seed) * .013)[..., None], 0, 1)


def ripples(h, w, u, seed):
    return noise(h, w, 60 * u, seed) * .5 + noise(h, w, 18 * u, seed + 1) * .25


# ---------- the styles ----------
@style("cyanotype", "sun print: Prussian blue brushed on watercolour paper", suits=lambda s: .5 * s.detail + .4 * (s.person < .2) - .6 * s.dark)
def cyanotype(shots, h, w, u, seed):
    rng = np.random.default_rng(seed)
    X0, Y0, X1, Y1 = 118 * u, 118 * u, w - 118 * u, h - 150 * u
    ph, pw = int(Y1 - Y0), int(X1 - X0)
    v = crisp(even(look.lum(shots[0].fit(ph, pw))), u, .8)
    v = smooth(v, .02, .98) * .55 + v * .45
    tooth = noise(h, w, 2.6 * u, seed) * .5 + noise(h, w, 7 * u, seed + 1) * .5
    paper = rgb("#f3eee2") * (1 + tooth * .012 + noise(h, w, 260 * u, seed + 2) * .008)[..., None]
    lay_ = np.zeros((h, w), np.float32)                            # where the brush put the chemistry
    for i in range(34):
        y = Y0 - 34 * u + (Y1 - Y0 + 68 * u) * i / 33
        a, b = X0 - rng.uniform(20, 82) * u, X1 + rng.uniform(20, 82) * u
        cv2.line(lay_, (int(a), int(y + rng.normal(0, 5) * u)), (int(b), int(y + rng.normal(0, 5) * u)), 1.0, int(rng.uniform(30, 46) * u), cv2.LINE_AA)
    hair = cv2.resize(rng.normal(size=(int(h / (2.4 * u)), 7)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    far = np.clip(cv2.distanceTransform((lay_ > .5).astype(np.uint8), cv2.DIST_L2, 5) / (46 * u), 0, 1)
    coat = smooth(far + hair * .16 + tooth * .05, .06, .22) * lay_
    inside = smooth(draw.box((h, w), X0 - 26 * u, Y0 - 26 * u, pw + 52 * u, ph + 52 * u) * 1.0 + 0, 0, 1)
    inside = np.clip(blur(inside, 12 * u) * 1.6 - .3 + hair * .10, 0, 1)
    coat = np.maximum(coat, inside * (1 - .16 * smooth(hair + tooth * .3, 1.5, 2.4)))            # over the picture itself the brush left no gaps
    dose = np.ones((h, w), np.float32)                             # 1 = fully blue
    dose[int(Y0):int(Y0) + ph, int(X0):int(X0) + pw] = 1 - v
    dose = np.clip(dose + tooth * .030 + ripples(h, w, u, seed + 3) * .035, 0, 1)
    ink = ramp(dose, (0, "#eef0ea"), (.18, "#b9d0de"), (.45, "#5b92bd"), (.72, "#1d5590"), (1, "#0a2a5c"))
    return np.clip(mix(paper, ink, coat), 0, 1)


@style("aerochrome", "infrared film: green leaves turn pink and red", suits=lambda s: 1.6 * s.green - .6 * s.dark)
def aerochrome(shots, h, w, u, seed):
    s = shots[0]
    a, m = s.fit(h, w), s.mask(h, w) if s.person > .02 else np.zeros((h, w), np.float32)
    hsv = cv2.cvtColor(cv2.GaussianBlur(a, (0, 0), max(.6, 1.2 * u)).astype(np.float32), cv2.COLOR_RGB2HSV)
    H_, S_, V_ = cv2.split(hsv)
    leaf = smooth(H_, 44, 62) * (1 - smooth(H_, 112, 136)) * smooth(S_, .07, .20)
    dry = smooth(H_, 18, 30) * (1 - smooth(H_, 44, 62)) * smooth(S_, .16, .34)
    leaf, dry = (cv2.GaussianBlur(q, (0, 0), 1.5 * u) * (1 - m) for q in (leaf, dry))
    y = look.lum(a)
    busy = blur(np.abs(y - blur(y, 5 * u)), 16 * u)                # leaves are full of small shadows, a green river is not
    leaf = leaf * smooth(busy, .016, .034)
    lift = np.clip(even(y) ** .80 * 1.02, 0, 1)
    pink = ramp(lift, (0, "#1c0410"), (.22, "#7a0e36"), (.48, "#d42a66"), (.72, "#f77ba0"), (1, "#ffe3e6"))
    peach = ramp(lift, (0, "#1c0c12"), (.35, "#8d4358"), (.7, "#e6a59a"), (1, "#fff1e6"))
    rest = np.clip(a * np.float32([.86, .97, 1.06]), 0, 1)
    blue = smooth(H_, 178, 200) * (1 - smooth(H_, 255, 280)) * smooth(S_, .10, .30) * (1 - m)
    rest = mix(rest, np.clip(rest * np.float32([.42, .80, .92]), 0, 1), blue * .75)       # skies go deep teal
    out = mix(mix(rest, peach, dry * .78), pink, leaf)
    y2 = look.lum(out)
    out = out + (smooth(y2, 0, 1) - y2)[..., None] * .22
    out = out + blur(np.clip(out - .72, 0, 1), 14 * u) * np.float32([1, .72, .78]) * .8
    return np.clip(out + (noise(h, w, 1.4 * u, seed) * .017)[..., None], 0, 1)


@style("tintype", "wet plate on metal: silver tones, poured edges, one sharp plane", suits=lambda s: .9 * (s.person > .10) + .3 * s.detail - .5 * s.dark)
def tintype(shots, h, w, u, seed):
    s = shots[0]
    rng = np.random.default_rng(seed)
    a = s.fit(h, w)
    yy, xx = np.mgrid[-1:1:h * 1j, -1:1:w * 1j].astype(np.float32)
    m = s.mask(h, w)
    soft = np.clip(1 - blur(m, 10 * u) * 1.3, 0, 1) if m.max() > .5 else smooth(np.hypot(xx, yy), .35, 1.0)
    y = look.lum(a)
    v = mix(crisp(even(y), u, .75)[..., None], even(look.lum(blur(a, 13 * u)))[..., None], soft)[..., 0]
    if m.max() > .5:                                               # the sitter is lit, the place falls back
        v = mix((v * .82)[..., None], np.clip(crisp(even(y, m), u, .6) ** .80, 0, 1)[..., None], m)[..., 0]
    v = np.clip(v ** 1.12 * .95, 0, 1)
    v = v * (1 - .50 * smooth(np.hypot(xx * .95, yy * .95), .55, 1.35))
    edge = (1 - np.maximum(np.abs(xx) ** 8, np.abs(yy) ** 8) ** (1 / 8)) * w / 2 / u            # distance to the plate's rim
    pour = 24 + noise(h, w, 330 * u, seed + 1) * 11 + noise(h, w, 60 * u, seed + 2) * 2.2 + noise(h, w, 7 * u, seed + 8) * .5
    ring = np.exp(-((edge - pour) / 3.0) ** 2) * .34 + np.exp(-((edge - pour * 1.4 - 8) / 14) ** 2) * .07
    bare = 1 - smooth(edge - pour, -3, 3)
    flow = cv2.resize(np.random.default_rng(seed + 3).normal(size=(7, 60)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * .014      # it ran down the plate
    v = np.clip(v + ring + flow + noise(h, w, 1.7 * u, seed + 5) * .014, 0, 1)
    v = mix(v[..., None], (.11 + .035 * noise(h, w, 24 * u, seed + 6) + .02 * noise(h, w, 3 * u, seed + 7))[..., None], bare)[..., 0]
    for _ in range(26):                                            # comets and dust in the collodion
        x, y_, L = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(4, 46) * u
        if any(-.25 < (x / w - f[0]) / f[2] < 1.25 and -.4 < (y_ / h - f[1]) / f[3] < 1.3 for f in s.spots(h / w)):
            continue                                               # never across a face
        cv2.line(v, (int(x), int(y_)), (int(x + rng.normal(0, 3) * u), int(y_ + L)), float(rng.choice([.72, .06])), max(1, round(rng.uniform(.5, 1.5) * u)), cv2.LINE_AA)
    out = ramp(np.clip(v, 0, 1), (0, "#0c0a09"), (.3, "#3b342e"), (.6, "#83786b"), (.85, "#c9bca8"), (1, "#eee3d0"))
    plate = draw.box((h, w), 14 * u, 14 * u, w - 28 * u, h - 28 * u, 26 * u)
    return np.clip(out * plate[..., None] + rgb("#050505") * (1 - plate)[..., None], 0, 1)


@style("trichrome", "three exposures through red, green and blue: what moved turns to colour", suits=lambda s: .7 * s.detail + .3 * (s.person > .03) - .4 * s.dark - .8 * s.green)
def trichrome(shots, h, w, u, seed):
    s = shots[0]
    a, m = s.fit(h, w), s.mask(h, w)
    hold = np.clip(blur(m, 5 * u) * 1.4, 0, 1)                     # you stood still
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    y = even(look.lum(a))
    move = smooth(blur(y, 5 * u), .30, .75) * .75 + .25            # light things (water, cloud) move most
    out = np.empty_like(a)
    for c in range(3):
        n1, n2 = noise(h, w, 120 * u, seed + c * 7), noise(h, w, 120 * u, seed + c * 7 + 1)
        dx = ((c - 1) * 15 + n1 * 8) * u * move * (1 - hold)
        dy = ((1 - c) * 26 + n2 * 11) * u * move * (1 - hold)
        out[..., c] = cv2.remap(a[..., c], xx + dx.astype(np.float32), yy + dy.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    split = out - a                                                # only what moved is coloured, the rest stays a normal photo
    out = np.clip(a + split * 1.25, 0, 1)
    out = out * .94 + .02 + (out * out * (3 - 2 * out) - out) * .40
    return np.clip(out + (noise(h, w, 1.3 * u, seed + 40) * .013)[..., None], 0, 1)


@style("redscale", "film loaded backwards: everything burns orange and red, light leaks in", suits=lambda s: .5 * s.warm + .4 * s.detail + .3 * (s.dark < .5))
def redscale(shots, h, w, u, seed):
    a = shots[0].fit(h, w)
    v = crisp(even(look.lum(a) * .8 + a[..., 0] * .2), u, .45)
    out = ramp(v, (0, "#140203"), (.25, "#6d0d06"), (.5, "#cf3a0a"), (.74, "#f58c1a"), (.92, "#ffd65a"), (1, "#fff2b8"))
    out = mix(out, np.clip(a * np.float32([1.25, .72, .34]), 0, 1), np.full((h, w), .16, np.float32))
    out = screen(out, leak(h, w, seed, np.random.default_rng(seed).random()) * .9)
    out = out + blur(np.clip(out - .75, 0, 1), 16 * u) * np.float32([1, .5, .2]) * .7
    return np.clip(out + (noise(h, w, 1.6 * u, seed + 2) * .022)[..., None], 0, 1)


@style("instant", "faded instant print lying on coloured card", suits=lambda s: .3 + .3 * s.warm + .2 * (s.person > .05))
def instant(shots, h, w, u, seed):
    rng = np.random.default_rng(seed)
    card = rgb(["#c9583a", "#d9a441", "#4d6a5b", "#33506b", "#b9a793"][int(rng.integers(5))])
    page = (card * (1 + noise(h, w, 2.4 * u, seed) * .018 + noise(h, w, 300 * u, seed + 1) * .03)[..., None]).astype(np.float32)
    side = int(min(800 * u, h - 420 * u))
    a = shots[0].fit(side, side)
    y = look.lum(a)[..., None]
    b = y + (a - y) * .80
    b = b * .74 + .13
    b = b + np.float32([.045, .020, -.055]) * y + np.float32([-.030, .012, .030]) * (1 - y)
    n = ripples(side, side, u, seed + 2)
    yy, xx = np.mgrid[-1:1:side * 1j, -1:1:side * 1j].astype(np.float32)
    rim = smooth(np.maximum(np.abs(xx), np.abs(yy)) + n * .035, .86, 1.02)
    b = mix(b, np.broadcast_to(rgb("#e9d3a4"), b.shape), rim * .34)                            # developer did not reach the corners evenly
    b = b + (smooth(noise(side, side, 190 * u, seed + 3), .8, 2.2) * .07)[..., None] * rgb("#ffcf8a")
    b = blur(b, .7 * u) + (noise(side, side, 2.0 * u, seed + 4) * .010)[..., None]
    b = np.clip(b + (smooth(1 - np.abs(xx * .9 + yy * .55 + .55), .80, 1) * .045)[..., None], 0, 1)
    W, H, top = side + int(96 * u), side + int(268 * u), int(54 * u)
    print_ = (rgb("#f4f0e6") * (1 + noise(H, W, 1.6 * u, seed + 5) * .006 + noise(H, W, 200 * u, seed + 6) * .008)[..., None]).astype(np.float32)
    x = (W - side) // 2
    well = np.zeros((H, W), np.float32)
    well[top:top + side, x:x + side] = 1
    print_ *= (1 - np.clip(blur(well, 3 * u) - well, 0, 1) * .35)[..., None]
    print_[top:top + side, x:x + side] = b
    lay(page, print_, w / 2 + rng.uniform(-14, 14) * u, h / 2, rng.uniform(-4.5, 4.5), u, .55, draw.box((H, W), 0, 0, W, H, 8 * u))
    return page


@style("joiner", "one view built from many small prints laid over each other", suits=lambda s: .7 * s.detail + .2 * (s.dark < .5))
def joiner(shots, h, w, u, seed):
    s = shots[0]
    rng = np.random.default_rng(seed)
    page = (rgb("#ddd6ca") * (1 + noise(h, w, 2.6 * u, seed) * .012 + noise(h, w, 260 * u, seed + 1) * .014)[..., None]).astype(np.float32)
    mx, my = 62 * u, 62 * u
    H, W = int(h - 2 * my), int(w - 2 * mx)
    a = s.fit(H, W)
    cols, rows = 5, max(4, round(5 * H / W / 1.18))
    cw, ch = W / cols, H / rows
    todo = [((c + .5) * cw, (r + .5) * ch, 1.0) for r in range(rows) for c in range(cols)]
    rng.shuffle(todo)
    for f in s.spots(H / W)[:1]:                                   # the face gets one whole print, on top
        if f[2] * W < cw * 1.05:
            todo.append(((f[0] + f[2] / 2) * W, (f[1] + f[3] / 2) * H, .0))
    for x, y, loose in todo:
        pw, ph = cw * rng.uniform(1.10, 1.26), ch * rng.uniform(1.10, 1.24)
        k = 1 + rng.uniform(-.03, .11) * loose                     # each one taken from a slightly different spot
        sx, sy = x + rng.normal(0, .055) * cw * loose, y + rng.normal(0, .055) * ch * loose
        M = np.float32([[1 / k, 0, sx - pw / 2 / k], [0, 1 / k, sy - ph / 2 / k]])
        p = cv2.warpAffine(a, M, (int(pw), int(ph)), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        p = np.clip(p * rng.uniform(.90, 1.10) * (1 + rng.normal(0, .022, 3)), 0, 1).astype(np.float32)
        p = p * .95 + .025
        e = int(7 * u)
        q = np.full((p.shape[0] + 2 * e, p.shape[1] + 2 * e, 3), .955, np.float32) * np.float32([1, .992, .97])
        q[e:-e, e:-e] = p
        lay(page, q, mx + x + rng.normal(0, 5) * u * loose, my + y + rng.normal(0, 5) * u * loose, rng.normal(0, 2.0) * max(loose, .4), u, .40)
    return page


@style("double", "two exposures on one frame: a landscape inside your outline", need=2, suits=lambda s: 1.5 * (len(s.faces) > 0) * (s.person > .12) + .4 * (s.dark < .5))
def double(shots, h, w, u, seed):
    s, view = shots[0], shots[1]
    zoom, at = 1.0, s.at
    if s.faces and s.person:                                       # come closer: head and shoulders
        f = s.faces[0]
        zoom = float(np.clip(.27 / max(.02, f[2] * s.a.shape[1] / min(s.a.shape[1], s.a.shape[0] * w / h)), 1, 2.6))
        at = (f[0] + f[2] / 2, f[1] + f[3] * 1.35)
    a, m = s.fit(h, w, zoom=zoom, at=at), s.mask(h, w, zoom=zoom, at=at)
    b = view.fit(h, w)
    p = crisp(even(look.lum(a), m if m.max() > .5 else None), u, .5)
    q = crisp(even(look.lum(b)), u, .7)
    tone = lambda v: ramp(v, (0, "#141a22"), (.4, "#5d6468"), (.75, "#c9bfae"), (1, "#f7f1e5"))
    face = tone(np.clip(even(look.lum(a), m if m.max() > .5 else None) ** .92, 0, 1))
    land = mix(tone(q), np.clip(b * 1.05, 0, 1), np.full((h, w), .55, np.float32))
    dark = 1 - smooth(blur(p, 7 * u), .22, .70)                    # the second picture shows where the first left the film dark
    low = smooth(np.linspace(0, 1, h)[:, None], .30, .75)
    show = np.clip(dark * .75 + low * .55, 0, .96)
    spot = head_mask(m, s.spots(h / w, zoom=zoom, at=at)[:1]) if s.faces else np.zeros((h, w), np.float32)
    show = show * (1 - .72 * blur(spot, 26 * u))
    fig = mix(face, screen(face * .32, land), show)
    paper = rgb("#efe8da") * (1 + noise(h, w, 240 * u, seed) * .012)[..., None]
    ghost = mix(paper, screen(np.broadcast_to(rgb("#cfc6b6"), a.shape), land), smooth(np.linspace(0, 1, h)[:, None], .45, 1.1) * np.ones((1, w), np.float32) * .45)
    edge = smooth(blur(m, 1.2 * u), .25, .85)
    out = mix(ghost, fig, edge)
    return np.clip(out + (noise(h, w, 1.5 * u, seed + 1) * .017)[..., None], 0, 1).astype(np.float32)


@style("halfframe", "two small frames side by side on one piece of film", need=2, suits=lambda s: .4 + .2 * (s.person < .3))
def halfframe(shots, h, w, u, seed):
    page = np.zeros((h, w, 3), np.float32) + rgb("#0b0908")
    gap, mx, my = 15 * u, 34 * u, 78 * u
    fw, fh = int((w - 2 * mx - gap) / 2), int(h - 2 * my)
    for i, s in enumerate(shots[:2]):
        p = film(s.fit(fh, fw), u, seed + i, 1.5 if i else .6)
        p = np.clip(p * (1.06 if i else .96), 0, 1)
        if i:
            p = screen(p, leak(fh, fw, seed + 5, 1) * .75)
        rough = draw.box((fh, fw), 0, 0, fw, fh, 9 * u)
        rough = smooth(blur(rough, 2.2 * u) + noise(fh, fw, 5 * u, seed + 3 + i) * .05, .40, .62)
        x, y = int(mx + i * (fw + gap)), int(my)
        page[y:y + fh, x:x + fw] = mix(page[y:y + fh, x:x + fw], p, rough)
    ink = np.zeros((h, w), np.float32)
    for t, x, y in (("14", mx + 40 * u, 32 * u), ("14A", w / 2 + 40 * u, 32 * u), ("PHOTO FORGE 400", w * .32, h - 50 * u), ("15", w - 70 * u, h - 50 * u)):
        ink = np.maximum(ink, place((h, w), draw.line(t, "helvetica bold", 17 * u, 1, .06), x, y))
    page = page + (blur(ink, .8 * u) + blur(ink, 5 * u) * .5)[..., None] * rgb("#ff9a2e") * .85
    return np.clip(page + (noise(h, w, 1.3 * u, seed + 9) * .006)[..., None], 0, 1)


@style("contact", "a contact sheet with the chosen frame marked in red pencil", need=4, suits=lambda s: .4 + .3 * (s.person > .04))
def contact(shots, h, w, u, seed):
    rng = np.random.default_rng(seed)
    page = np.zeros((h, w, 3), np.float32) + rgb("#0a0a0a")
    rows = max(3, round(h / u / 262))
    sh = h / rows
    fw, fh = int(318 * u), int(212 * u * min(1.0, sh / (262 * u)))
    ink, hole, n = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), 0
    cells = []
    order = [i % len(shots) for i in range(rows * 3)]
    order = [order[i] for i in rng.permutation(len(order))]
    for r in range(rows):
        shift, y = rng.uniform(-10, 10) * u, r * sh + (sh - fh) / 2
        for c in range(-1, 28):
            x = shift + c * 41.5 * u
            for yy_ in (y - 21 * u, y + fh + 7 * u):
                hole = np.maximum(hole, 0) if x > w else hole
                x0, y0, x1, y1 = int(x), int(yy_), int(x + 19 * u), int(yy_ + 14 * u)
                if x1 > 0 and x0 < w:
                    cv2.rectangle(hole, (max(0, x0), y0), (min(w - 1, x1), y1), 1.0, -1)
        for c in range(3):
            s = shots[order[n]]
            x = int(shift + 36 * u + c * (fw + 27 * u))
            zoom = float(rng.choice([1.0, 1.25, 1.7]))
            at = (s.at[0] + rng.normal(0, .05), s.at[1] + rng.normal(0, .04))
            v = crisp(even(look.lum(s.fit(fh, fw, zoom=zoom, at=at))), u * .4, .5)
            v = np.clip(v ** rng.uniform(.85, 1.3), 0, 1) * .93 + .03
            x0, x1 = max(0, x), min(w, x + fw)
            page[int(y):int(y) + fh, x0:x1] = np.repeat((v + noise(fh, fw, 1.4 * u, seed + n) * .02)[:, x0 - x:x1 - x, None], 3, 2)
            cells.append((x, y, s))
            ink = np.maximum(ink, place((h, w), draw.line(str(n + 1), "helvetica bold", 10 * u), x + 24 * u, y - 19 * u))
            n += 1
        ink = np.maximum(ink, place((h, w), draw.line("PHOTO FORGE 400", "helvetica bold", 8.5 * u, 1, .05), shift + 560 * u, y + fh + 10 * u))
    page = mix(page, np.broadcast_to(rgb("#e9e9e6"), page.shape), blur(hole, .6 * u) * .93 * (1 - ink))
    page = mix(page, np.broadcast_to(rgb("#f2f2ee"), page.shape), ink * .9)
    x, y, _ = cells[int(rng.integers(3, len(cells) - 3)) if len(cells) > 6 else 0]
    x = float(np.clip(x, 16 * u, w - fw - 16 * u))
    lines = []
    for k in range(2):                                             # the editor's pencil, twice round
        o = (9 + 5 * k) * u
        c = np.float32([(x - o, y - o), (x + fw + o, y - o), (x + fw + o, y + fh + o), (x - o, y + fh + o), (x - o, y - o * 1.6)])
        t = np.linspace(0, 4, 70)
        p = np.stack([np.interp(t, range(5), c[:, 0]), np.interp(t, range(5), c[:, 1])], 1)
        lines.append((p + cv2.resize(rng.normal(0, 3.2 * u, (12, 2)).astype(np.float32), (2, 70), interpolation=cv2.INTER_CUBIC)).astype(np.float32))
    wax = 1 - smooth(noise(h, w, 2.0 * u, seed + 60), .7, 1.6) * .75
    return np.clip(mix(page, np.broadcast_to(rgb("#e0261c"), page.shape), stroke((h, w), lines, u, 7, seed) * wax), 0, 1)


@style("lightbox", "slides in paper mounts, glowing on a light table", need=4, suits=lambda s: .4 + .3 * s.detail)
def lightbox(shots, h, w, u, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-1:1:h * 1j, -1:1:w * 1j].astype(np.float32)
    page = (rgb("#fbfcfa") * (1 - .10 * smooth(np.hypot(xx, yy), .5, 1.5))[..., None]).astype(np.float32)
    rows = 3 if h / w > 1.15 else 2
    side = min(w / 2.24, h / (rows * 1.10))
    n = 0
    for r in range(rows):
        for c in range(2):
            s = shots[n % len(shots)]
            q = int(side * .95)
            tall = s.a.shape[0] > s.a.shape[1]
            iw, ih = (int(q * .56), int(q * .76)) if tall else (int(q * .82), int(q * .55))
            p = np.clip(s.fit(ih, iw), 0, 1)
            y = look.lum(p)[..., None]
            p = np.clip(np.clip(y + (p - y) * 1.22, 0, 1) ** 1.08 * 1.10, 0, 1)
            mount = (rgb("#ece7db") * (.93 + noise(q, q, 2.2 * u, seed + n) * .012 + noise(q, q, 120 * u, seed + n + 9) * .012)[..., None]).astype(np.float32)
            x0, y0 = (q - iw) // 2, (q - ih) // 2
            win = draw.box((q, q), x0, y0, iw, ih, 9 * u)
            mount *= (1 - np.clip(blur(win, 5 * u) - win, 0, 1) * .30)[..., None]
            full = mount.copy()
            full[y0:y0 + ih, x0:x0 + iw] = p
            mount = mix(mount, full, win)
            t = draw.line(f"{s.name.replace('-', ' ')[:16]}", "hand", 17 * u)
            mount = mix(mount, np.broadcast_to(rgb("#2b3a63"), mount.shape), place((q, q), t, q / 2, q - 40 * u if tall else q - (q - ih) / 2 * .55 - 9 * u) * .85)
            t = draw.line(str(n + 1), "helvetica bold", 13 * u)
            mount = mix(mount, np.broadcast_to(rgb("#b3352b"), mount.shape), place((q, q), t, q - 34 * u, 22 * u) * .85)
            cx, cy = w / 2 + (c - .5) * side * 1.06 + rng.normal(0, 5) * u, h / 2 + (r - (rows - 1) / 2) * side * 1.05 + rng.normal(0, 5) * u
            lay(page, mount.astype(np.float32), cx, cy, rng.normal(0, 1.7), u, .42, draw.box((q, q), 0, 0, q, q, 12 * u))
            n += 1
    return np.clip(page, 0, 1)


@style("prism", "shot through a glass prism: ghosts and split colour round a sharp middle", suits=lambda s: 1.8 * s.lamps + .7 * s.dark - .3)
def prism(shots, h, w, u, seed):
    s = shots[0]
    a, m = s.fit(h, w), s.mask(h, w) if s.person > .02 else np.zeros((h, w), np.float32)
    f = (s.spots(h / w) or [[.4, .4, .2, .1]])[0] if s.person > .02 else [.4, .42, .2, .1]
    cx, cy = (f[0] + f[2] / 2) * w, (f[1] + f[3] / 2) * h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    keep = np.clip(blur(m, 7 * u) * 1.3, 0, 1)
    away = smooth(np.hypot((xx - cx) / w, (yy - cy) / w), .16, .50) * (1 - keep)
    ghosts = np.zeros_like(a)
    rng = np.random.default_rng(seed)
    src = np.clip(a - .22, 0, 1) * 1.28 * (1 - .85 * m)[..., None]                               # the figure itself is not doubled
    base = rng.uniform(0, 360)
    for i in range(5):
        t = np.radians(base + i * 72 + rng.uniform(-10, 10))
        far, turn, k = rng.uniform(70, 170) * u, rng.uniform(-9, 9), rng.uniform(.98, 1.10)
        for c in range(3):                                         # each colour is bent a little further
            d = far * (1 + (c - 1) * .13)
            M = cv2.getRotationMatrix2D((cx, cy), turn, k)
            M[:, 2] += (np.cos(t) * d, np.sin(t) * d)
            ghosts[..., c] = np.maximum(ghosts[..., c], cv2.warpAffine(src[..., c], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * rng.uniform(.6, .9))
    out = mix(a, screen(a * .72, ghosts * .85), away)
    bow_ = np.zeros_like(a)                                        # one rainbow flare across a corner
    t = np.radians(rng.uniform(20, 60))
    line = ((xx - w * .5) * np.sin(t) - (yy - h * .5) * np.cos(t)) / w - rng.choice([-.42, .42])
    for c, o in enumerate((-.045, 0, .045)):
        bow_[..., c] = np.exp(-((line - o) / .055) ** 2)
    out = screen(out, bow_ * (.20 * (1 - keep))[..., None] * smooth(blur(noise(h, w, 260 * u, seed + 1), 30 * u), -1.2, 1)[..., None])
    out = out + blur(np.clip(out - .70, 0, 1), 18 * u) * .8
    return np.clip(out + (noise(h, w, 1.4 * u, seed + 2) * .012)[..., None], 0, 1)


# ---------- choosing and running ----------
def choose(shots: list[Shot], names: list[str], seed: int) -> list[tuple[str, list[Shot]]]:
    """A photo for every style: what suits it, some luck, and no photo twice before the others had their turn."""
    rng = np.random.default_rng(seed)
    used, out = {id(s): 0 for s in shots}, []
    for n in names:
        _, _, need, suits = STYLES[n]
        order = sorted(shots, key=lambda s: -(suits(s) + rng.uniform(0, .35) - .55 * used[id(s)]))
        pick = [order[0]]
        rest = order[1:]
        if n == "double":                                          # second picture: a view with much to see and nobody large in it
            rest = sorted(rest, key=lambda s: s.person * 3 + s.dark - s.detail + rng.uniform(0, .3))
        while len(pick) < need:
            pick.append(rest.pop(0) if rest else pick[len(pick) % len(order)])
        if n in ("contact", "lightbox"):
            pick += rest[:6 - need]
        for i, s in enumerate(pick):
            used[id(s)] += 1 if i == 0 else .3
        out.append((n, pick))
    return out


def run(target: str, count: int = 6, names: str | None = None, shape: str = "4:5", width: int = 2160, seed: int | None = None, out: Path | None = None, log=print) -> list[Path]:
    from .make import OUT, one_at_a_time, retire, small
    out = out or OUT / "niche"
    seed = time.time_ns() // 1000 % 100000 if seed is None else seed
    rng = np.random.default_rng(seed)
    p = Path(target).expanduser()
    photos = files(p) if p.is_dir() else [p]
    if not photos:
        raise PhotoError(f"no photos in {p}")
    if names and names != "all":
        todo = [n.strip() for n in names.split(",")]
        for n in todo:
            if n not in STYLES:
                raise PhotoError(f"no niche style called {n}. Ready: {', '.join(STYLES)}")
    else:
        able = [n for n in STYLES if STYLES[n][2] <= max(1, len(photos))]
        todo = [able[i] for i in rng.permutation(len(able))][:len(able) if names == "all" else count]
    if len(photos) > 40:                                           # a big folder: a random handful is enough and stays light
        photos = [photos[i] for i in rng.permutation(len(photos))[:40]]
    rw, rh = (float(v) for v in shape.split(":"))
    made = []
    with one_at_a_time():
        cache = out / "work" / "cache"
        ok = [ready(f, cache) for f in photos]
        shots = [Shot(r, f.stem, s) for r, f, s in zip(ok, photos, see(ok, cache))]
        log(f"  seed {seed} (the same seed gives the same set)")
        for i, (n, pick) in enumerate(choose(shots, todo, seed)):
            t = time.time()
            w, h = width, round(width * rh / rw)
            b = np.clip(STYLES[n][0](pick, h, w, w / 1080, seed + i * 13), 0, 1).astype(np.float32)
            name = f"{n}_{pick[0].name}_{seed}.jpg"
            for q, fn in ((out / name, save), (out / "to-post-1080" / name, small)):
                retire(q)
                fn(b, q)
            made.append(out / name)
            log(f"  {name}  {w} x {h}  {time.time() - t:.0f} s  from {', '.join(s.name for s in pick)}")
    return made
