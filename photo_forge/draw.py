"""Paper, torn edges, type, film stock: everything that is drawn, at any size, from design units."""
from __future__ import annotations

import functools
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .look import _far, noise, smooth
from .pics import ROOT, PhotoError

SYS, SUP = "/System/Library/Fonts/", "/System/Library/Fonts/Supplemental/"
FONTS = {"block": (ROOT / "fonts/bigshoulders-800.woff2", 0), "anton": (ROOT / "fonts/anton.woff2", 0), "inter": (ROOT / "fonts/inter-var.woff2", 0),
         "didot": (SUP + "Didot.ttc", 0), "didot bold": (SUP + "Didot.ttc", 2), "bodoni": (SUP + "Bodoni 72.ttc", 0), "bodoni italic": (SUP + "Bodoni 72.ttc", 1), "bodoni bold": (SUP + "Bodoni 72.ttc", 2),
         "futura": (SUP + "Futura.ttc", 0), "script": (SUP + "Savoye LET.ttc", 0), "hand": (SUP + "Bradley Hand Bold.ttf", 0), "type": (SUP + "AmericanTypewriter.ttc", 0),
         "helvetica": (SYS + "HelveticaNeue.ttc", 0), "helvetica light": (SYS + "HelveticaNeue.ttc", 7), "helvetica bold": (SYS + "HelveticaNeue.ttc", 1), "helvetica medium": (SYS + "HelveticaNeue.ttc", 10), "helvetica black": (SYS + "HelveticaNeue.ttc", 9),
         "luminari": (SUP + "Luminari.ttf", 0), "georgia": (SUP + "Georgia.ttf", 0), "georgia bold": (SUP + "Georgia Bold.ttf", 0), "georgia italic": (SUP + "Georgia Italic.ttf", 0), "impact": (SUP + "Impact.ttf", 0),
         "snell": (SUP + "SnellRoundhand.ttc", 2), "sign": (SUP + "SignPainter.ttc", 1), "times italic": (SUP + "Times New Roman Italic.ttf", 0),
         "old": (SUP + "Hoefler Text.ttc", 0), "old italic": (SUP + "Hoefler Text.ttc", 2), "basker italic": (SUP + "Baskerville.ttc", 5), "mono": (SYS + "Menlo.ttc", 0), "mincho": (SYS + "ヒラギノ明朝 ProN.ttc", 2),
         "heavy": (SYS + "Avenir Next.ttc", 8), "heavy italic": (SYS + "Avenir Next.ttc", 9), "medium italic": (SYS + "Avenir Next.ttc", 6), "avenir": (SYS + "Avenir Next.ttc", 7), "avenir medium": (SYS + "Avenir Next.ttc", 5), "avenir bold": (SYS + "Avenir Next.ttc", 0), "condensed": (SYS + "Avenir Next Condensed.ttc", 8), "din": (SUP + "DIN Condensed Bold.ttf", 0)}


def rgb(c) -> np.ndarray:
    if isinstance(c, str):
        c = c.lstrip("#")
        c = "".join(x * 2 for x in c) if len(c) == 3 else c
        return np.float32([int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.float32(c)


@functools.lru_cache(maxsize=64)
def font(name: str, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    path, i = FONTS.get(name, (name, 0))
    try:
        f = ImageFont.truetype(str(path), size, index=i)
    except OSError as e:
        raise PhotoError(f"font not found: {name}. Ready names: {', '.join(FONTS)}; a path to a font file also works") from e
    if weight:
        try:
            f.set_variation_by_axes([{b"Weight": weight, b"Optical Size": min(32, size)}.get(a["name"], a["default"]) for a in f.get_variation_axes()])
        except OSError:
            pass
    return f


def line(text: str, name: str, cap: float, sx: float = 1.0, track: float = 0.0, fat: float = 0.0, weight: int | None = None) -> np.ndarray:
    """One line of type as a tight alpha mask (0..1). cap: height of the capitals in pixels; sx: width stretch; track: extra space, in cap heights; fat: extra stroke, in cap heights."""
    ref = font(name, 400, weight)
    b = ref.getbbox("H")
    big = max(cap, 60)                                             # small type is drawn larger and shrunk: smoother edges
    big = big * 2 if big < 700 else big
    size = max(8, round(400 * big / (b[3] - b[1])))
    f = font(name, size, weight)
    st = max(0, round(fat * big))
    asc, desc = f.getmetrics()
    xs, x = [], 0.0
    for i, ch in enumerate(text):
        xs.append(x)
        x += f.getlength(text[i:i + 2]) - (f.getlength(text[i + 1]) if i + 1 < len(text) else 0) + track * big
    pad = int(big * .5) + st
    im = Image.new("L", (int(x - track * big) + 2 * pad, asc + desc + 2 * pad), 0)
    d = ImageDraw.Draw(im)
    if track or st:
        for ch, cx in zip(text, xs):
            d.text((pad + cx, pad), ch, font=f, fill=255, stroke_width=st)
    else:
        d.text((pad, pad), text, font=f, fill=255)
    a = np.asarray(im)
    base = pad + asc
    k = cap / big
    w, h = max(1, round(a.shape[1] * k * sx)), max(1, round(a.shape[0] * k))
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC).astype(np.float32) / 255
    cols = np.where(a.max(0) > .02)[0]
    if not len(cols):
        return np.zeros((max(1, round(cap)), 1), np.float32)
    top = round((base - big - st) * k)
    a = a[:, cols[0]:cols[-1] + 1]
    rows = np.where(a.max(1) > .02)[0]
    y0 = min(top, rows[0])
    return a[max(0, y0):rows[-1] + 1]


def para(text: str, name: str, cap: float, width: float, lead: float, weight: int | None = None, justify: bool = True) -> np.ndarray:
    """A small justified text block, `width` pixels wide. | starts a new paragraph."""
    ss = 3
    ref = font(name, 400, weight)
    b = ref.getbbox("H")
    f = font(name, max(6, round(400 * cap * ss / (b[3] - b[1]))), weight)
    W, rows = width * ss, []
    for part in text.split("|"):
        cur, words = [], part.split()
        for w in words:
            if cur and f.getlength(" ".join(cur + [w])) > W:
                rows.append((cur, True))
                cur = []
            cur.append(w)
        rows += [(cur, False), ([], False)]
    rows.pop()
    asc, desc = f.getmetrics()
    H = int(sum(lead * ss * (1 if r else .62) for r, _ in rows) + asc)
    im = Image.new("L", (int(W) + 4, H), 0)
    d, y = ImageDraw.Draw(im), 0.0
    for r, full in rows:
        if not r:
            y += lead * ss * .62
            continue
        gap = (W - sum(f.getlength(w) for w in r)) / (len(r) - 1) if full and justify and len(r) > 1 else f.getlength(" ")
        x = 0.0
        for w in r:
            d.text((x, y), w, font=f, fill=255)
            x += f.getlength(w) + gap
        y += lead * ss
    a = np.asarray(im)
    return cv2.resize(a, (round(a.shape[1] / ss), round(a.shape[0] / ss)), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def worn(a: np.ndarray, px: float, k: float, seed: int) -> np.ndarray:
    """Ink that did not take everywhere: tiny gaps and slightly rough edges."""
    h, w = a.shape[:2]
    n = noise(h, w, 2.2 * px, seed) * .6 + noise(h, w, 7 * px, seed + 1) * .5
    return a * (1 - k * smooth(n, .55, 1.0))


# ---------- paper ----------
def speckle(h: int, w: int, px: float, seed: int) -> np.ndarray:
    """Fine fibres and flecks, about -1..1."""
    return noise(h, w, 1.4 * px, seed) * .5 + noise(h, w, 4 * px, seed + 1) * .35 + noise(h, w, 26 * px, seed + 2) * .14


def crumple(h: int, w: int, px: float, seed: int = 3) -> np.ndarray:
    """Light on a sheet that was crushed and flattened again, about -1..1."""
    q = max(1, int(2 * px))
    hh, ww = h // q + 2, w // q + 2
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:hh, :ww].astype(np.float32) * (q / px)
    out = np.zeros((hh, ww), np.float32)
    for cell, amp in ((330, 1.0), (150, .75), (70, .32)):
        H = np.full((hh, ww), -1e9, np.float32)
        L = np.zeros((hh, ww), np.float32)
        warp = noise(hh, ww, 90 * px / q, seed + cell) * cell * .10
        for _ in range(int((h / px + 200) * (w / px + 200) / cell ** 2 * 1.5) + 4):   # many tilted planes: the highest one shows, their borders are the creases
            cx, cy = rng.uniform(-100, w / px + 100), rng.uniform(-100, h / px + 100)
            gx, gy = rng.normal(0, .5, 2)
            p = gx * (x - cx) + gy * (y - cy) - ((x + warp - cx) ** 2 + (y - warp - cy) ** 2) / (cell * 1.3) + rng.uniform(0, cell * .3)
            up = p > H
            H[up] = p[up]
            L[up] = gx * .8 + gy * .6
        out += amp * cv2.GaussianBlur(L, (0, 0), max(.8, cell * .035 * px / q))
    out = cv2.resize(out, (w + 2 * q, h + 2 * q), interpolation=cv2.INTER_CUBIC)[:h, :w]
    return out / (out.std() * 2 + 1e-6)


def _ragged(p: np.ndarray, q: np.ndarray, rng, rough: float) -> np.ndarray:
    """A torn line from p to q, in design units."""
    L = float(np.hypot(*(q - p)))
    n = max(2, int(L / 1.1))
    t = np.linspace(0, 1, n)
    off = np.zeros(n)
    for wave, amp in ((260, 5.5), (110, 4.2), (48, 2.6), (19, 1.5), (8, .8), (3.4, .45)):
        k = max(2, int(L / wave) + 2)
        off += np.interp(t * (k - 1), np.arange(k), rng.normal(0, amp, k)) if wave < 10 else cv2.resize(rng.normal(0, amp, (1, k)).astype(np.float32), (n, 1), interpolation=cv2.INTER_CUBIC)[0]
    off *= rough * np.minimum(1, np.minimum(t, 1 - t) * L / 14)
    nrm = np.array([-(q - p)[1], (q - p)[0]]) / (L + 1e-6)
    return p + (q - p) * t[:, None] + nrm * off[:, None]


def torn(points: list, tear: list[bool], size: tuple[int, int], px: float, lip: float, seed: int, rough: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(paper, print) masks of a hand-torn sheet. points: corners in design units; tear[i]: is the side i -> i+1 torn. The white lip between the masks is `lip` wide on average."""
    h, w = size
    rng = np.random.default_rng(seed)
    P = [np.asarray(p, float) for p in points]
    out = []
    for i, p in enumerate(P):
        q = P[(i + 1) % len(P)]
        out.append(_ragged(p, q, rng, rough)[:-1] if tear[i] else p[None])
    pts = np.concatenate(out)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(pts * px * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    paper = m.astype(np.float32) / 255
    if not lip:                                                    # a cut-out: the torn line itself is the edge
        paper = cv2.GaussianBlur(paper, (0, 0), max(.5, .22 * px))
        return paper, paper
    d = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5) / px
    # straight sides have no lip: distance to torn sides only
    cutside = np.zeros((h, w), np.uint8)
    for i, p in enumerate(P):
        if tear[i]:
            seg = out[i]
            cv2.polylines(cutside, [np.round(np.r_[seg, P[(i + 1) % len(P)][None]] * px * 16).astype(np.int32)], False, 255, max(1, round(px)), cv2.LINE_8, 4)
    near = cv2.distanceTransform(255 - cutside, cv2.DIST_L2, 5) / px if cutside.any() else np.full((h, w), 1e3, np.float32)
    wide = lip * np.clip(1 + .75 * noise(h, w, 95 * px, seed + 3) + .45 * noise(h, w, 30 * px, seed + 4), .12, 2.4) + noise(h, w, 5 * px, seed + 5) * .9 + noise(h, w, 2 * px, seed + 6) * .5
    ink = np.clip((near - wide) * px * .8 + .5, 0, 1) * np.clip(d * px, 0, 1)
    return paper, ink


def lip_shade(paper: np.ndarray, px: float, seed: int) -> np.ndarray:
    """The rough white core of torn paper."""
    h, w = paper.shape
    n = noise(h, w, 2.4 * px, seed) * .030 + noise(h, w, 9 * px, seed + 1) * .028
    d = cv2.GaussianBlur(paper, (0, 0), 3.2 * px)
    light = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3) + cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    return np.clip(.945 + n + light * .9 * px, .70, 1)[..., None] * np.float32([1, .995, .985])


def scallop(h: int, w: int, px: float, r: float) -> np.ndarray:
    """A stamp-like frame edge made of small bumps."""
    ss = 2
    m = Image.new("L", (w * ss, h * ss), 0)
    d = ImageDraw.Draw(m)
    R = r * px * ss
    d.rectangle([R, R, w * ss - R, h * ss - R], fill=255)
    dot = lambda x, y: d.ellipse([x - R, y - R, x + R, y + R], fill=255)
    for along, other, flip in ((w * ss, h * ss, False), (h * ss, w * ss, True)):
        n = max(3, round((along - 2 * R) / (1.7 * R)))
        for i in range(n + 1):
            c = R + (along - 2 * R) * i / n
            for e in (R, other - R):
                dot(e, c) if flip else dot(c, e)
    return cv2.resize(np.asarray(m), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def curve(points: list, size: tuple[int, int], px: float, width: float) -> np.ndarray:
    """A brush line through the points (Catmull-Rom), round ends."""
    P = np.asarray(points, float)
    P = np.r_[2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]]
    t = np.linspace(0, 1, 40)[:, None]
    pts = np.concatenate([.5 * (2 * P[i] + (P[i + 1] - P[i - 1]) * t + (2 * P[i - 1] - 5 * P[i] + 4 * P[i + 1] - P[i + 2]) * t ** 2 + (3 * P[i] - P[i - 1] - 3 * P[i + 1] + P[i + 2]) * t ** 3) for i in range(1, len(P) - 2)])
    m = np.zeros(size, np.uint8)
    cv2.polylines(m, [np.round(pts * px * 16).astype(np.int32)], False, 255, max(1, round(width * px)), cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255


def box(size: tuple[int, int], x: float, y: float, w: float, h: float, r: float = 0) -> np.ndarray:
    """Rounded box with soft one-pixel edges, everything in pixels."""
    H, W = size
    yy, xx = np.ogrid[:H, :W]
    dx, dy = np.abs(xx + .5 - x - w / 2) - w / 2 + r, np.abs(yy + .5 - y - h / 2) - h / 2 + r
    d = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r
    return np.clip(.5 - d, 0, 1).astype(np.float32)


def glow(m: np.ndarray, s: float) -> np.ndarray:
    return np.maximum(_far(m, s), 0)
