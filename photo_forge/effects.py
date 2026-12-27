"""Retro screen and print effects, all worked out here from the photo itself: no online service, no image model.

Every effect gets the photo, a soft mask of its subject, the faces, and u = pixels per design unit (1080 across)."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from . import cut, draw, look
from .draw import rgb
from .pics import PhotoError, files, focus, load, ready, save, see

FX = {}
smooth = look.smooth


def effect(name: str, about: str):
    def add(fn):
        FX[name] = (fn, about)
        return fn
    return add


# ---------- small tools ----------
def noise(h: int, w: int, size: float, seed: int) -> np.ndarray:
    """Random field with a spread of 1, so a threshold of 2 leaves about one spot in forty."""
    return look.noise(h, w, size, seed) * 2


def blur(a: np.ndarray, s: float) -> np.ndarray:
    return look._far(a, s) if s > 6 else cv2.GaussianBlur(a, (0, 0), max(.3, s))


def even(y: np.ndarray, m: np.ndarray | None = None) -> np.ndarray:
    """Brightness stretched to the full range, judged on the masked part."""
    v = y[m > .5] if m is not None and (m > .5).sum() > 500 else y
    lo, hi = np.percentile(v[::7], (2, 98))
    return np.clip((y - lo) / max(hi - lo, .08), 0, 1)


def crisp(y: np.ndarray, u: float, k: float = .8) -> np.ndarray:
    """More local contrast, so shapes survive in two or three tones."""
    return np.clip(y + (y - blur(y, 22 * u)) * k, 0, 1)


def ramp(v: np.ndarray, *stops) -> np.ndarray:
    """Brightness -> colour. stops: (position, colour), rising."""
    x, c = [s[0] for s in stops], np.float32([rgb(s[1]) for s in stops])
    return np.dstack([np.interp(v, x, c[:, i]).astype(np.float32) for i in range(3)])


def mix(a, b, t):
    t = t[..., None] if np.ndim(t) == 2 else t
    return a * (1 - t) + b * t


def bow(a: np.ndarray, k: float, fill=0.0) -> np.ndarray:
    """The curve of an old picture tube, black outside."""
    h, w = a.shape[:2]
    yy, xx = np.mgrid[-1:1:h * 1j, -1:1:w * 1j].astype(np.float32)
    X, Y = xx * (1 + k * yy * yy), yy * (1 + k * .6 * xx * xx)
    out = cv2.remap(a, (X + 1) * (w - 1) / 2, (Y + 1) * (h - 1) / 2, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(fill,) * 3)
    return np.clip(out, 0, 1)


def face_mask(shape, faces, grow: float = 1.25) -> np.ndarray:
    h, w = shape
    m = np.zeros((h, w), np.float32)
    soft = max([2, w / 120] + [f[2] * w * .10 for f in faces])
    for x, y, fw, fh in faces:
        cv2.ellipse(m, (int((x + fw / 2) * w), int((y + fh / 2) * h)), (int(fw * w / 2 * grow), int(fh * h / 2 * grow)), 0, 0, 360, 1, -1)
        cv2.ellipse(m, (int((x + fw / 2) * w), int((y + fh * .18) * h)), (int(fw * w / 2 * grow * 1.05), int(fh * h / 2 * grow * 1.05)), 0, 180, 360, 1, -1)
    return blur(m, soft) if len(faces) else m


def lit(y: np.ndarray, m: np.ndarray, face: np.ndarray, u: float) -> np.ndarray:
    """Dark clothes turn bright, as on a solarised print; the face keeps its own light and shade."""
    v = crisp(even(y, m), u)
    body = (m > .5) & (face < .3)
    turn = 1.0 if body.any() and np.median(v[body]) < .5 else 0.0
    neg = 1 - v if turn else v
    return mix(neg[..., None], v[..., None], np.clip(face, 0, 1))[..., 0]


def head_mask(m: np.ndarray, faces) -> np.ndarray:
    """Face, hair and hat: the figure from the chin up, so a hat is never half turned to white."""
    h, w = m.shape
    out = np.zeros((h, w), np.float32)
    for x, y, fw, fh in faces:
        cx, rx, chin = (x + fw / 2) * w, fw * w * 2.3, int((y + fh * 1.02) * h)
        cv2.rectangle(out, (int(cx - rx), max(0, int((y - fh * 1.1) * h))), (int(cx + rx), chin), 1, -1)
    return blur(out, max(1.5, faces[0][2] * w * .035)) if len(faces) else out


BAYER = np.float32([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32


# ---------- the effects ----------
@effect("thermal", "heat camera: magenta body on pale green, sparkling noise")
def thermal(a, m, faces, u, seed):
    h, w = m.shape
    v = crisp(even(look.lum(a), m), u, .6)
    near = np.clip(blur(m, 34 * u) * 1.5, 0, 1)
    wide = np.clip(blur(m, 90 * u) * 1.3, 0, 1) * np.clip(.5 + .6 * noise(h, w, 120 * u, seed), 0, 1)
    ground = even(look.lum(blur(a, 14 * u)))
    back = np.clip(1.02 - .38 * near - .30 * wide - .24 * smooth(.42 - ground, 0, .4), 0, 1)
    body = np.clip(v ** 1.15 * 1.02, 0, 1)
    t = back * (1 - m) + body * m
    t = t + noise(h, w, 1.1 * u, seed + 1) * .035 + np.sin(np.arange(h) * 2 * np.pi / (5.2 * u))[:, None] * .018
    out = ramp(t, (0, "#2a0a22"), (.22, "#5c0f45"), (.45, "#c81a86"), (.60, "#ee4fae"), (.74, "#f5b6b4"), (.88, "#d2ffb4"), (1, "#c4ffac"))
    spark = smooth(noise(h, w, 1.5 * u, seed + 2), 1.75, 2.3) * m * (1 - smooth(v, .45, .7))
    return mix(out, rgb("#f7a6c4"), spark * .85)


GLYPHS = {}


def _glyph(ch: str, kind: int) -> np.ndarray:
    """One 14 x 20 cell. kind: 0 plain, 1 outlined, 2 filled with a dark letter."""
    k = (ch, kind)
    if k not in GLYPHS:
        q = np.zeros((20, 14), np.float32)
        if ch == "#":
            q[1:19, 1:13] = 1
        elif ch != " ":
            f = draw.font("/System/Library/Fonts/Menlo.ttc", 15)
            from PIL import Image, ImageDraw
            im = Image.new("L", (14, 20))
            ImageDraw.Draw(im).text((7, 10), ch, font=f, fill=255, anchor="mm")
            q = (np.asarray(im, np.float32) > 105).astype(np.float32)
        if kind == 1:
            q[1, 1:13] = q[18, 1:13] = 1
            q[1:19, 1] = q[1:19, 12] = 1
        elif kind == 2:
            z = np.zeros_like(q)
            z[1:19, 1:13] = 1
            q = z * (1 - q)
        GLYPHS[k] = q
    return GLYPHS[k]


@effect("glyph", "blue terminal: you, written in digits and blocks")
def glyph(a, m, faces, u, seed):
    h, w = m.shape
    rng = np.random.default_rng(seed)
    n = 46
    m_rows = round(h / w * n * 14 / 20)
    small = lambda v: cv2.resize(v, (n, m_rows), interpolation=cv2.INTER_AREA)
    v, on = small(crisp(even(look.lum(a), m), u, 1.0)), small(m)
    if (on > .5).sum() > 40:                                       # every kind of sign gets its share, also in a dark jacket
        s_ = np.sort(v[on > .5])
        v = v * .35 + np.interp(v, s_, np.linspace(0, 1, len(s_))) * .65
    out, tone = np.zeros((m_rows * 20, n * 14), np.float32), np.zeros((m_rows * 20, n * 14), np.int8)
    for r in range(m_rows):
        for c in range(n):
            if on[r, c] < .38:
                continue
            left, right = c == 0 or on[r, c - 1] < .38, c == n - 1 or on[r, c + 1] < .38
            q, k = v[r, c] + rng.normal(0, .035), 0
            if left or right:
                ch = "{" if left else "}"
                if q > .78:
                    ch = "#"
            elif q < .13:
                ch = " " if rng.random() < .55 else "."
            elif q < .34:
                ch = str(rng.choice(list("0011723")))
            elif q < .52:
                ch = str(rng.choice(list("0123456789%?")))
            elif q < .66:
                ch, k = str(rng.choice(list("0123789%"))), 1
            elif q < .80:
                ch, k = "%", 2 if rng.random() < .6 else 1
            else:
                ch = "#"
            g = _glyph(ch, k)
            if rng.random() < .022:                                # a broken cell
                g = np.roll(g, rng.integers(-5, 6), 1) * (rng.random((20, 1)) > .4)
                tone[r * 20:r * 20 + 20, c * 14:c * 14 + 14] = rng.integers(1, 3)
            out[r * 20:r * 20 + 20, c * 14:c * 14 + 14] = g
    big = lambda q: cv2.resize(q, (w, h), interpolation=cv2.INTER_NEAREST)
    ink = blur(big(out), .5 * u)
    t = big(tone.astype(np.uint8))[..., None]
    col = np.where(t == 1, rgb("#c23bff"), np.where(t == 2, rgb("#3fd8ff"), rgb("#f4f6ff")))
    pitch = max(3, 3.9 * u)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mesh = 1 - .20 * (smooth(np.cos(yy * 2 * np.pi / pitch), .3, 1) + smooth(np.cos(xx * 2 * np.pi / pitch), .3, 1))
    base = rgb("#0a08ee") * (.94 + .06 * np.cos(yy * 2 * np.pi / (2 * pitch)))[..., None]
    b = np.clip(mix(base, col * mesh[..., None], ink) + blur(ink, 5 * u)[..., None] * rgb("#3a40ff") * .22, 0, 1)
    return bow(b, .035)


@effect("liquid", "dark LED wall: a glowing outline that drips")
def liquid(a, m, faces, u, seed):
    h, w = m.shape
    rng = np.random.default_rng(seed)
    n = 150                                                        # lamps across
    r_ = round(h / w * n)
    q = cv2.resize(m, (n * 2, r_ * 2), interpolation=cv2.INTER_AREA)
    d = cv2.distanceTransform((q < .5).astype(np.uint8), cv2.DIST_L2, 5)
    rim = np.exp(-(d / 3.4) ** 2) * (q < .5)
    under = np.clip(np.r_[np.zeros_like(q[:3]), q[:-3]] - q, 0, 1) * (q < .5)         # only what hangs below the figure can drip
    keep = np.interp(np.arange(n * 2), np.arange(0, n * 2 + 6, 3), np.where(rng.random(n * 2 // 3 + 2) < .55, rng.uniform(.978, .994, n * 2 // 3 + 2), rng.uniform(.6, .9, n * 2 // 3 + 2)))
    run, row = np.zeros_like(q), np.zeros(n * 2, np.float32)
    for i in range(r_ * 2):
        row = np.maximum(row * keep, under[i])
        row = row * (q[i] < .6)
        run[i] = row
    e = np.clip(np.maximum(rim, run * .95), 0, 1).astype(np.float32)
    halo = cv2.GaussianBlur(e, (0, 0), 5)
    c = e[..., None] ** 1.6 * rgb("#dfe6ff") * 1.05 + e[..., None] * rgb("#3a2cff") * .55 + halo[..., None] * rgb("#2414ff") * .60
    s = cv2.resize(a, (n * 2, r_ * 2), interpolation=cv2.INTER_AREA)
    v = even(look.lum(s), q)[..., None]
    skin = np.clip(s / np.maximum(look.lum(s)[..., None], .05), 0, 2.2) * v ** 1.7 * .42 * np.float32([1.25, .85, .75])
    c = c * (1 - q[..., None]) + skin * q[..., None] + .012 * rgb("#5060ff")
    c = cv2.resize(c, (n, r_), interpolation=cv2.INTER_AREA)
    big = cv2.resize(c, (w, h), interpolation=cv2.INTER_NEAREST)
    fx, fy = np.arange(w) * n / w % 1, np.arange(h) * r_ / h % 1
    band = np.stack([np.exp(-((fx - p) / .15) ** 2) for p in (.18, .5, .82)], 1).astype(np.float32)[None]
    rows = (smooth(fy, .02, .16) * (1 - smooth(fy, .80, .96))).astype(np.float32)[:, None, None]
    out = big * band * rows * 1.75 + big * .16
    return np.clip(out * 1.25 + blur(out, 9 * u) * .9 + blur(out, 34 * u) * .45, 0, 1)


def _plan(h: int, w: int, u: float, seed: int) -> np.ndarray:
    """An invented floor plan in thin ink lines, 1 = ink."""
    m, rng = np.zeros((h, w), np.uint8), np.random.default_rng(seed)
    t = max(1, round(1.3 * u))
    L = lambda x0, y0, x1, y1, k=1: cv2.line(m, (int(x0), int(y0)), (int(x1), int(y1)), 255, t * k, cv2.LINE_AA)
    xs, ys = np.cumsum(rng.uniform(70, 150, 40)) * u, np.cumsum(rng.uniform(80, 170, 60)) * u
    for x in xs[xs < w]:
        for y0, y1 in zip(ys[:-1], ys[1:]):
            if y0 < h and rng.random() < .62:
                L(x, y0, x, y1 - rng.choice([0, 34]) * u, 2), L(x + 6 * u, y0, x + 6 * u, y1)
    for y in ys[ys < h]:
        for x0, x1 in zip(xs[:-1], xs[1:]):
            if x0 < w and rng.random() < .62:
                L(x0, y, x1, y, 2), L(x0, y + 6 * u, x1, y + 6 * u)
            if x0 < w and rng.random() < .22:
                cv2.ellipse(m, (int(x0), int(y)), (int(36 * u),) * 2, 0, 0, 90, 255, t, cv2.LINE_AA)
            if x0 < w and rng.random() < .16:
                cx, cy = int(x0 + 30 * u), int(y + 40 * u)
                cv2.circle(m, (cx, cy), int(14 * u), 255, t, cv2.LINE_AA)
                cv2.putText(m, str(rng.choice(list("NSFRB"))), (int(cx - 7 * u), int(cy + 7 * u)), cv2.FONT_HERSHEY_SIMPLEX, .62 * u, 255, t, cv2.LINE_AA)
    for x in xs[xs < w][::2]:
        for y in np.arange(0, h, 26 * u):
            L(x + 40 * u, y, x + 40 * u, y + 15 * u)
    return m.astype(np.float32) / 255


@effect("xerox", "photocopied collage: hard black and white, taped papers, folds")
def xerox(a, m, faces, u, seed):
    h, w = m.shape
    rng, H = np.random.default_rng(seed), h / u
    v = crisp(even(look.lum(a), m), u, .9)
    v = smooth(v, .10, .80)
    g = even(look.lum(blur(a, 3 * u)))
    sheet = np.clip(.86 + .14 * g + noise(h, w, 60 * u, seed) * .03, 0, 1)
    sheet = sheet * (1 - np.clip(blur(m, 26 * u) - m, 0, 1) * .35)
    ink = _plan(h, w, u, seed)
    where = np.clip(smooth(np.linspace(1, -1.1, w)[None] + noise(h, w, 90 * u, seed + 3) * .22, .12, .16) + smooth(np.linspace(-1.9, 1, w)[None] + np.linspace(-.5, .7, h)[:, None], .72, .76), 0, 1)
    sheet = sheet * (1 - ink * where * .88)
    y = sheet * (1 - m) + v * m
    warm = np.zeros((h, w), np.float32)

    def strip(pts, tear, say=None, shade=.70):
        nonlocal y, warm
        full = [(px_, py_) for px_, py_ in pts]
        q, _ = draw.torn(full, tear, (h, w), u, 0, seed + len(full) + int(pts[0][0]), 1.0)
        tone = np.clip(shade + noise(h, w, 16 * u, seed + 9) * .022 + noise(h, w, 1.2 * u, seed + 8) * .02, 0, 1)
        if say is not None:
            tone = tone * (1 - say)
        sh = np.clip(blur(q, 6 * u) - q, 0, 1) * .55
        y = (y * (1 - sh)) * (1 - q) + tone * q
        warm = warm * (1 - q) + q * .9
    keep = face_mask((h, w), faces, 1.5) > .2                      # papers never cover a face
    fx0, fx1 = (np.where(keep.any(0))[0][[0, -1]] / u if keep.any() else (420, 660))
    x = min(170.0, fx0 - 215)
    if x > -60:
        strip([(x, -20), (x + 118, -20), (x + 176, H * .30), (x + 214, H * .54), (x + 158, H * .55), (x + 96, H * .28)], [False, True, True, False, True, True], ink * .8)
    strip([(120, H * .64), (196, H * .655), (300, H + 20), (214, H + 20)], [False, True, False, True], ink * .8, .74)
    bx = max(770.0, fx1 + 40)
    if bx < 960:                                                   # a printed bar code
        bars = np.zeros((h, w), np.float32)
        yy = H * .04
        while yy < H * .33:
            t = rng.choice([2.0, 3.5, 5.0, 7.5])
            bars[int(yy * u):int((yy + t) * u), int((bx + 30) * u):int((bx + 86) * u)] = 1
            yy += t + rng.choice([2.5, 4, 6])
        num = np.rot90(draw.line("".join(rng.choice(list("0123456789"), 12)), "type", 15 * u, 1.0))
        X, Y = int((bx + 95) * u), int(H * .10 * u)
        t = bars[Y:Y + num.shape[0], X:X + num.shape[1]]
        t[:] = np.maximum(t, num[:t.shape[0], :t.shape[1]])
        M = cv2.getRotationMatrix2D(((bx + 60) * u, H * .18 * u), -4, 1)
        strip([(bx + 12, -20), (bx + 142, -20), (bx + 108, H * .40), (bx - 18, H * .385)], [False, True, True, True], cv2.warpAffine(bars, M, (w, h)) * .94, .80)
    page = np.zeros((h, w), np.float32)                            # a typed page, dummy words
    words = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore et dolore magna".split()
    for i in range(12):
        q = draw.line(" ".join(rng.choice(words, 4)), "type", 11 * u, 1.0)
        X, Y = int((812 + rng.uniform(-4, 4)) * u), int((H * .715 + i * 27) * u)
        t = page[Y:Y + q.shape[0], X:X + q.shape[1]]
        t[:] = np.maximum(t, q[:t.shape[0], :t.shape[1]])
    strip([(808, H * .70), (985, H * .69), (1000, H * .90), (820, H * .915)], [True, True, True, True], page * .85, .82)
    for pos, across in ((H * .505, True), (H * .245, True), (612, False)):                        # folds: the toner has cracked off
        n = noise(h, w, 2.2 * u, seed + int(pos)) + noise(h, w, 30 * u, seed + 1 + int(pos)) * .9
        d = np.abs((np.arange(h)[:, None] if across else np.arange(w)[None]) / u - pos - noise(h, w, 120 * u, seed + 2) * 1.5)
        y = np.maximum(y, np.exp(-(d / 1.5) ** 2) * smooth(n, .1, .9) * .95 + np.exp(-(d / 9) ** 2) * smooth(n, 1.5, 2.3) * .8)
    y = y + noise(h, w, .9 * u, seed + 5) * (.03 + .10 * y * (1 - y) * 4 * .6)
    y = np.clip(y * (1 - .85 * smooth(noise(h, w, 1.4 * u, seed + 6), 2.7, 3.2)), 0, 1)
    out = ramp(y, (0, "#120d0a"), (.5, "#8d8178"), (.9, "#f3ebe2"), (1, "#fdf8f1"))
    return mix(out, out * rgb("#e9d9c6"), warm)


@effect("stipple", "two-ink print: navy and teal on cream, ochre glow and specks")
def stipple(a, m, faces, u, seed):
    h, w = m.shape
    y = look.lum(a)
    v = crisp(even(y), u, .7)
    if .02 < m.mean() < .7 and np.median(v[m < .5]) < .5:          # a night scene: the place goes paper-light so the figure stands out
        v = np.clip(.50 + .55 * v, 0, 1)
    v = np.where(m > .5, crisp(even(y, m), u, .7) * .62, v)
    v = v + noise(h, w, 1.3 * u, seed) * .05
    dark = 1 - smooth(v, .54, .60)
    hatch = np.sin(np.arange(h)[:, None] * 2 * np.pi / (3.6 * u)) * .07 + noise(h, w, 1.7 * u, seed + 1) * .10
    teal = smooth(v + hatch, .30, .36)
    ink = mix(np.broadcast_to(rgb("#0a1550"), a.shape), rgb("#469aa6"), teal)
    halo = np.clip(blur(dark, 15 * u) * 1.25, 0, 1) * .75 + np.clip(blur(dark, 40 * u), 0, 1) * .28
    paper = mix(np.broadcast_to(rgb("#fff3d6"), a.shape), rgb("#b98612"), np.clip(halo, 0, 1) * (.88 + .12 * np.clip(noise(h, w, 3 * u, seed + 2), -1, 1)))
    speck = np.maximum(smooth(noise(h, w, 2.1 * u, seed + 3), 2.35, 2.6), smooth(noise(h, w, 4.0 * u, seed + 4), 2.6, 2.8))
    paper = mix(paper, rgb("#a98a24"), speck * .9)
    out = mix(paper, ink, dark)
    flake = smooth(noise(h, w, 1.6 * u, seed + 5), 2.5, 2.8) * dark
    return mix(out, rgb("#e8d9ae"), flake * .5)


@effect("posterize", "screen print: you in pure black and white on a flat blue fade")
def posterize(a, m, faces, u, seed):
    h, w = m.shape
    v = crisp(even(look.lum(blur(a, .9 * u)), m), u, 1.0) + noise(h, w, 1.1 * u, seed) * .035
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    back = ramp(np.broadcast_to(t, (h, w)), (0, "#22345f"), (.5, "#2c4470"), (.62, "#475c82"), (1, "#74839a"))
    back = back * (1 + noise(h, w, 9 * u, seed + 1)[..., None] * .012)
    scene = even(look.lum(blur(a, 5 * u)))
    back = back * (1 - .30 * (1 - smooth(scene, .28, .32)) - .20 * (1 - smooth(scene, .52, .56)))[..., None]          # the place stays readable in two darker blues
    hsv = cv2.cvtColor(np.clip(blur(a, 2 * u), 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    on = smooth(v, .47, .51)
    fig = np.repeat(on[..., None], 3, 2) * rgb("#fdfdfb") + (1 - on[..., None]) * rgb("#050507")
    for hue, width, c in ((0, 13, "#b3202e"), (50, 12, "#e8c738"), (215, 26, "#2f6fd6"), (140, 34, "#2f9a5a")):       # strong colours stay, as one flat ink each
        d = np.abs((hsv[..., 0] - hue + 180) % 360 - 180)
        k = (1 - smooth(d, width * .8, width)) * smooth(hsv[..., 1], .58, .64) * smooth(v, .22, .27) * (1 - face_mask((h, w), faces, 1.6))
        fig = mix(fig, rgb(c), k)
    return mix(back, fig, smooth(m, .35, .65))


@effect("raster", "glowing cyan lines that follow the shapes")
def raster(a, m, faces, u, seed):
    h, w = m.shape
    y = look.lum(a)
    v = crisp(even(y), u, 1.2)
    if .02 < m.mean() < .8:
        v = np.where(m > .5, crisp(even(y, m), u, 1.0), v * .75)
    tall = blur(v, 7 * u) * .7 + blur(v, 24 * u) * .6
    pitch = 8.6 * u
    phase = (np.arange(h)[:, None] + tall * 46 * u) / pitch
    d = np.abs(phase - np.round(phase))
    form = np.clip(blur(np.abs(v - blur(v, 16 * u)), 22 * u) * 9, 0, 1)             # an empty sky stays dark, shapes light up
    bright = smooth(blur(v, 1.2 * u), .20, .85) * (.10 + .90 * form)
    if .02 < m.mean() < .8:                                        # the outline of the figure always shows
        rim = np.clip(blur(m, 4 * u) * (1 - blur(m, 4 * u)) * 4, 0, 1)
        bright = np.clip(np.maximum(bright * (1 + .5 * m), rim * .8), 0, 1)
    wide = .10 + .17 * bright
    line = np.exp(-(d / wide) ** 2) * bright * smooth(bright + noise(h, w, 3.0 * u, seed) * .16, .10, .28)
    out = line[..., None] * rgb("#46f2ee") + (line ** 3)[..., None] * rgb("#b8fffb") * .5
    out = out + blur(line.astype(np.float32), 4 * u)[..., None] * rgb("#1fd6da") * .55 + blur(line.astype(np.float32), 22 * u)[..., None] * rgb("#0f7fa0") * .5
    return np.clip(out + rgb("#02030f"), 0, 1)


@effect("phosphor", "you glowing on an old monitor in a dark room")
def phosphor(a, m, faces, u, seed):
    h, w = m.shape
    rng = np.random.default_rng(seed)
    y, face = look.lum(a), head_mask(m, faces)
    v = lit(y, m, face, u)
    v = v * (.96 - .34 * face)
    room = even(blur(y, 4 * u)) * .16
    d = cv2.distanceTransform((m > .5).astype(np.uint8), cv2.DIST_L2, 5) / u
    rim = np.exp(-(d / 9) ** 2) * (m > .5)
    t = room * (1 - m) + (v * .86 + .05) * m
    t = np.maximum(t, rim * .98 * (1 - .5 * face))
    t = t + smooth(noise(h, w, 2.4 * u, seed), 1.7, 2.2) * face * m * .5
    pitch = 5.0 * u
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dots = .60 + .40 * smooth(np.cos(yy * 2 * np.pi / pitch), -.6, .6) * smooth(np.cos(xx * 2 * np.pi / pitch), -.7, .5)
    s = ramp(np.clip(t, 0, 1), (0, "#01090d"), (.25, "#06404a"), (.55, "#18b4c6"), (.8, "#9ff4fb"), (1, "#f2ffff")) * (dots * .72 + .28 * smooth(t, .7, 1))[..., None]
    fy = np.mean([f[1] + f[3] * .5 for f in faces]) if len(faces) else .35
    for _ in range(26):                                            # lost sync: thin green dashes at eye height
        r, x0 = int((fy + rng.normal(0, .045)) * h), int(rng.uniform(-.1, .8) * w)
        n, th = int(rng.uniform(.08, .4) * w), max(1, int(rng.choice([1, 1.6, 2.6]) * u))
        seg = s[max(0, r):r + th, max(0, x0):x0 + n]
        if seg.size:
            on = (noise(1, seg.shape[1], 5 * u, int(rng.integers(1e6))) > -.1)[..., None]
            seg[:] = np.where(on, np.maximum(seg, rgb("#49e06a") * rng.uniform(.35, .95)), seg)
    glow_ = np.clip(t - .45, 0, 1).astype(np.float32)
    s = s + blur(glow_, 8 * u)[..., None] * rgb("#19cfe6") * 1.2 + blur(glow_, 34 * u)[..., None] * rgb("#0b9fc0") * 1.1
    # the set: glass, rim, housing, seen a little from the side
    s = bow(np.clip(s, 0, 1), .05)
    Hh, Ww = h, w
    out = np.zeros((Hh, Ww, 3), np.float32) + rgb("#040606")
    px = lambda pts: np.float32([[x * Ww, y_ * Hh] for x, y_ in pts])
    house, inner, glass = px([(-.01, .03), (.99, .012), (.975, .985), (.02, .995)]), px([(.045, .062), (.955, .045), (.940, .935), (.055, .935)]), px([(.062, .072), (.944, .055), (.928, .925), (.072, .925)])
    fill = lambda p, k: blur(cv2.fillPoly(np.zeros((Hh, Ww), np.uint8), [p.astype(np.int32)], 255).astype(np.float32) / 255, k * u)
    out = mix(out, np.broadcast_to(rgb("#1b2222"), out.shape) * (1.2 - .5 * xx / w)[..., None], fill(house, 5))
    lip = fill(inner, 7)
    out = mix(out, np.broadcast_to(rgb("#050808"), out.shape), lip)
    pic = cv2.warpPerspective(s, cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), glass), (Ww, Hh), flags=cv2.INTER_AREA)
    g = cv2.warpPerspective(bow(np.ones((h, w, 3), np.float32), .05)[..., 0], cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), glass), (Ww, Hh))
    g = blur(smooth(blur(g, 9 * u), .42, .58), 1.2 * u)
    spill = blur(pic, 46 * u) * .55 * np.clip(blur(lip, 20 * u) - g, 0, 1)[..., None]
    shine = smooth(1 - np.hypot((xx / w - .17) * 2.2, (yy / h - .19) * 1.7), .55, 1) * g * .10
    return np.clip(out * (1 - g[..., None]) + pic * g[..., None] + spill + shine[..., None], 0, 1)


@effect("solar", "darkroom print: hard black and white, dragged emulsion, rough edge")
def solar(a, m, faces, u, seed):
    h, w = m.shape
    y, face = look.lum(a), head_mask(m, faces)
    v = lit(y, m, face, u)
    v = smooth(v + noise(h, w, 1.0 * u, seed) * .05, .26, .62)

    def drag(sx, sy, s):                                           # long sideways strokes
        q = np.random.default_rng(s).normal(size=(max(4, int(h / sy)), max(4, int(w / sx)))).astype(np.float32)
        return cv2.resize(q, (w, h), interpolation=cv2.INTER_CUBIC)
    broad = drag(520 * u, 46 * u, seed) + drag(260 * u, 20 * u, seed + 1) * .7                    # where the brush went
    hair = drag(300 * u, 3.4 * u, seed + 2) * .42 + drag(60 * u, 2.4 * u, seed + 4) * .20        # what its bristles left out
    zone = cv2.resize(np.random.default_rng(seed + 3).normal(size=(7, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    streak = smooth(broad + zone * .5 + hair, 1.25, 1.75)
    pool = smooth(even(blur(y, 30 * u)), .55, 1) * .55 * smooth(np.linspace(0, 1, h)[:, None], .6, .9)
    back = np.clip(streak + pool * (.6 + .5 * hair), 0, 1)
    over = streak * smooth(zone, .9, 1.4) * (1 - np.clip(face * 1.5, 0, 1)) * .9                 # some strokes cross the figure, never the face
    p = back * (1 - m) + np.maximum(v, over) * m
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.minimum(np.minimum(xx, w - xx), np.minimum(yy, h - yy)) / u
    rough = 27 + noise(h, w, 26 * u, seed + 6) * 4 + noise(h, w, 3 * u, seed + 7) * 3.5
    p = np.maximum(p, 1 - smooth(d - rough, -1.5, 1.5))
    p = np.maximum(p, smooth(noise(h, w, 1.5 * u, seed + 8), 1.2, 1.9) * np.exp(-np.maximum(d - 27, 0) / 16) * .9)
    return ramp(np.clip(p, 0, 1), (0, "#050505"), (.5, "#777777"), (1, "#fdfdfd"))


@effect("teletext", "chunky pixels: yellow and orange on purple lines")
def teletext(a, m, faces, u, seed):
    h, w = m.shape
    n = 270
    r_ = round(h / w * n)
    s = cv2.resize(a, (n, r_), interpolation=cv2.INTER_AREA)
    q = cv2.resize(m, (n, r_), interpolation=cv2.INTER_AREA)
    y = look.lum(s)
    k = n / 1080
    v, g = crisp(even(y, q), k, .9), crisp(even(y), k, .6)
    b = np.tile(BAYER, (r_ // 4 + 1, n // 4 + 1))[:r_, :n]
    rng = np.random.default_rng(seed)
    ink = [rgb(c) for c in ("#000000", "#7a72d6", "#ef8a12", "#fff000")]
    red = smooth(s[..., 0] - s[..., 2], .10, .35)
    lv = np.interp(v, [0, .20, .42, .62, 1], [0, .25, 1.15, 2.2, 3.2]) + (b - .5) * 1.0
    lv = np.where((lv > 1.5) & (lv < 2.5) & (red < .35), np.where(b > .5, 3, 1), np.round(lv))             # orange only where the photo is warm
    fig = np.float32(ink)[np.clip(lv, 0, 3).astype(int)]
    yy, xx = np.mgrid[0:r_, 0:n]
    lines = (xx % 3 != 0) & ~((xx % 6 == 1) & (yy % 2 == 0))
    rough = np.abs(g - cv2.GaussianBlur(g, (0, 0), 3))
    busy = cv2.GaussianBlur(rough, (0, 0), 5) > .055
    back = np.where(lines[..., None], ink[1], ink[0])
    back = np.where(busy[..., None], np.where((g + (b - .5) * .5 + rng.normal(0, .12, g.shape) > .42)[..., None], ink[1], ink[0]), back)
    back = np.where((g < .16)[..., None], np.where((b > .8)[..., None], ink[1], ink[0]), back)
    bright_ = g > max(.90, float(np.percentile(g, 94)))
    light = np.where((yy % 2 == 0)[..., None], rgb("#f4f2ff"), ink[1])
    back = np.where((bright_ & ~busy)[..., None], light, back).astype(np.float32)
    out = np.where((q > .5)[..., None], fig, back).astype(np.float32)
    big = cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)
    fx, fy = np.arange(w) * n / w % 1, np.arange(h) * r_ / h % 1
    gap = np.minimum(smooth(np.minimum(fx, 1 - fx), 0, .10)[None], smooth(np.minimum(fy, 1 - fy), 0, .10)[:, None])
    return big * (.80 + .20 * gap)[..., None].astype(np.float32)


def outline(m: np.ndarray, u: float, grow: float, wob: float, seed: int, step: float = 7) -> list[np.ndarray]:
    """Hand-drawn lines round a mask, `grow` design units outside it; parts on the picture's edge are left out."""
    h, w = m.shape
    k = min(1.0, 900 / w)
    q = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    d = cv2.distanceTransform((q < .5).astype(np.uint8), cv2.DIST_L2, 5) / (u * k)
    d = cv2.GaussianBlur(d, (0, 0), max(1, 6 * u * k))
    out, rng = [], np.random.default_rng(seed)
    for c in cv2.findContours((d < grow).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if len(c) < 200 * u * k:
            continue
        p = c[:, 0].astype(np.float32)[::max(1, round(step * u * k))] / k
        n = len(p)
        for wave, amp in ((26, 1.0), (7, .45)):
            j = rng.normal(0, wob * u * amp, (max(4, n // wave), 2)).astype(np.float32)
            p = p + cv2.resize(j, (2, n), interpolation=cv2.INTER_CUBIC)
        edge = (p[:, 0] < 6 * u) | (p[:, 0] > w - 6 * u) | (p[:, 1] < 6 * u) | (p[:, 1] > h - 6 * u)
        cuts = np.where(edge)[0]
        out += [r for r in np.split(p, cuts) if len(r) > 6] if len(cuts) else [np.r_[p, p[:3]]]
    return out


def stroke(size, lines, u: float, wide: float, seed: int) -> np.ndarray:
    """Marker lines whose width changes as the hand presses."""
    m, rng = np.zeros(size, np.uint8), np.random.default_rng(seed)
    for p in lines:
        n = len(p)
        press = cv2.resize(rng.uniform(.55, 1.25, (1, max(3, n // 9))).astype(np.float32), (n, 1), interpolation=cv2.INTER_CUBIC)[0]
        for i in range(n - 1):
            cv2.line(m, tuple(int(v * 16) for v in p[i]), tuple(int(v * 16) for v in p[i + 1]), 255, max(1, round(wide * u * press[i])), cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255


def place(size, t: np.ndarray, cx: float, y: float) -> np.ndarray:
    """A type mask set into an empty page, centred on cx."""
    h, w = size
    out, x, y = np.zeros((h, w), np.float32), int(cx - t.shape[1] / 2), int(y)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + t.shape[1]), min(h, y + t.shape[0])
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = t[y0 - y:y1 - y, x0 - x:x1 - x]
    return out


@effect("papercut", "you cut out with a torn paper border, on scraps of old posters")
def papercut(a, m, faces, u, seed):
    h, w = m.shape
    H = h / u
    rng = np.random.default_rng(seed)
    v = even(look.lum(blur(a, 2.5 * u)))
    wall = smooth(v + noise(h, w, 5 * u, seed) * .05 + noise(h, w, 60 * u, seed + 1) * .10, .20, .50)
    out = ramp(wall, (0, "#1c1a19"), (.4, "#77706a"), (.8, "#f4efe4"), (1, "#fffdf6"))
    scraps = [("#d9d417", [(-30, H * .50), (300, H * .44), (390, H * .80), (-30, H * .90)]),
              ("#b51d2a", [(700, -30), (1110, -30), (1110, H * .30), (800, H * .24)]),
              ("#1a1817", [(730, H * .58), (1110, H * .52), (1110, H * .86), (820, H * .83)]),
              ("#d9d417", [(880, H * .30), (1110, H * .27), (1110, H * .50), (930, H * .46)]),
              ("#b51d2a", [(-30, H * .12), (190, H * .07), (250, H * .26), (-30, H * .31)])]
    for i, (c, pts) in enumerate(scraps):
        pts = [(x + rng.uniform(-40, 40), y + rng.uniform(-40, 40)) for x, y in pts]
        paper, ink = draw.torn(pts, [True] * 4, (h, w), u, 9, seed + i, 2.6)
        worn_ = smooth(noise(h, w, 14 * u, seed + 20 + i) * .5 + noise(h, w, 70 * u, seed + 30 + i) * .8 + noise(h, w, 2.5 * u, seed + 40 + i) * .25, .95, 1.10)
        flat = np.broadcast_to(rgb(c), a.shape) * (.93 + .05 * noise(h, w, 40 * u, seed + 50 + i))[..., None]
        if i == 2:                                                 # corrugated card, seen in the dark scrap
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            flat = flat + (.10 * smooth(np.sin((yy + xx * .5) * 2 * np.pi / (17 * u)), .2, 1))[..., None]
        out = out * (1 - np.clip(blur(paper, 7 * u) - paper, 0, 1)[..., None] * .45)
        out = mix(out, np.broadcast_to(rgb("#f6f2e8"), a.shape), paper)
        out = mix(out, flat, ink * (1 - worn_))
    # the border: ruled paper torn round the figure
    d = cv2.distanceTransform((m < .5).astype(np.uint8), cv2.DIST_L2, 5) / u
    d = blur(d, 5 * u)
    edge = 46 + noise(h, w, 95 * u, seed + 2) * 9 + noise(h, w, 24 * u, seed + 3) * 3.6 + noise(h, w, 6 * u, seed + 4) * .9 + noise(h, w, 2 * u, seed + 5) * .5
    paper = np.clip((edge - d) * u * .8 + .5, 0, 1)
    face_ = np.clip((edge - 5 - 2.5 * np.abs(noise(h, w, 34 * u, seed + 6)) - d) * u * .8 + .5, 0, 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rule = np.exp(-(((yy + xx * .035) / u % 31 - 15) / 1.0) ** 2)
    sheet = (.72 + draw.crumple(h, w, u, seed + 7) * .055 + noise(h, w, 1.3 * u, seed + 8) * .025)[..., None] * rgb("#f4f3f1")
    sheet = mix(sheet, np.broadcast_to(rgb("#6f7689"), a.shape), rule * .55)
    sheet = mix(np.broadcast_to(rgb("#f7f6f2"), a.shape) * (.96 + .03 * noise(h, w, 2 * u, seed + 9))[..., None], sheet, face_)
    sh = cv2.warpAffine(blur(paper, 9 * u), np.float32([[1, 0, 7 * u], [0, 1, 10 * u]]), (w, h))
    out = out * (1 - sh * .55)[..., None]
    out = mix(out, sheet, paper)
    # the figure: washed out, in violet
    t = crisp(even(look.lum(a), m), u, .5)
    body = mix(ramp(t, (0, "#1d1440"), (.35, "#4a38a8"), (.7, "#9484dc"), (1, "#f1e9ff")), np.clip(a * 1.08, 0, 1), .16)
    out = out * (1 - np.clip(blur(m, 3 * u) - m, 0, 1) * .5)[..., None]
    out = mix(out, body, m)
    # dark rough border of the copied sheet
    e = np.minimum(np.minimum(xx, w - xx), np.minimum(yy, h - yy)) / u
    rim = 1 - smooth(e - 20 - noise(h, w, 40 * u, seed + 10) * 2.5 - noise(h, w, 5 * u, seed + 11) * 1.2, -4, 9)
    out = mix(out, np.broadcast_to(rgb("#23211f"), a.shape), rim * (1 - .75 * np.maximum(m, paper * .8)))
    return np.clip(out + (noise(h, w, 1.15 * u, seed + 12) * .062)[..., None], 0, 1)


@effect("scribble", "your real photo with wax-crayon lines drawn round you")
def scribble(a, m, faces, u, seed, o):
    h, w = m.shape
    y = look.lum(a)[..., None]
    rng = np.random.default_rng(seed)
    a = mix(a, o.get("clean", a), m)
    out = mix(a, y * .6 + a * .4, 1 - m) * mix(np.full((h, w, 1), .62, np.float32), 1.0, m)
    wax = lambda s, k=.5: 1 - smooth(noise(h, w, 2.0 * u, s) + noise(h, w, 7 * u, s + 1) * .5, k, k + .7) * .9
    ys, xs = np.where(m > .5)
    x0, x1, y0 = np.percentile(xs, 2), np.percentile(xs, 98), np.percentile(ys, .5)
    # a zigzag behind the figure
    n = 8
    zx = np.where(np.arange(n * 2) % 2 == 0, x0 - 95 * u, x1 + 95 * u) + rng.normal(0, 34 * u, n * 2)
    zy = np.linspace(y0 + 70 * u, min(h * .93, y0 + (h - y0) * .80), n * 2) + rng.normal(0, 9 * u, n * 2)
    z = np.dstack([cv2.resize(q.astype(np.float32)[None], (n * 2 * 22, 1), interpolation=cv2.INTER_LINEAR)[0] for q in (zx, zy)])[0]
    z = z + cv2.resize(rng.normal(0, 7 * u, (n * 4, 2)).astype(np.float32), (2, len(z)), interpolation=cv2.INTER_CUBIC)
    line = stroke((h, w), [z], u, 27, seed) * wax(seed + 1, .9)
    keep = 1 - np.clip(m * 1.02, 0, 1)
    out = mix(out, np.broadcast_to(rgb("#f0c414"), a.shape), line * keep)
    if o.get("say"):                                               # big painted words behind the head, dripping
        rows = o["say"].replace("*", "").split("|")
        cap = min(170 * u, max(70 * u, (y0 - 60 * u) / (1.32 * len(rows) - .25)), *(w * .86 / (draw.line(r, "/System/Library/Fonts/MarkerFelt.ttc", 100).shape[1] / 100) for r in rows))
        t = np.zeros((h, w), np.float32)
        top = max(50 * u, y0 - cap * (1.32 * len(rows) - .15))
        for i, r in enumerate(rows):
            t = np.maximum(t, place((h, w), draw.line(r, "/System/Library/Fonts/MarkerFelt.ttc", cap, fat=.05), w / 2, top + i * cap * 1.32))
        low = np.clip(t[:-1] - t[1:], 0, 1)
        for x in rng.choice(np.where(low.max(0) > .5)[0], 11) if low.max() > .5 else []:
            yb = int(np.where(low[:, x] > .5)[0].max())
            cv2.line(t, (int(x), yb - int(6 * u)), (int(x), yb + int(rng.uniform(20, 85) * u)), 1.0, max(1, round(rng.uniform(4, 8) * u)), cv2.LINE_AA)
        paint = np.broadcast_to(rgb("#f6d983"), a.shape) * (.97 + .022 * noise(h, w, 26 * u, seed + 5))[..., None]
        out = mix(out, np.broadcast_to(rgb("#c99c1e"), a.shape), cv2.warpAffine(t, np.float32([[1, 0, 4 * u], [0, 1, 5 * u]]), (w, h)) * keep * .8)
        out = mix(out, paint, t * keep)
    for i, (grow, wob, wide, c) in enumerate(((13, 2.6, 9, "#fbfaf3"), (25, 6.0, 6, "#fbfaf3"), (30, 9.0, 5, "#ff4a3a"))):
        out = mix(out, np.broadcast_to(rgb(c), a.shape), stroke((h, w), outline(m, u, grow, wob, seed + i), u, wide, seed + i) * wax(seed + 10 + i) * keep)
    hx, hy = (((faces[0][0] + faces[0][2] / 2) * w, faces[0][1] * h) if len(faces) else ((x0 + x1) / 2, y0))
    R = max(faces[0][2] * w * 1.15 if len(faces) else 0, 120 * u)
    rays = []
    for t in np.radians(() if o.get("say") else (-152, -128, -52, -28)):                    # little shout lines by the head
        k0, k1 = R * 1.25 + rng.uniform(0, 12) * u, R * 1.25 + rng.uniform(62, 92) * u
        rays.append(np.float32([[hx + np.cos(t) * k, hy + R * .35 + np.sin(t) * k] for k in np.linspace(k0, k1, 6)]) + rng.normal(0, 1.6 * u, (6, 2)).astype(np.float32))
    out = mix(out, np.broadcast_to(rgb("#fbfaf3"), a.shape), stroke((h, w), rays, u, 10, seed + 7) * wax(seed + 15) * keep)
    return np.clip(out + (noise(h, w, 1.2 * u, seed + 20) * .022)[..., None], 0, 1)


def gouache(a: np.ndarray, u: float, seed: int) -> np.ndarray:
    """The picture painted again with short, flat brush strokes, big ones first."""
    h, w = a.shape[:2]
    hsv = cv2.cvtColor(np.clip(a, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.9 + .10, 0, .90)
    hsv[..., 2] = np.clip(even(hsv[..., 2]) ** .62 * .66 + .32, 0, 1)
    src = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    rng = np.random.default_rng(seed)
    out = blur(src, 20 * u).astype(np.float32).copy()
    y = blur(look.lum(src), 5 * u)
    gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1)
    xx_, yy_, xy_ = (blur(q, 12 * u) for q in (gx * gx, gy * gy, gx * gy))
    ang = .5 * np.arctan2(2 * xy_, xx_ - yy_) + np.pi / 2          # strokes run along the shapes
    for R, err in ((34, 0), (18, .05), (9.5, .075)):
        ref = blur(src, R * .32 * u)
        ref = ref + (np.round(ref * 7) / 7 - ref) * .75             # few, flat paints
        off = np.abs(blur(ref, R * .3 * u) - out).max(2)
        s = R * .72 * u
        px, py = np.meshgrid(np.arange(0, w, s), np.arange(0, h, s))
        p = np.stack([px.ravel(), py.ravel()], 1) + rng.uniform(-s * .6, s * .6, (px.size, 2))
        p = p[(p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)].astype(int)
        p = p[off[p[:, 1], p[:, 0]] >= err]
        rng.shuffle(p)
        col = ref[p[:, 1], p[:, 0]] * (1 + rng.normal(0, .035, (len(p), 1)))
        th = ang[p[:, 1], p[:, 0]] + rng.normal(0, .28, len(p))
        ln = R * u * rng.uniform(.7, 1.6, len(p))
        for (x, y_), c, t, l in zip(p.tolist(), col.tolist(), th.tolist(), ln.tolist()):
            dx, dy = np.cos(t) * l, np.sin(t) * l
            cv2.line(out, (int((x - dx) * 16), int((y_ - dy) * 16)), (int((x + dx) * 16), int((y_ + dy) * 16)), c, max(1, round(R * u * .8)), cv2.LINE_AA, 4)
    return np.clip(out * (1 + noise(h, w, 3 * u, seed + 1) * .012)[..., None], 0, 1)


@effect("painted", "a hand-cut window where the place turns into a painting; you stay real, in front")
def painted(a, m, faces, u, seed, o):
    h, w = m.shape
    rng = np.random.default_rng(seed)
    who = m if o["real"] else np.zeros_like(m)
    sky = o.get("sky")
    ys, xs = np.where(who > .5)
    cx = np.clip(np.median(xs) / w, .40, .60) if len(xs) else .5
    head = np.percentile(ys, .3) if len(ys) else h
    x0, x1, y0, y1 = (cx - .33) * w, (cx + .33) * w, max(.07 * h, min(.16 * h, head - .16 * h)), .84 * h
    r, n = 58 * u, 900
    base = draw.box((h, w), x0, y0, x1 - x0, y1 - y0, r)
    c = max(cv2.findContours((base > .5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(np.float32)
    c = c[np.linspace(0, len(c) - 1, n).astype(int)]
    for k, amp in ((14, 7.5), (60, 1.6), (220, .8)):               # cut by hand
        j = rng.normal(0, amp * u, (k, 2)).astype(np.float32)
        j[-1] = j[0]
        c = c + cv2.resize(j, (2, n), interpolation=cv2.INTER_CUBIC)
    win = np.zeros((h, w), np.uint8)
    cv2.fillPoly(win, [np.round(c * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    win = win.astype(np.float32) / 255
    by, bx = max(0, int(y0 - 40 * u)), max(0, int(x0 - 40 * u))
    ey, ex = min(h, int(y1 + 40 * u)), min(w, int(x1 + 40 * u))
    # the figure is taken out first, so its colours do not leak into the painting
    hole = cv2.resize((cv2.dilate(who, np.ones((3, 3), np.uint8), iterations=max(1, int(4 * u))) > .1).astype(np.uint8), None, fx=300 / w, fy=300 / w, interpolation=cv2.INTER_NEAREST)
    tiny = cv2.resize((np.clip(a, 0, 1) * 255).astype(np.uint8), (hole.shape[1], hole.shape[0]), interpolation=cv2.INTER_AREA)
    full = cv2.resize(cv2.inpaint(tiny, cv2.dilate(hole, np.ones((5, 5), np.uint8)), 5, cv2.INPAINT_TELEA), (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255 if hole.any() else a
    scene = mix(a, full, np.clip(blur(cv2.dilate(who, np.ones((3, 3), np.uint8), iterations=max(1, int(3 * u))), 2 * u), 0, 1))
    art = a.copy()
    art[by:ey, bx:ex] = gouache(scene[by:ey, bx:ex], u, seed)
    share = float((sky * win * (1 - who)).sum() / max(1, (win * (1 - who)).sum())) if sky is not None else 0
    red = rgb("#d6172c")
    if share > .10:
        s = smooth(blur(sky, 1.5 * u) + noise(h, w, 9 * u, seed + 2) * .06, .42, .58)              # brushy skyline
        art = mix(art, np.broadcast_to(red, a.shape) * (1 + noise(h, w, 2.5 * u, seed + 3) * .008)[..., None], s)
    out = mix(a, art, win)
    if share <= .10:                                               # no sky to paint red: a red brush line round the window
        ring = [np.r_[c, c[:20]]]
        out = mix(out, np.broadcast_to(rgb("#d5190f"), a.shape), stroke((h, w), ring, u, 21, seed + 4))
    if o.get("say"):
        rows = o["say"].replace("*", "").split("|")
        name, sx = "/System/Library/Fonts/Supplemental/Hoefler Text.ttc", .78
        room = (head - y0 - 70 * u) if len(ys) else (y1 - y0) * .62
        inside = room > 62 * u * len(rows)
        cap = min(88 * u, room / (1.62 * len(rows)) if inside else 88 * u, *((x1 - x0) * .84 / (draw.line(q, name, 100, sx, fat=.012).shape[1] / 100) for q in rows))
        y = y0 + 62 * u if inside else y1 - (1.62 * len(rows) - .3) * cap - 40 * u
        t = np.zeros((h, w), np.float32)
        for i, q in enumerate(rows):
            t = np.maximum(t, place((h, w), draw.line(q, name, cap, sx, fat=.012), (x0 + x1) / 2, y + i * cap * 1.62))
        if inside:
            out = mix(out, np.broadcast_to(rgb("#f8f5bd"), a.shape), t)
    out = mix(out, o.get("clean", a), smooth(blur(who, .9 * u), .60, .97))                      # a hair tighter: no rim of the old sky
    if o.get("say") and not inside:                                # no room above the head: the words go in front, low down
        out = mix(out * (1 - blur(t, 14 * u) * .30)[..., None], np.broadcast_to(rgb("#f8f5bd"), a.shape), t)
    return np.clip(out, 0, 1)


@effect("explainer", "dark slide: title, glowing graph, and your head popping out of the photo frame")
def explainer(a, m, faces, u, seed, o):
    w = round(1080 * u)
    h = round(w * o["tall"])
    H = h / u
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dot = smooth(np.cos(xx * 2 * np.pi / (13 * u)) + np.cos(yy * 2 * np.pi / (13 * u)), 1.5, 1.95)
    out = (rgb("#070707")[None, None] + (dot * .022 * smooth(noise(h, w, 260 * u, seed) * .5 + .6, 0, 1))[..., None]).astype(np.float32)
    white, red = rgb("#ffffff"), rgb("#e3000f")
    put = lambda t, c, k=1.0: mix(out, np.broadcast_to(c, out.shape), t * k)
    # title: heavy sans, the *starred* words in a slim italic serif; a second line sits on a red bar
    say = (o.get("say") or "Your *Title Here*").split("|")
    y = H * .095
    for i, row in enumerate(say[:2]):
        cap = 54 * u if i == 0 else 44 * u
        parts = [(q, j % 2) for j, q in enumerate(row.split("*")) if q.strip()]
        for _ in range(2):
            ts = [draw.line(q.strip(), "/System/Library/Fonts/NewYorkItalic.ttf" if it else "inter", cap * (1.04 if it else 1), .72 if it else .96, -.02 if not it else 0, .012 if it else 0, None if it else 800) for q, it in parts]
            wide = sum(t.shape[1] for t in ts) + .34 * cap * (len(ts) - 1)
            if wide < 900 * u:
                break
            cap *= 900 * u / wide
        x = (w - wide) / 2
        if i:
            out = put(draw.box((h, w), x - 16 * u, (y - 15) * u, wide + 32 * u, cap + 32 * u, 5 * u), rgb("#c4000c"))
        for t, (q, it) in zip(ts, parts):
            out = put(place((h, w), t, x + t.shape[1] / 2, y * u - (cap * .04 if it else 0)), white)
            x += t.shape[1] + .34 * cap
        y += cap / u + 34
    # the photo: a rounded window at the foot, the head reaching out over its top edge
    X0, X1, ph = 70 * u, 1010 * u, min(560.0, H * .30)
    top = h - ph * u
    f = faces[0] if len(faces) else None
    ah, aw = a.shape[:2]
    ys, xs = np.where(m > .5)
    head = float(np.percentile(ys, .2)) if o["real"] and len(ys) else 0.0
    k = max((X1 - X0) / aw, 168 * u / (f[2] * aw)) if f else (X1 - X0) / aw                      # face about a sixth of the frame wide
    k = max(k, (ph * u + 78 * u) / max(1, ah - head))
    mid = (f[0] + f[2] / 2) * aw * k if f else (np.median(xs) if o["real"] and len(xs) else aw / 2) * k
    ox = float(np.clip(w / 2 - mid, X1 - aw * k, X0))
    oy = top - 78 * u - head * k if o["real"] else top - max(0, ah * k - ph * u) * .3
    M = np.float32([[k, 0, ox], [0, k, oy]])
    flag = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    if k < .6:                                                     # shrink first: warpAffine alone would leave jagged edges
        s = (max(1, round(aw * k)), max(1, round(ah * k)))
        a, m = cv2.resize(a, s, interpolation=cv2.INTER_AREA), cv2.resize(m, s, interpolation=cv2.INTER_AREA)
        M = np.float32([[1, 0, ox], [0, 1, oy]])
    pic, who = np.clip(cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR if k < .6 else flag, borderMode=cv2.BORDER_REPLICATE), 0, 1), np.clip(cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_LINEAR), 0, 1)
    # the graph
    gx0, gx1, gy1 = 150.0, 930.0, top / u - 215
    gy0 = max(y + 120, gy1 - 800)
    labels = [q.strip() for q in (o.get("labels") or "").split(",") if q.strip()]
    P = np.float32([(0, .57), (.20, .88), (.30, .26), (.395, .62), (.50, .19), (.63, .61), (.70, .27), (.80, .49), (.985, .0)])
    q = [(gx0 + x_ * (gx1 - gx0), gy1 - v_ * (gy1 - gy0)) for x_, v_ in P]
    path = []
    for (xa, ya), (xb, yb) in zip(q[:-1], q[1:]):                  # flat at every point, like a wave
        t = np.linspace(0, 1, 60)
        path += list(zip(xa + (xb - xa) * t, ya + (yb - ya) * (t * t * (3 - 2 * t))))
    path = np.float32(path) * u
    line = np.zeros((h, w), np.uint8)
    cv2.polylines(line, [np.round(path * 16).astype(np.int32)], False, 255, max(1, round(5 * u)), cv2.LINE_AA, 4)
    line = line.astype(np.float32) / 255
    under = np.zeros((h, w), np.uint8)
    base = (gy1 - .40 * (gy1 - gy0)) * u
    cv2.fillPoly(under, [np.round(np.r_[path, [[path[-1][0], gy1 * u], [path[0][0], gy1 * u]]] * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    under = under.astype(np.float32) / 255 * (yy < base)
    g = np.maximum(line, under)
    out = out + (blur(g, 11 * u) * .55 + blur(g, 40 * u) * .35)[..., None] * red
    out = put(under, rgb("#d8000d"))
    out = put(line, rgb("#ff1a22"))
    ax = draw.box((h, w), gx0 * u - 2 * u, (gy0 - 50) * u, 4 * u, (gy1 - gy0 + 52) * u) * smooth(yy / u, gy0 - 50, gy0 + 60) + draw.box((h, w), gx0 * u, gy1 * u - 2 * u, (gx1 - gx0) * u, 4 * u) * (1 - smooth(xx / u, gx1 - 120, gx1))
    out = put(np.clip(ax, 0, 1), white)
    for i, (x_, wd) in enumerate(zip(np.r_[0, P[1:-1, 0]], np.diff(np.r_[0, P[1:-1, 0], 1]))):      # time bar
        b = draw.box((h, w), (gx0 + x_ * (gx1 - gx0) + 2) * u, (gy1 + 10) * u, (wd * (gx1 - gx0) - 4) * u, 17 * u, 3 * u)
        up = i in (0, 2, 4, 6)
        c = rgb("#fff200") if up else rgb("#a9a9a9")
        out = put(b, c) + (blur(b, 9 * u) * (.28 if up else 0))[..., None] * c
    peaks = [q[i] for i in (1, 3, 5, 7)]
    for x_, v_ in q[:-1]:
        d_ = np.hypot(xx - x_ * u, yy - v_ * u) / u
        out = put(np.clip((11.5 - d_) * u + .5, 0, 1), white) + (np.exp(-(d_ / 20) ** 2) * .25)[..., None]
    for text, (x_, v_) in zip(labels, peaks):                      # white tags over the peaks
        t = draw.line(text, "inter", 17 * u, .97, 0, 0, 700)
        bw, bh = t.shape[1] + 24 * u, 17 * u + 24 * u
        by = v_ * u - 34 * u - bh
        tag = np.maximum(draw.box((h, w), x_ * u - bw / 2, by, bw, bh, 5 * u), np.clip((11 * u - np.abs(xx - x_ * u) - (yy - by - bh)) + .5, 0, 1) * (yy >= by + bh - 1) * (yy < by + bh + 11 * u))
        out = put(tag, white)
        out = put(place((h, w), t, x_ * u, by + 12 * u), rgb("#0a0a0a"))
    frame = draw.box((h, w), X0, top, X1 - X0, ph * u + 80 * u, 38 * u)
    out = mix(out, pic, frame)
    if o["real"]:
        reach = who * (yy <= top + 60 * u)
        out = mix(out, pic, np.where(yy < top + 40 * u, reach, 0) * (1 - frame))
    return np.clip(out, 0, 1)


@effect("datamosh", "broken video: blocks slip, colours smear, bright wrong pixels")
def datamosh(a, m, faces, u, seed):
    h, w = m.shape
    rng = np.random.default_rng(seed)
    c = 18 * u                                                     # one video block
    gh, gw = int(h / c) + 1, int(w / c) + 1
    big = lambda q, how=cv2.INTER_NEAREST: cv2.resize(q.astype(np.float32), (w, h), interpolation=how)
    edge = cv2.resize(np.clip(blur(m, 26 * u) * (1 - blur(m, 26 * u)) * 4, 0, 1), (gw, gh), interpolation=cv2.INTER_AREA)
    calm = 1 - cv2.resize(face_mask((h, w), faces, 1.1), (gw, gh), interpolation=cv2.INTER_AREA) * .85
    body = cv2.resize(np.clip(blur(m, 90 * u) * 1.5, 0, 1), (gw, gh), interpolation=cv2.INTER_AREA)
    zone = look.noise(gh, gw, 9, seed) * 1.8 + edge * 1.3 + body * .5 - .45
    bad = ((zone + rng.normal(0, .35, zone.shape)) * calm > .95).astype(np.float32)
    row = np.repeat(rng.normal(0, 1, (gh, 1)), gw, 1)
    dx = (np.round(row * 2 + look.noise(gh, gw, 5, seed + 1) * 3) * c * bad)
    dy = (np.round(look.noise(gh, gw, 7, seed + 2) * 1.5) * c * bad)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    take = lambda k: cv2.remap(a.astype(np.float32), xx - big(dx) * k, yy - big(dy) * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    s = np.dstack([take(1.0)[..., 0], take(1.12)[..., 1], take(.85)[..., 2]])
    # dragged rows: the first pixel of a stretch is pulled along
    low = big((look.noise(gh * 3, gw // 3 + 2, 4, seed + 3) * 2 * np.repeat(rng.random((gh * 3, 1)) < .30, gw // 3 + 2, 1) > .75))
    hold = cv2.resize(cv2.resize(s, (max(2, w // int(150 * u)), h), interpolation=cv2.INTER_NEAREST), (w, h), interpolation=cv2.INTER_NEAREST)
    s = mix(s, hold, low * big(calm))
    b = big(bad)
    q = np.round(np.clip((s - s.mean()) * 1.35 + s.mean(), 0, 1) * 5) / 5       # too few colours inside the damage
    s = mix(s, q, b * .85)
    hue = rng.random((gh * 2, gw * 2))
    pick = (hue > .955) & (cv2.resize(bad, (gw * 2, gh * 2), interpolation=cv2.INTER_NEAREST) > .5)
    neon = np.float32([rgb(x) for x in ("#00e5ff", "#ff2bd6", "#39ff5a", "#ffe600", "#101010")])[rng.integers(0, 5, hue.shape)]
    s = mix(s, cv2.resize(neon, (w, h), interpolation=cv2.INTER_NEAREST), big(pick) * .9)
    return np.clip(s * 1.03, 0, 1)


@effect("blobtrack", "machine vision: boxes, thin links and numbers on a dark photo")
def blobtrack(a, m, faces, u, seed):
    h, w = m.shape
    rng = np.random.default_rng(seed)
    y = look.lum(a)
    v = crisp(even(y), u, .5)
    out = (v ** 1.3 * .34)[..., None] * rgb("#dfe6ea") * (1 - m)[..., None] + mix(a, crisp(even(y, m), u, .6)[..., None] * rgb("#eef4ff"), np.full_like(m, .55)) * m[..., None] * 1.08
    d = blur(np.clip(blur(m, 5 * u) * (1 - blur(m, 5 * u)) * 4, 0, 1), 1.5 * u)
    out = out + d[..., None] * rgb("#dff0ff") * .28
    k = 540 / w
    g = cv2.resize((v * 255).astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    on = lambda q, n, gap: [] if (p := cv2.goodFeaturesToTrack(g, n, .02, gap, mask=q)) is None else (p[:, 0] / k).tolist()
    inside = cv2.resize((m > .6).astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    pts = on(inside, 13, 62) + on(1 - inside, 6, 95)
    lines, solid = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    t = max(1, round(1.5 * u))
    I = lambda *q: tuple(int(round(v_)) for v_ in q)
    P = np.float32(pts).reshape(-1, 2)
    for i in range(len(P)):                                        # each spot is linked to its nearest neighbours
        near = np.argsort(np.hypot(*(P - P[i]).T))[1:4]
        for j in near:
            cv2.line(lines, I(*P[i]), I(*P[j]), 150, max(1, round(1.1 * u)), cv2.LINE_AA)
    label = np.zeros((h, w), np.float32)
    clear = np.ones((h, w), np.float32)
    boxes = [(x, y_, rng.choice([26, 34, 48, 70]) * u, rng.choice([26, 34, 48, 70]) * u, f"{x / w:.3f}, {y_ / h:.3f}") for x, y_ in pts]
    boxes += [((f[0] + f[2] / 2) * w, (f[1] + f[3] / 2) * h, f[2] * w * .72, f[3] * h * .72, "subject_01") for f in faces[:3]]
    for x, y_, bw, bh, say in boxes:
        cv2.rectangle(lines, I(x - bw, y_ - bh), I(x + bw, y_ + bh), 255, t, cv2.LINE_AA)
        for cx, cy in ((x - bw, y_ - bh), (x + bw, y_ - bh), (x - bw, y_ + bh), (x + bw, y_ + bh)):
            cv2.rectangle(solid, I(cx - 3.5 * u, cy - 3.5 * u), I(cx + 3.5 * u, cy + 3.5 * u), 255, -1)
        q = draw.line(say, "/System/Library/Fonts/Menlo.ttc", 10.5 * u)
        X, Y = x - bw, y_ - bh - 22 * u
        label = np.maximum(label, place((h, w), q, X + q.shape[1] / 2, Y))
    ink = np.maximum(np.maximum(lines, solid).astype(np.float32) / 255, label)
    out = mix(out, np.broadcast_to(rgb("#ffffff"), a.shape), ink * .92)
    return np.clip(out + (noise(h, w, 1.2 * u, seed + 2) * .012)[..., None], 0, 1)


@effect("pixelsort", "the picture runs sideways out of you in glowing strands")
def pixelsort(a, m, faces, u, seed):
    h, w = m.shape
    rng = np.random.default_rng(seed)
    k = 1 / max(1.0, 1.6 * u)                                      # strands a little thicker than a pixel
    s = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    q = cv2.resize(m, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_AREA)
    f = cv2.resize(face_mask((h, w), faces, 1.5), (s.shape[1], s.shape[0]), interpolation=cv2.INTER_AREA)
    H, W = q.shape
    xs = np.where(q > .5)[1]
    right = (np.median(xs) if len(xs) else W / 2) < W / 2          # they run towards the wider side
    if not right:
        s, q, f = s[:, ::-1], q[:, ::-1], f[:, ::-1]
    y = look.lum(s)
    out, hit = s.copy(), np.zeros((H, W), np.float32)
    wave = np.interp(np.arange(H), np.arange(0, H + 24, 12), rng.uniform(.25, 1, len(np.arange(0, H + 24, 12))))
    for r in range(H):
        on = np.where(q[r] > .5)[0]
        if len(on):
            end = on[-1]
            x0 = int(end - (end - on[0]) * rng.uniform(.25, .75) * wave[r])
            blocked = np.where(f[r, x0:end + 1] > .15)[0]
            x0 = x0 + int(blocked[-1]) + 1 if len(blocked) else x0
            x1 = min(W, int(end + W * .75 * wave[r] * rng.uniform(.45, 1)))
            if x1 - x0 < 8:
                continue
            src = s[r, max(0, x0 - 4):end + 1]
            o = src[np.argsort(-y[r, max(0, x0 - 4):end + 1])]     # bright first, then darker: sorted pixels
            t = np.linspace(0, 1, x1 - x0) ** 1.1
            line = o[np.minimum(len(o) - 1, (t * len(o)).astype(int))]
            fade = 1 - np.clip((t - .72) / .28, 0, 1) ** 1.5
            out[r, x0:x1] = np.clip(line * 1.55 + .05, 0, 1) * fade[:, None] + out[r, x0:x1] * (1 - fade[:, None])
            hit[r, x0:x1] = fade
        else:                                                      # rows without you: short sorted runs in the scene
            if rng.random() < .10:
                x0 = int(rng.uniform(0, W * .8))
                x1 = min(W, x0 + int(rng.uniform(.05, .22) * W))
                out[r, x0:x1] = s[r, x0:x1][np.argsort(-y[r, x0:x1])]
                hit[r, x0:x1] = .5
    if not right:
        out, hit = out[:, ::-1], hit[:, ::-1]
    big, hit = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC), cv2.resize(hit.copy(), (w, h), interpolation=cv2.INTER_LINEAR)
    base = a * (1 - .30 * (1 - m))[..., None]
    b = mix(base, big, np.clip(hit * 1.6, 0, 1))
    return np.clip(b + blur(np.clip(b - .62, 0, 1) * hit[..., None], 9 * u) * .5, 0, 1)


@effect("infrared", "thermal camera: you hot in yellow and red, the world cold blue")
def infrared(a, m, faces, u, seed):
    h, w = m.shape
    v = crisp(even(look.lum(blur(a, 2.2 * u)), m), u, .9)
    core = np.clip(cv2.distanceTransform((m > .5).astype(np.uint8), cv2.DIST_L2, 5) / (70 * u), 0, 1)
    face = face_mask((h, w), faces, 1.1)
    hot = .40 + .34 * v + .16 * core + .14 * face
    g = crisp(even(look.lum(blur(a, 3 * u))), u, 1.0)
    rough = np.clip(np.abs(g - blur(g, 5 * u)) * 5, 0, 1)
    cold = .05 + .17 * g + .16 * rough + .15 * np.clip(blur(m, 30 * u), 0, 1)
    t = cold * (1 - m) + hot * m + noise(h, w, 1.8 * u, seed) * .010
    out = ramp(np.clip(t, 0, 1), (0, "#05003c"), (.12, "#1200a0"), (.26, "#3b12d8"), (.38, "#8d14b4"), (.50, "#e0203c"), (.64, "#ff6a10"), (.80, "#ffc21c"), (.93, "#fff36a"), (1, "#ffffff"))
    mono = "/System/Library/Fonts/Menlo.ttc"
    white = np.broadcast_to(rgb("#f4f4ff"), a.shape)
    sy, sh = .22 * h, .42 * h                                      # the scale at the side
    bar = draw.box((h, w), w - 62 * u, sy, 20 * u, sh, 2 * u)
    yy = np.mgrid[0:h, 0:w][0].astype(np.float32)
    scale = ramp(np.clip(1 - (yy - sy) / sh, 0, 1), (0, "#05003c"), (.12, "#1200a0"), (.26, "#3b12d8"), (.38, "#8d14b4"), (.50, "#e0203c"), (.64, "#ff6a10"), (.80, "#ffc21c"), (.93, "#fff36a"), (1, "#ffffff"))
    out = mix(out, white, np.clip(draw.box((h, w), w - 64 * u, sy - 2 * u, 24 * u, sh + 4 * u, 3 * u), 0, 1))
    out = mix(out, scale, bar)
    ink = np.zeros((h, w), np.float32)
    for i, n in enumerate(("38", "31", "24", "17", "10")):
        q = draw.line(n, mono, 13 * u)
        ink = np.maximum(ink, place((h, w), q, w - 84 * u, sy + sh * i / 4 - 6 * u))
    for text, x, y in (("MAX 37.8  MIN 11.2", 40, 44), ("e = 0.95", 40, h / u - 58)):
        q = draw.line(text, mono, 13 * u)
        ink = np.maximum(ink, place((h, w), q, x * u + q.shape[1] / 2, y * u))
    lines = np.zeros((h, w), np.uint8)
    for f in faces[:2]:                                            # corner marks round the head
        x0, y0, x1, y1 = (f[0] - f[2] * .35) * w, (f[1] - f[3] * .45) * h, (f[0] + f[2] * 1.35) * w, (f[1] + f[3] * 1.3) * h
        L = 26 * u
        for cx, cy, sx, s_ in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            for p in ((cx + sx * L, cy), (cx, cy + s_ * L)):
                cv2.line(lines, (int(cx), int(cy)), (int(p[0]), int(p[1])), 255, max(1, round(2.4 * u)), cv2.LINE_AA)
    return np.clip(mix(out, white, np.maximum(ink, lines.astype(np.float32) / 255)), 0, 1)


@effect("flashlight", "you become pure light, and it falls on the place around you")
def flashlight(a, m, faces, u, seed):
    h, w = m.shape
    y = look.lum(a)[..., None]
    night = (a * .35 + y * .65) * rgb("#7fb2c4") * .62
    night = night * np.clip(night * 1.5 + .35, 0, 1)
    core = smooth(m, .3, .7)
    near, wide, far = blur(core, 14 * u), blur(core, 60 * u), blur(core, 190 * u)
    spill = np.clip(wide * .9 + far * 1.5, 0, 1.6)[..., None]
    out = night * (1 + spill * 2.0) + (near * 1.15 + wide * .55 + far * .28)[..., None] * rgb("#d8f4ff")
    inner = crisp(even(look.lum(blur(a, 5 * u)), m), u, .6)         # a breath of shape left inside the light
    out = mix(out, rgb("#ffffff") * (.985 + .015 * inner)[..., None] * mix(np.broadcast_to(rgb("#ffffff"), a.shape), rgb("#e9f8ff"), (1 - inner) * .7), core)
    dust = smooth(noise(h, w, 3.4 * u, seed), 2.7, 3.1) * np.clip(wide * 2 + far, .08, 1) * (1 - core)
    out = out + blur(dust, 1.0 * u)[..., None] * .8
    return np.clip(out + (noise(h, w, 1.3 * u, seed + 1) * .014)[..., None] * (1 - core)[..., None], 0, 1)


@effect("crt", "electric blue wavy scan lines on black")
def crt(a, m, faces, u, seed):
    h, w = m.shape
    v = crisp(even(look.lum(a), m), u, 1.0)
    t = v * m + even(look.lum(blur(a, 3 * u))) * .10 * (1 - m)
    soft = blur(t, 9 * u)
    pitch = 7.0 * u
    yy = np.arange(h)[:, None].astype(np.float32)
    ph = (yy + soft * 20 * u + np.sin(yy / (70 * u)) * 2 * u) / pitch
    d = np.abs(ph - np.round(ph))
    line = np.exp(-(d / (.12 + .24 * t)) ** 2)
    e = np.clip(blur(m, 3 * u) * (1 - blur(m, 3 * u)) * 4, 0, 1) * m
    b = np.clip(line * (t ** .9) * 1.15 + e * .55, 0, 1)
    slip = np.zeros(h, np.float32)
    rng = np.random.default_rng(seed)
    for _ in range(5):                                             # a few rows lose their place
        r = int(rng.uniform(.1, .95) * h)
        slip[r:r + int(rng.uniform(4, 16) * u)] = rng.normal(0, 26 * u)
    xx = np.mgrid[0:h, 0:w][1].astype(np.float32)
    b = cv2.remap(b.astype(np.float32), xx - slip[:, None], np.repeat(yy, w, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = ramp(b, (0, "#020208"), (.25, "#0a1cc0"), (.55, "#1277ff"), (.8, "#4fd0ff"), (1, "#e6fbff"))
    out = out + blur(b, 7 * u)[..., None] * rgb("#1460ff") * .75 + blur(b, 38 * u)[..., None] * rgb("#1030ff") * .55
    top = np.exp(-yy / (.10 * h)) * (1 - np.abs(np.linspace(-1, 1, w))[None] ** 2) * .55
    return np.clip(out + top[..., None] * rgb("#1518d8"), 0, 1)


@effect("dither", "one-bit computer picture: only black and white pixels")
def dither(a, m, faces, u, seed):
    h, w = m.shape
    n = 380
    r_ = round(h / w * n)
    s = lambda q: cv2.resize(q.astype(np.float32), (n, r_), interpolation=cv2.INTER_AREA)
    q = s(m)
    k = n / 1080
    y = s(look.lum(a))
    v = np.where(q > .5, crisp(even(y, q), k, 1.1), crisp(even(y), k, .7) * .50 + .14)
    v = np.clip(v, 0, 1) ** 1.05
    p = np.pad(v, ((0, 2), (2, 2))).tolist()
    for i in range(r_):                                            # Atkinson: three quarters of the error moves on
        r0, r1, r2 = p[i], p[i + 1], p[i + 2]
        for j in range(2, n + 2):
            o = 1.0 if r0[j] > .5 else 0.0
            e = (r0[j] - o) / 8
            r0[j] = o
            r0[j + 1] += e
            if j + 2 < n + 4:
                r0[j + 2] += e
            r1[j - 1] += e
            r1[j] += e
            r1[j + 1] += e
            r2[j] += e
    b = np.float32(p)[:r_, 2:n + 2]
    b = cv2.resize(np.clip(b, 0, 1), (w, h), interpolation=cv2.INTER_NEAREST)
    return ramp(b, (0, "#060606"), (1, "#f6f6f4"))


@effect("pinkphosphor", "hot magenta glow, like an old pink screen")
def pinkphosphor(a, m, faces, u, seed):
    h, w = m.shape
    face = face_mask((h, w), faces)
    v = crisp(even(look.lum(a), m), u, 1.0) * .92
    d = np.exp(-(cv2.distanceTransform((m > .5).astype(np.uint8), cv2.DIST_L2, 5) / (7 * u)) ** 2) * (m > .5)
    g = crisp(even(look.lum(blur(a, 2 * u))), u, .8)
    cloth = cv2.resize(np.random.default_rng(seed).normal(size=(5, 46)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * .035
    t = (.10 + .30 * g + cloth) * (1 - m) + np.maximum(.10 + v, d * .8) * m
    yy = np.arange(h)[:, None]
    t = t * (.93 + .07 * np.cos(yy * 2 * np.pi / (4.4 * u))) + noise(h, w, 1.7 * u, seed + 1) * .028
    out = ramp(np.clip(t, 0, 1), (0, "#22001e"), (.22, "#6e0060"), (.45, "#c4059f"), (.65, "#ff2bd0"), (.84, "#ff9bea"), (1, "#fff0fc"))
    b = np.clip(t - .50, 0, 1).astype(np.float32)
    out = out + blur(b, 8 * u)[..., None] * rgb("#ff38d4") * .8 + blur(b, 46 * u)[..., None] * rgb("#ff10c0") * .7
    xx = np.linspace(-1, 1, w)[None]
    return np.clip(out * (1 - .42 * np.clip(xx ** 2 + np.linspace(-1, 1, h)[:, None] ** 2 - .55, 0, 1))[..., None], 0, 1)


@effect("halftone", "red ink dots on white paper, grey dots behind")
def halftone(a, m, faces, u, seed):
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def dots(ink, pitch, deg):                                     # bigger dots where there is more ink
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        X, Y = (xx * c + yy * s) / (pitch * u), (yy * c - xx * s) / (pitch * u)
        f = (np.cos(2 * np.pi * X) + np.cos(2 * np.pi * Y)) / 4 + .5
        k = np.clip(ink, 0, 1)
        return smooth(f, 1 - k - .5 / (pitch * u) * 2.2, 1 - k + .5 / (pitch * u) * 2.2) * (k > .015)
    v = crisp(even(look.lum(blur(a, 1.2 * u)), m), u, 1.0)
    ink = np.clip(1.02 - v * 1.12, 0, 1)
    solid = smooth(ink, .74, .84)
    red = np.maximum(dots(ink, 7.4, 45), solid) * m
    g = even(look.lum(blur(a, 5 * u)))
    grey = dots(.10 + .30 * (1 - g), 9.0, 0) * (1 - m)
    paper = rgb("#f7f3f1") * (1 + noise(h, w, 2.4 * u, seed) * .008 + noise(h, w, 90 * u, seed + 1) * .008)[..., None]
    out = mix(paper, np.broadcast_to(rgb("#8c8a90"), a.shape), grey * .85)
    out = mix(out, np.broadcast_to(rgb("#ffffff"), a.shape), m * .8)
    worn_ = 1 - smooth(noise(h, w, 1.6 * u, seed + 2) + noise(h, w, 30 * u, seed + 3) * .5, 2.1, 2.6) * .8
    return mix(out, np.broadcast_to(rgb("#e23a28"), a.shape), red * worn_ * .96)


@effect("nightvision", "green night camera: grain, bloom and dark corners")
def nightvision(a, m, faces, u, seed):
    h, w = m.shape
    v = crisp(even(look.lum(a), m), u, .9)
    g = crisp(even(look.lum(a)), u, .7)
    fall = np.clip(blur(m, 210 * u) * 1.7 + .18, 0, 1)             # the lamp on the camera reaches only so far
    t = (g ** 1.5 * .55 * fall + .03) * (1 - m) + (v ** 1.15 * .95 + .05) * m
    t = np.clip(t + noise(h, w, 1.6 * u, seed) * (.028 + .035 * (1 - t)) + noise(h, w, 4 * u, seed + 1) * .012, 0, 1)
    yy = np.arange(h)[:, None]
    t = t * (.95 + .05 * np.cos(yy * 2 * np.pi / (3.6 * u)))
    out = ramp(t, (0, "#010501"), (.22, "#04330c"), (.5, "#0f9a26"), (.78, "#45f253"), (1, "#e4ffdc"))
    b = np.clip(t - .62, 0, 1).astype(np.float32)
    out = out + blur(b, 9 * u)[..., None] * rgb("#3dff55") * .9 + blur(b, 50 * u)[..., None] * rgb("#1ee03a") * .6
    r = np.hypot(np.linspace(-1, 1, w)[None], np.linspace(-1, 1, h)[:, None] * .92)
    return np.clip(out * (1 - .72 * smooth(r, .72, 1.35))[..., None], 0, 1)


# ---------- running them ----------
def subject_mask(p: Path, a: np.ndarray, log=print) -> tuple[np.ndarray, np.ndarray | None]:
    """(mask, the subject with clean edge colours). Without a person or thing in front, the darker half of the picture is used."""
    c = cut.subject(p)
    if c is None:
        log("  note: nothing stands out in this photo, so the effect works from light and dark")
        g = (cv2.GaussianBlur(look.lum(a), (0, 0), 3) * 255).astype(np.uint8)
        t, _ = cv2.threshold(g[::4, ::4], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return 1 - smooth(g.astype(np.float32), t - 6, t + 6), None
    q = cv2.imread(str(c), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    if q.shape[:2] != a.shape[:2]:
        q = cv2.resize(q, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    return q[..., 3], q[..., 2::-1].copy()


WORDS = ("scribble", "painted", "explainer")                       # these also take words


def run(target: str, names: str, shape: str = "original", width: int | None = None, seed: int = 0, out: Path | None = None, say: str | None = None, labels: str | None = None, log=print) -> list[Path]:
    from .edit import crop
    from .make import OUT, one_at_a_time, retire, small
    out = out or OUT
    todo = list(FX) if names == "all" else [n.strip() for n in names.split(",")]
    for n in todo:
        if n not in FX:
            raise PhotoError(f"no effect called {n}. Ready: {', '.join(FX)}")
    p = Path(target).expanduser()
    photos = files(p) if p.is_dir() else [p]
    if not photos:
        raise PhotoError(f"no photos in {p}")
    made = []
    with one_at_a_time():
        for f in photos:
            r = ready(f, out / "work" / "cache")
            s, whole = see([r], out / "work" / "cache")[0], load(r)
            mask, own = subject_mask(r, whole, log)
            sky = None
            if "painted" in todo and (c := cut.land(r)) is not None:
                sky = 1 - cv2.imread(str(c), cv2.IMREAD_UNCHANGED)[..., 3].astype(np.float32) / 255
            H, W = whole.shape[:2]
            spots = sorted(([float(v) for v in q[:4]] for q in s["faces"]), key=lambda q: -q[2] * q[3])
            a, m, faces, clean = whole, mask, spots, own
            if shape != "original":
                both = crop(np.dstack([a, m, *np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)), m if sky is None else sky, *([] if own is None else [own])]), shape, focus(s), bool(faces or s["people"]))
                x0, y0, h, w = both[0, 0, 4], both[0, 0, 5], *both.shape[:2]
                a, m = both[..., :3].copy(), both[..., 3].copy()
                sky = None if sky is None else both[..., 6].copy()
                clean = None if own is None else both[..., 7:10].copy()
                faces = [[(q[0] * W - x0) / w, (q[1] * H - y0) / h, q[2] * W / w, q[3] * H / h] for q in faces]
            w = width or min(3240, a.shape[1])
            if w != a.shape[1]:
                size = (w, round(a.shape[0] * w / a.shape[1]))
                a, m, sky, clean = (None if v is None else np.clip(cv2.resize(v, size, interpolation=cv2.INTER_AREA if w < a.shape[1] else cv2.INTER_CUBIC), 0, 1) for v in (a, m, sky, clean))
            for n in todo:
                t = time.time()
                o = {"say": say, "labels": labels, "real": own is not None, "sky": sky} | ({} if clean is None else {"clean": clean})
                if n == "explainer":                               # lays the photo out itself, so it gets all of it
                    ratio = {"original": 16 / 9}.get(shape) or (lambda q: q[1] / q[0])([float(v) for v in shape.split(":")])
                    b = FX[n][0](whole, mask, spots, (width or 2160) / 1080, 11 + seed, {**o, "tall": ratio})
                else:
                    b = FX[n][0](a, m, faces, w / 1080, 11 + seed, *([o] if n in WORDS else []))
                b = np.clip(b, 0, 1).astype(np.float32)
                name = f"{f.stem}_{n}" + ("" if shape == "original" else "_" + shape.replace(":", "x")) + ".jpg"
                for q, fn in ((out / name, save), (out / "to-post-1080" / name, small)):
                    retire(q)
                    fn(b, q)
                made.append(out / name)
                log(f"  {name}  {b.shape[1]} x {b.shape[0]}  {time.time() - t:.0f} s")
    return made
