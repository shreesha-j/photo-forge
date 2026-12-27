"""Draws a recipe: a list of layers in design units (usually 1080 wide), at any output size.

Layers, bottom to top: fill, photo, person, text, para, crumple, light, stamp, scribble, sticker, swatches, icon, dust, film.
See README.md for every setting. A recipe never needs code; new kinds of layers are one function here.
"""
from __future__ import annotations

import copy
import datetime
from pathlib import Path

import cv2
import numpy as np

from . import cut, draw, look
from .draw import rgb
from .pics import ROOT, PhotoError, focus, load, see

SHAPES = {"4:5": (4, 5), "1:1": (1, 1), "9:16": (9, 16), "3:4": (3, 4), "2:3": (2, 3), "16:9": (16, 9)}
KINDS = {}


def layer(fn):
    KINDS[fn.__name__.removeprefix("l_")] = fn
    return fn


class Board:
    """The picture being made."""
    end = 0

    def __init__(self, recipe: dict, photos: list[Path], px: float, cache: Path, words: dict, seed: int = 0, log=print):
        self.r, self.px, self.cache, self.words, self.seed, self.log = recipe, px, cache, words, seed, log
        self.w, self.h = recipe["size"][0] * recipe.get("slides", 1), recipe["size"][1]
        self.W, self.H = round(self.w * px), round(self.h * px)
        self.a = np.empty((self.H, self.W, 3), np.float32)
        self.a[:] = rgb(recipe.get("background", "#ffffff"))
        self.photos, self._im = photos, {}
        self.saw = see(photos, cache) if photos else []

    def photo(self, i: int) -> np.ndarray:
        if not self.photos:
            raise PhotoError("this style needs photos")
        i %= len(self.photos)
        if i not in self._im:
            self._im[i] = load(self.photos[i])
        return self._im[i]

    def color(self, c) -> np.ndarray:
        """@0, @1 ... are the main colours of the photos in use; anything else is a plain colour."""
        if isinstance(c, str) and c.startswith("@"):
            if not hasattr(self, "_pal"):
                self._pal = look.palette([self.photo(i) for i in range(len(self.photos))], 8)
            return rgb(self._pal[int(c[1:]) % 8])
        return rgb(c)

    def look(self, L: dict, im: np.ndarray, mask: np.ndarray | None = None, other: str = "none"):
        """A named look, a dict of numbers, or {"measured": slide}: the colours measured in the reference, worked out for this photo."""
        p = L.get("look", other)
        if not isinstance(p, dict) or "measured" not in p:
            return p
        ref = self.r["measures"][p["measured"]]
        return {**{k: v for k, v in p.items() if k != "measured"}, "match": look.match(im, ref, *((.3, .25) if ref.get("mixed") else (.65, .6)), mask)}

    def say(self, s: str) -> str:
        """$name in a text is replaced by the word of that name."""
        for _ in range(2):                                         # a word may itself contain $year or $date
            for k in sorted(self.words, key=len, reverse=True):
                s = s.replace("$" + k, str(self.words[k]))
        return s

    # ---- putting things down ----
    def put(self, im: np.ndarray | None, m: np.ndarray, x: float, y: float, k: float = 1.0, mode: str = "normal") -> None:
        """im (h, w, 3) or one colour, through mask m, top left at pixel x, y."""
        x, y = round(x), round(y)
        h, w = m.shape
        x0, y0, x1, y1 = max(0, x), max(0, y), min(self.end or self.W, x + w), min(self.H, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        s = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
        m = m[s][..., None] * k
        c = im[s] if im.ndim == 3 else im
        d = self.a[y0:y1, x0:x1]
        if mode == "multiply":
            c = d * c
        elif mode == "screen":
            c = 1 - (1 - d) * (1 - c)
        self.a[y0:y1, x0:x1] = d * (1 - m) + c * m

    def shadow(self, m: np.ndarray, x: float, y: float, s: dict | None) -> None:
        if not s:
            return
        b, px = s.get("blur", 10) * self.px, self.px
        p = int(b * 2.6) + 2
        q = np.pad(m, p)
        self.put(rgb(s.get("color", "#000000")), draw.glow(q, b), x - p + s.get("dx", 0) * px, y - p + s.get("dy", 4) * px, s.get("k", .35))

    def turn(self, im: np.ndarray | None, m: np.ndarray, deg: float):
        """Rotate a tile about its centre; returns the bigger tile and how far its corner moved."""
        if abs(deg) < .01:
            return im, m, 0.0, 0.0
        h, w = m.shape
        if deg % 90 == 0:
            n = int(-deg // 90) % 4
            im2, m2 = (np.rot90(im, n) if im is not None and im.ndim == 3 else im), np.rot90(m, n)
            return im2, m2, (w - m2.shape[1]) / 2, (h - m2.shape[0]) / 2
        r = np.deg2rad(deg)
        W, H = int(abs(w * np.cos(r)) + abs(h * np.sin(r))) + 4, int(abs(h * np.cos(r)) + abs(w * np.sin(r))) + 4
        M = cv2.getRotationMatrix2D((w / 2 - .5, h / 2 - .5), -deg, 1)
        M[:, 2] += [(W - w) / 2, (H - h) / 2]
        m2 = np.clip(cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_CUBIC), 0, 1)
        im2 = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) if im is not None and im.ndim == 3 else im
        return im2, m2, (w - W) / 2, (h - H) / 2

    def crop(self, L: dict, w: float, h: float) -> tuple[np.ndarray, tuple]:
        """The slot's photo, cover-cropped to w x h pixels around its face or subject. Returns the tile and the mapping (scale, x, y)."""
        i = L.get("slot", 0)
        im, s = self.photo(i), self.saw[i % len(self.saw)]
        H, W = im.shape[:2]
        z = max(w / W, h / H) * L.get("zoom", 1.0)
        if L.get("face") and s["faces"]:                           # come closer until the face is this tall in the frame, but never so close that it turns to mush
            tall = max(f[3] for f in s["faces"]) * H
            z = max(z, min(L["face"] * h / tall, 1.6))
        cw, ch = w / z, h / z
        fx, fy = L.get("focus") or focus(s)
        if L.get("summit") and "focus" not in L:                   # landscapes are placed by their highest point
            p = _ground(b=self, L=L)
            fx, fy = cut.summit(p) if p else (fx, fy)
        ax, ay = L.get("aim", (.5, .42 if s["faces"] or s["people"] else .5))    # where in the frame that point should land
        x = float(np.clip(fx * W - ax * cw, 0, max(0, W - cw)))
        y = float(np.clip(fy * H - ay * ch, 0, max(0, H - ch)))
        return _resample(im, x, y, z, round(w), round(h)), (z, x, y)


def _resample(im: np.ndarray, x: float, y: float, z: float, w: int, h: int) -> np.ndarray:
    """The part of im that starts at x, y, at scale z, as w x h pixels: area averaging down, Lanczos up."""
    H, W = im.shape[:2]
    x0, y0, x1, y1 = int(x), int(y), min(W, int(np.ceil(x + w / z)) + 2), min(H, int(np.ceil(y + h / z)) + 2)
    p = im[max(0, y0):y1, max(0, x0):x1]
    if z < .99:
        q = cv2.resize(p, (max(1, round(p.shape[1] * z)), max(1, round(p.shape[0] * z))), interpolation=cv2.INTER_AREA)
        M = np.float32([[1, 0, -(x - x0) * z], [0, 1, -(y - y0) * z]])
        out = cv2.warpAffine(q, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        k = min(1.0, .22 / z ** .3)
        out = np.clip(out + (out - cv2.GaussianBlur(out, (0, 0), .7)) * k, 0, 1)       # give back what shrinking softens
        return out if out.ndim == im.ndim else out[..., None]
    M = np.float32([[z, 0, (x0 - x) * z + (z - 1) / 2], [0, z, (y0 - y) * z + (z - 1) / 2]])
    return np.clip(cv2.warpAffine(p, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE), 0, 1)


# ---------- layers ----------
@layer
def l_fill(b: Board, L: dict) -> None:
    """A flat or graded area. at: [x, y, w, h] (whole picture if absent); radius, circle, rot, k, mode, worn."""
    x, y, w, h = (v * b.px for v in L.get("at", [0, 0, b.w, b.h]))
    W, H = round(w), round(h)
    m = np.ones((H, W), np.float32) if not L.get("radius") else draw.box((H, W), 0, 0, W, H, L["radius"] * b.px)
    if L.get("circle"):
        m = draw.box((H, W), 0, 0, W, H, min(W, H) / 2)
    c = b.color(L.get("color", "#ffffff"))
    if L.get("to"):                                                # a gradient, straight down or out from a point
        yy, xx = np.mgrid[0:1:H * 1j, 0:1:W * 1j].astype(np.float32)
        if L.get("from"):
            t = np.hypot((xx - L["from"][0]) * W / H, yy - L["from"][1]) / L.get("reach", 1.0)
        else:
            t = yy
        t = look.smooth(t, 0, 1)[..., None]
        c = c * (1 - t) + rgb(L["to"]) * t
    if L.get("fleck"):
        n = draw.speckle(H, W, b.px, 11 + b.seed)[..., None] * L["fleck"]
        c = np.clip(c * (1 + n), 0, 1)
    if L.get("worn"):
        m = draw.worn(m, b.px, L["worn"], 21 + b.seed)
    c2, m, dx, dy = b.turn(c, m, L.get("rot", 0))
    b.shadow(m, x + dx, y + dy, L.get("shadow"))
    b.put(c2, m, x + dx, y + dy, L.get("k", 1), L.get("mode", "normal"))


@layer
def l_photo(b: Board, L: dict) -> None:
    """A photo in a frame. at, slot, focus, zoom, look, rot, shadow, border + border_color, shape: rect | round | circle | half | scallop | torn | poly."""
    px, shape = b.px, L.get("shape", "rect")
    if "at" in L:
        x, y, w, h = L["at"]
    else:                                                          # a polygon: the photo fills its bounding box
        p = np.asarray(L["points"], float)
        (x, y), (w, h) = p.min(0), np.ptp(p, 0)
    if L.get("paper"):                                             # a plain coloured sheet instead of a photo
        H, W = round(h * px), round(w * px)
        im = np.clip(b.color(L["paper"]) * (1 + draw.speckle(H, W, px, 17 + b.seed)[..., None] * .035), 0, 1)
    else:
        im, _ = b.crop(L, w * px, h * px)
        H, W = im.shape[:2]
        im = look.grade(im, b.look(L, im), px, 7 + b.seed + L.get("slot", 0))
        if L.get("wash"):                                          # a sheer colour from the top edge down to nothing, for an empty sky
            top, low, end = L["wash"]
            t = look.smooth(np.arange(H, dtype=np.float32)[:, None, None] / H, 0, end)
            g = rgb(top) * (1 - np.clip(t * 2, 0, 1)) + rgb(low) * np.clip(t * 2, 0, 1)
            im = im * (g * (1 - np.clip(t * 2 - 1, 0, 1)) + np.clip(t * 2 - 1, 0, 1))
    if shape in ("torn", "poly"):
        pad = 14 if shape == "torn" else 26
        pts = [[p[0] - x + pad, p[1] - y + pad] for p in L.get("points", [[x, y], [x + w, y], [x + w, y + h], [x, y + h]])]
        P = round(pad * px)
        size = (H + 2 * P, W + 2 * P)
        tear = L.get("tear", [True] * len(pts))
        paper, ink = draw.torn(pts, tear, size, px, L.get("lip", 9) if shape == "torn" else 0, 31 + b.seed + L.get("seed", L.get("slot", 0)), L.get("rough", 1.0))
        im = cv2.copyMakeBorder(im, P, P, P, P, cv2.BORDER_REFLECT_101)
        X, Y = x * px - P, y * px - P
        if shape == "torn":
            white = draw.lip_shade(paper, px, 41 + b.seed)
            im = white * (1 - ink[..., None]) + im * ink[..., None]
            m = paper
        else:
            m = ink
            if L.get("only"):
                m = m * _land(b, L, w, h, P, size)
            if L.get("fade"):                                      # the lower edge dissolves into the paper, like dust
                m = m * _dissolve(pts, L["fade"], size, px, 51 + b.seed + L.get("slot", 0))
    else:
        r = {"round": L.get("radius", 14) * px, "circle": min(W, H) / 2}.get(shape, 0)
        bd = round(L.get("border", 0) * px)
        m = draw.box((H, W), 0, 0, W, H, r) if r else np.ones((H, W), np.float32)
        if shape == "half":                                        # the left half of a circle
            m = draw.box((H, 2 * W), 0, 0, H, H, H / 2)[:, :W]
        X, Y = x * px, y * px
        if bd or shape == "scallop":
            e = bd
            size = (H + 2 * e, W + 2 * e)
            back = draw.scallop(*size, px, L.get("bump", 5)) if shape == "scallop" else draw.box(size, 0, 0, size[1], size[0], r + e if r else L.get("corner", 0) * px)
            q = np.pad(m, e)[..., None]
            im = rgb(L.get("border_color", "#ffffff")) * (1 - q) + np.pad(im, ((e, e), (e, e), (0, 0))) * q
            m, X, Y = back, X - e, Y - e
    im, m, dx, dy = b.turn(im, m, L.get("rot", 0))
    b.shadow(m, X + dx, Y + dy, L.get("shadow"))
    b.put(im, m, X + dx, Y + dy, L.get("k", 1), L.get("mode", "normal"))


def _ground(b: Board, L: dict) -> Path | None:
    p = b.photos[L.get("slot", 0) % len(b.photos)]
    return (cut.near(p) or cut.land(p)) if L.get("only") == "near" else cut.land(p)


def _land(b: Board, L: dict, w: float, h: float, P: int, size) -> np.ndarray:
    p = _ground(b, L)
    if p is None:
        b.log("  note: no clear ridge or sky line in this photo, so the picture keeps its own sky")
        return np.ones(size, np.float32)
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., 3].astype(np.float32) / 255
    _, (z, x, y) = b.crop(L, w * b.px, h * b.px)
    m = _resample(a, x, y, z, size[1] - 2 * P, size[0] - 2 * P)
    return np.pad(np.squeeze(m), P)


def _dissolve(pts, f: dict, size, px: float, seed: int) -> np.ndarray:
    """1 above the line f["line"] (design units inside the tile), breaking up into grains below it."""
    H, W = size
    line = np.asarray(f["line"], float)
    xs = np.arange(W) / px
    y = np.interp(xs, line[:, 0], line[:, 1])[None] * px
    d = (y - np.arange(H)[:, None]) / px                           # design units above the line
    d = d + look.noise(H, W, 60 * px, seed) * f.get("wave", 7) + look.noise(H, W, 12 * px, seed + 1) * 1.6
    soft = np.clip(d / f.get("soft", 10) + .5, 0, 1).astype(np.float32)
    grit = look.smooth(look.noise(H, W, 1.1 * px, seed + 2) * .8 + look.noise(H, W, .5 * px, seed + 3) * .4 + (soft - .5) * 2.6, -.5, .5)
    return np.clip(soft * .55 + grit * .45, 0, 1) * look.smooth(soft, 0, .25)


@layer
def l_person(b: Board, L: dict) -> None:
    """The person cut out of a photo. at: [centre x, top y], height of the cut-out in design units; look, floor (shadow on the ground), shadow, outline, crop: keep only the top part (0..1)."""
    i = L.get("slot", 0) % len(b.photos)
    p = cut.subject(b.photos[i], L.get("cutter", "model"))
    if p is None:
        raise PhotoError(f"no clear person in {b.photos[i].name}; pick another photo for this spot")
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    im = np.dstack([im[..., 2::-1], im[..., 3]])                   # OpenCV reads blue first
    ys, xs = np.where(im[..., 3] > .5)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    y1 = y0 + round((y1 - y0) * L.get("crop", 1.0))
    pad = max(4, (y1 - y0) // 60)
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(im.shape[1], x1 + pad), min(im.shape[0], y1 + (pad if L.get("crop", 1) == 1 else 0))
    im = im[Y0:Y1, X0:X1]
    z = L["height"] * b.px / (y1 - y0)
    w, h = round(im.shape[1] * z), round(im.shape[0] * z)
    pre = np.dstack([im[..., :3] * im[..., 3:], im[..., 3]])
    pre = _resample(pre, 0, 0, z, w, h)
    m = np.clip(pre[..., 3], 0, 1)
    im = np.clip(pre[..., :3] / np.maximum(m, 1e-3)[..., None], 0, 1)
    im = look.grade(im, b.look(L, im, m), b.px, 9 + b.seed)
    mid = ((x0 + x1) / 2 - X0) * z
    X, Y = L["at"][0] * b.px - mid, L["at"][1] * b.px - (y0 - Y0) * z
    if L.get("floor"):
        _floor(b, m, X, Y, L["floor"])
    if L.get("outline"):
        e = max(1, round(L["outline"] * b.px))
        q = np.pad(m, 2 * e)
        d = cv2.distanceTransform((q < .5).astype(np.uint8), cv2.DIST_L2, 5)
        q = np.clip(e - d + .5, 0, 1)
        b.shadow(q, X - 2 * e, Y - 2 * e, L.get("shadow"))
        b.put(rgb(L.get("outline_color", "#ffffff")), q, X - 2 * e, Y - 2 * e)
    else:
        b.shadow(m, X, Y, L.get("shadow"))
    if L.get("ink"):                                               # printed in one colour: dark parts get the ink, light parts the paper
        t = look.lum(im)[..., None]
        im = rgb(L["ink"][0]) * (1 - t) + rgb(L["ink"][1]) * t
    b.put(im, m, X, Y, L.get("k", 1))


def _floor(b: Board, m: np.ndarray, X: float, Y: float, k: float) -> None:
    """Soft studio shadow: a dark contact line under the shoes, a wide pool around it."""
    h, w = m.shape
    on = m > .5
    low = np.where(on.any(0), h - 1 - on[::-1].argmax(0), -1)
    rows = np.arange(h)[:, None]
    sole = ((rows <= low + 2) & (rows > low - .016 * h) & (low > .84 * h)).astype(np.float32)
    for blur, drop, a in ((5, .002, .85), (17, .006, .75), (60, .012, .85)):
        s = blur * b.px
        p = int(s * 3)
        q = np.clip(draw.glow(np.pad(sole, p), s) * (1 + blur * .045), 0, 1)
        b.put(rgb("#0b0b0c"), q, X - p, Y - p + drop * h, k * a)


@layer
def l_text(b: Board, L: dict) -> None:
    """One or more lines of type (| splits lines). cap: capital height; at: [x, y] of the top; align, fit: width to fill, sx, track, fat, lead, rot, color, stroke + stroke_color, worn, shadow, weight."""
    px, y = b.px, L["at"][1] * b.px
    lines = b.say(L["say"]).split("|")
    for n, s in enumerate(lines):
        marked, s = s, s.replace("*", "") if L.get("accent") else s
        if not s.strip():
            y += L.get("lead", L["cap"] * 1.25) * px
            continue
        cap, sx, kw = L["cap"] * px, L.get("sx", 1.0), {"track": L.get("track", 0), "fat": L.get("fat", 0), "weight": L.get("weight")}
        m = draw.line(s, L.get("font", "helvetica bold"), cap, sx, **kw)
        if L.get("fit"):                                           # grow or shrink sideways to the wanted width
            sx = sx * L["fit"] * px / m.shape[1]
            lim = L.get("most", 1e9)
            if sx > lim:
                sx = lim
            m = draw.line(s, L.get("font", "helvetica bold"), cap, sx, **kw)
        elif L.get("within") and m.shape[1] > L["within"] * px:    # long words get smaller instead of leaving the picture
            cap *= L["within"] * px / m.shape[1]
            m = draw.line(s, L.get("font", "helvetica bold"), cap, sx, **kw)
        if L.get("worn"):
            m = draw.worn(m, px, L["worn"], 61 + n + b.seed)
        st = L.get("stroke", 0) * px
        if st:
            e = int(np.ceil(st)) + 2
            q = np.pad(m, e)
            d = cv2.distanceTransform((q < .5).astype(np.uint8), cv2.DIST_L2, 5)
            back = np.maximum(np.clip(st - d + .5, 0, 1), q)
        turn = L.get("rot", 0)
        c, m2, dx, dy = b.turn(None, m, turn)
        w = m.shape[1] if turn == 0 else m2.shape[1]
        x = L["at"][0] * px - {"left": 0, "center": w / 2, "right": w}[L.get("align", "left")] + (L.get("step", 0) * n * px)
        b.shadow(m2, x, y, L.get("shadow"))
        if st:
            _, back, _, _ = b.turn(None, back, turn)
            b.put(rgb(L.get("stroke_color", "#ffffff")), back, x - e, y - e, L.get("k", 1))
        ink = rgb(L.get("color", "#111111"))
        if marked != s and turn == 0:                              # *words between stars* take the accent colour
            f = L.get("font", "helvetica bold")
            wide = lambda q: draw.line(q, f, cap, sx, **kw).shape[1] if q.strip() else 0
            ink, done = np.broadcast_to(ink, (*m2.shape, 3)).copy(), ""
            for i, part in enumerate(marked.split("*")):
                if i % 2 and part:
                    gap = round(.14 * cap)                         # the change of colour falls in the space between the words
                    ink[:, wide(done.rstrip()) + gap if done.strip() else 0:wide(done + part) + gap] = rgb(L["accent"])
                done += part
        b.put(ink, m2, x, y, L.get("k", 1), L.get("mode", "normal"))
        y += L.get("lead", L["cap"] * 1.25) * px


@layer
def l_para(b: Board, L: dict) -> None:
    """A small justified text block. at: [x, y, width]; cap, lead, font, weight, color."""
    x, y, w = (v * b.px for v in L["at"][:3])
    m = draw.para(b.say(L["say"]), L.get("font", "inter"), L["cap"] * b.px, w, L["lead"] * b.px, L.get("weight"), L.get("justify", True))
    b.put(rgb(L.get("color", "#111111")), m, x, y, L.get("k", 1))


@layer
def l_crumple(b: Board, L: dict) -> None:
    """Crushed-paper light over an area. k: strength."""
    x, y, w, h = (round(v * b.px) for v in L.get("at", [0, 0, b.w, b.h]))
    n = draw.crumple(h, w, b.px, 3 + b.seed) * L.get("k", .03) + draw.speckle(h, w, b.px, 5)[:h, :w] * L.get("fleck", .008)
    a = b.a[y:y + h, x:x + w]
    a *= 1 + n[:len(a), :a.shape[1], None]


@layer
def l_light(b: Board, L: dict) -> None:
    """Uneven light on paper: darker corners and one soft slanted shadow. k, corner, band: [x, width, slant]."""
    yy, xx = np.mgrid[0:b.h:b.H * 1j, 0:b.w:b.W * 1j].astype(np.float32)
    d = np.zeros((b.H, b.W), np.float32)
    if L.get("band"):
        x, w, s = L["band"]
        t = (xx - x - (yy - b.h / 2) * s) / w
        d += np.exp(-t * t * 2) * L.get("k", .12) * look.smooth(1 - np.abs(yy / b.h - L.get("mid", .5)) / L.get("tall", .5), 0, 1)
    r = np.hypot(xx / b.w - .5, (yy / b.h - .5) * 1.05) * 2
    d += look.smooth(r, .75, 1.45) * L.get("corner", .10)
    b.a *= 1 - d[..., None] * np.float32([.92, 1.0, 1.12])


@layer
def l_dust(b: Board, L: dict) -> None:
    """Tiny dark crumbs and light hairs. n, area: [x, y, w, h], color."""
    rng = np.random.default_rng(71 + b.seed + L.get("seed", 0))
    x, y, w, h = L.get("area", [0, 0, b.w, b.h])
    c = rgb(L.get("color", "#4a3a2a"))
    for _ in range(L.get("n", 60)):
        s = b.px * rng.gamma(1.6, .55) * L.get("size", 1)
        q = int(s * 4) + 4
        yy, xx = np.mgrid[-q:q + 1, -q:q + 1]
        t = rng.uniform(0, np.pi)
        u, v = xx * np.cos(t) + yy * np.sin(t), (-xx * np.sin(t) + yy * np.cos(t)) * rng.uniform(1.2, 2.6)
        wob = 1 + .28 * np.sin(3 * np.arctan2(v, u) + rng.uniform(0, 6))
        b.put(c, np.clip(s * wob - np.hypot(u, v) + .5, 0, 1).astype(np.float32), (x + rng.random() * w) * b.px - q, (y + rng.random() * h) * b.px - q, rng.uniform(.35, .9) * L.get("k", 1))


@layer
def l_scribble(b: Board, L: dict) -> None:
    """A hand-drawn line. points, width, color."""
    p = np.asarray(L["points"], float)
    e = L.get("width", 8) + 4
    x, y = p.min(0) - e - 20
    w, h = np.ptp(p, 0) + 2 * e + 40
    m = draw.curve(p - [x, y], (round(h * b.px), round(w * b.px)), b.px, L.get("width", 8))
    b.shadow(m, x * b.px, y * b.px, L.get("shadow"))
    b.put(rgb(L.get("color", "#ff2f63")), m, x * b.px, y * b.px)


@layer
def l_sticker(b: Board, L: dict) -> None:
    """A cut-out picture from library/. file, at: [centre x, centre y], height, rot, flip, tint, shadow."""
    p = Path(L["file"]) if Path(L["file"]).is_absolute() else ROOT / "library" / L["file"]
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim < 3 or im.shape[2] < 4:
        b.log(f"  note: {p.name} is missing in library/, so this piece is left out")
        return
    im = im[:, ::-1] if L.get("flip") else im
    im = im.astype(np.float32) / 255
    ys, xs = np.where(im[..., 3] > .1)
    im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    pre = np.dstack([im[..., 2::-1] * im[..., 3:], im[..., 3]])
    z = L["height"] * b.px / im.shape[0]
    pre = _resample(pre, 0, 0, z, round(im.shape[1] * z), round(im.shape[0] * z))
    m = pre[..., 3].copy()
    c, m, dx, dy = b.turn(np.clip(pre[..., :3] / np.maximum(m, 1e-3)[..., None], 0, 1), m, L.get("rot", 0))
    if L.get("look"):
        c = look.grade(c, L["look"], b.px)
    x, y = L["at"][0] * b.px - m.shape[1] / 2, L["at"][1] * b.px - m.shape[0] / 2
    b.shadow(m, x, y, L.get("shadow"))
    b.put(c, m, x, y)


@layer
def l_swatches(b: Board, L: dict) -> None:
    """Colour chips taken from the photos in use. at: [x, y], n, size, step."""
    cs = [b.color(f"@{i}") for i in range(min(8, L.get("n", 8)))]
    x, y = L["at"]
    for i, c in enumerate(cs):
        s = L["size"] * b.px
        b.put(rgb(c), np.ones((round(s), round(s)), np.float32), (x + i * L["step"]) * b.px, y * b.px)


@layer
def l_stamp(b: Board, L: dict) -> None:
    """A rubber stamp: double rounded frame, small marks and three lines of words. at: [x, y, w, h], rot, color, lines."""
    px = b.px
    x, y, w, h = (v * px for v in L["at"])
    W, H = round(w), round(h)
    ring = lambda i, t, r: draw.box((H, W), i, i, W - 2 * i, H - 2 * i, r) - draw.box((H, W), i + t, i + t, W - 2 * (i + t), H - 2 * (i + t), max(1, r - t))
    m = np.maximum(ring(0, 3.6 * px, 20 * px), ring(9 * px, 1.5 * px, 13 * px))
    def add(q, qx, qy):
        qx, qy = round(qx), round(qy)
        t = m[qy:qy + q.shape[0], qx:qx + q.shape[1]]
        t[:] = np.maximum(t, q[:t.shape[0], :t.shape[1]])
    say = [b.say(s) for s in L.get("lines", ["", "", ""])]
    r, cx, cy = 17 * px, 44 * px, 42 * px                          # dotted ring with a needle
    for i in range(18):
        t = i / 18 * 2 * np.pi
        add(draw.box((round(6 * px),) * 2, .5 * px, .5 * px, 4 * px, 4 * px, 2 * px), cx + r * np.cos(t) - 3 * px, cy + r * np.sin(t) - 3 * px)
    add(draw.curve([[4, 15], [9, 3], [14, 15]], (round(20 * px), round(20 * px)), px, 1.7), cx - 9 * px, cy - 10 * px)
    f = np.zeros((round(34 * px), round(64 * px)), np.float32)     # a small framed box with waves
    f = np.maximum(f, draw.box(f.shape, 0, 0, f.shape[1], f.shape[0], 1) - draw.box(f.shape, 1.6 * px, 1.6 * px, f.shape[1] - 3.2 * px, f.shape[0] - 3.2 * px, 1))
    for k in range(4):
        f = np.maximum(f, draw.curve([[28, 7 + k * 6], [36, 5 + k * 6], [44, 9 + k * 6], [54, 6 + k * 6]], f.shape, px, 1.4))
    add(f, w - 132 * px, 26 * px)
    if say[0]:
        q = draw.line(say[0], "futura", 21 * px, 1.0, .10)
        add(q, max(20 * px, (w - q.shape[1]) / 2), h * .44)
    d = np.zeros((round(48 * px), round(48 * px)), np.float32)     # a way-out arrow
    d = np.maximum(d, draw.curve([[18, 13], [18, 5], [42, 5], [42, 43], [18, 43], [18, 35]], d.shape, px, 1.8))
    d = np.maximum(np.maximum(d, draw.curve([[4, 24], [28, 24]], d.shape, px, 1.8)), draw.curve([[11, 17], [4, 24], [11, 31]], d.shape, px, 1.8))
    add(d, 24 * px, h - 66 * px)
    if say[1]:
        q = draw.line(say[1], "futura", 12 * px, 1.0, .16)
        lim = w - 104 * px
        q = q if q.shape[1] <= lim else draw.line(say[1], "futura", 12 * px * lim / q.shape[1], 1.0, .16)
        add(q, 84 * px, h - 46 * px)
    m = draw.worn(m, px, .9, 81 + b.seed)
    _, m, dx, dy = b.turn(None, m, L.get("rot", 0))
    b.put(rgb(L.get("color", "#ffffff")), m, x + dx, y + dy, L.get("k", .95))


@layer
def l_icon(b: Board, L: dict) -> None:
    """A thin round globe or a mountain sign. at: [centre x, centre y], r, width, kind: globe | peak."""
    px, r, t = b.px, L["r"], L.get("width", 1.4)
    n = round((2 * r + 6) * px)
    c = n / px / 2
    ang = np.linspace(0, 2 * np.pi, 41)
    m = draw.curve(np.c_[c + r * np.cos(ang), c + r * np.sin(ang)], (n, n), px, t)
    if L.get("kind", "globe") == "globe":
        arcs = [np.c_[c + r * .45 * np.cos(ang), c + r * np.sin(ang)], [[c, c - r], [c, c + r]], [[c - r, c], [c + r, c]]] + [[[c - r * .84, c + s * r * .52], [c, c + s * r * .52], [c + r * .84, c + s * r * .52]] for s in (-1, 1)]
    else:
        arcs = [[[c - r * .72, c + r * .45], [c - r * .15, c - r * .45], [c + r * .2, c + r * .1], [c + r * .38, c - r * .12], [c + r * .74, c + r * .45]]]
    for q in arcs:
        m = np.maximum(m, draw.curve(q, (n, n), px, t))
    b.put(rgb(L.get("color", "#ffffff")), m, L["at"][0] * px - n / 2, L["at"][1] * px - n / 2)


@layer
def l_film(b: Board, L: dict) -> None:
    """A 35mm frame scanned with its edges: holes, amber edge print, the photo in the middle. Measured on a real scan."""
    px, W, H = b.px, b.W, b.H
    k = b.w / 1052                                                 # the studied scan was 1052 wide
    u = px * k
    b.a[:] = rgb("#030302")
    x0, y0, x1, y1 = 133 * u, 28 * u, W - 148 * u, H - 22 * u
    im, _ = b.crop(L, x1 - x0, y1 - y0)
    im = look.grade(im, b.look(L, im, "daylight film"), u, 7 + b.seed)
    h, w = im.shape[:2]
    edge = look.noise(h, w, 120 * u, 3 + b.seed) * .9 + look.noise(h, w, 26 * u, 4 + b.seed) * .42 + look.noise(h, w, 6 * u, 5 + b.seed) * .22     # the gate's edge is never straight
    yy, xx = np.ogrid[:h, :w]
    d = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) / u
    corner = np.hypot(np.maximum(9 - np.minimum(xx, w - 1 - xx) / u, 0), np.maximum(9 - np.minimum(yy, h - 1 - yy) / u, 0))
    d = np.where(corner > 0, np.minimum(d, 9 - corner), d) - 1.2 + edge
    m = np.clip(d * 1.6, 0, 1).astype(np.float32)
    im = im * (1 - .5 * np.exp(-np.maximum(d, 0) / 1.6)[..., None] * np.float32([.55, .9, 1.25]))
    halo = draw.glow(np.pad(m, round(30 * u)), 10 * u)
    b.put(rgb("#3a1208"), halo, x0 - 30 * u, y0 - 30 * u, .30)
    b.put(im, m, x0, y0)
    amber = np.zeros((H, W), np.float32)
    def ink(q, x, y):
        x, y = round(x), round(y)
        sy, sx = max(0, -y), max(0, -x)
        t = amber[max(0, y):max(0, y + q.shape[0]), max(0, x):max(0, x + q.shape[1])]
        t[:] = np.maximum(t, q[sy:sy + t.shape[0], sx:sx + t.shape[1]])
    n0, y = int(L.get("number", 12)), 80 * u
    rng = np.random.default_rng(5 + b.seed)
    mark = lambda s, cap: np.rot90(draw.line(s, "helvetica bold", cap * u, 1.34, .05), -1)
    half = False
    y = -470 * u + 80 * u
    while y < H:                                                   # frame number, solid block, then a bar code, again and again
        q = mark(f"{n0}{'A' if half else ''}", 29)
        ink(q, 1.5 * u, y)
        y2 = y + max(q.shape[0], 66 * u) + 17 * u
        ink(np.ones((round(64 * u), round(45 * u)), np.float32), 0, y2)
        y2 += 77 * u
        while y2 < y + 470 * u - 24 * u:
            t = rng.choice([6, 6, 12, 12, 19])
            ink(np.ones((round(t * u), round((45 if rng.random() < .7 else 33) * u)), np.float32), 0, y2)
            y2 += (t + rng.choice([6, 6, 12])) * u
        y += 470 * u
        n0, half = (n0, True) if not half else (n0 + 1, False)
    name = b.say(L.get("stock", "$stock"))
    q = mark(name, 27)
    gap = 470 * u
    y = -.42 * q.shape[0]
    while y < H:
        ink(q, W - 24 * u, y)
        num = mark(str(n0 - 1), 27)
        ink(num, W - 24 * u, y + q.shape[0] + gap * .52)
        y += q.shape[0] + gap * 1.25
    holes = np.zeros((H, W), np.float32)
    pitch, hw, hh = 150.7 * u, 90 * u, 66 * u
    for x in (34 * u, W - 127 * u):
        y = -14.5 * u
        while y < H:
            X, Y = int(x) - 2, int(y) - 2
            s = (int(hh) + 6, int(hw) + 6)
            q = draw.box(s, x - X, y - Y, hw, hh, 17 * u)
            sy = max(0, -Y)
            t = holes[max(0, Y):max(0, Y + s[0]), X:X + s[1]]
            t[:] = np.maximum(t, q[sy:sy + t.shape[0], :t.shape[1]])
            y += pitch
    amber *= 1 - holes
    tone = np.clip(rgb("#f0b344") * (1 + look.noise(H, W, 2.4 * u, 8)[..., None] * .10), 0, 1)
    b.a[:] = 1 - (1 - b.a) * (1 - draw.glow(amber, 3.2 * u)[..., None] * rgb("#7a2c04") * .55)
    b.put(tone, np.clip(cv2.GaussianBlur(amber, (0, 0), .55 * u), 0, 1), 0, 0)
    yy = np.arange(H)[:, None] / u
    rim = np.clip(cv2.GaussianBlur(holes, (0, 0), .8 * u) * (1 - cv2.erode(holes, np.ones((3, 3), np.uint8), iterations=max(1, round(1.2 * u)))) * 2.0, 0, 1)
    gy = np.abs(cv2.Sobel(cv2.GaussianBlur(holes, (0, 0), 1.6 * u), cv2.CV_32F, 0, 1, ksize=3))
    gy = np.clip(gy / (gy.max() + 1e-6), 0, 1)                     # light leaks in along the short way: the flat sides glow more
    out = np.clip(cv2.GaussianBlur(holes, (0, 0), 3.4 * u) - holes, 0, 1) * gy
    b.a[:] = 1 - (1 - b.a) * (1 - np.clip(rim[..., None] * (rgb("#43300f") * .8 + gy[..., None] ** 2 * rgb("#c9d24a") * .62) + out[..., None] * rgb("#3f9a10") * 1.7, 0, 1))
    b.put(rgb("#020202"), np.clip(cv2.erode(holes, np.ones((3, 3), np.uint8), iterations=max(1, round(1.4 * u))), 0, 1), 0, 0)
    b.a += look.noise(H, W, 1.6 * u, 6)[..., None] * .004
    for _ in range(26):                                            # dust from the scanner glass
        s, X, Y = rng.gamma(1.3, .45) * u, rng.random() * W, rng.random() * H
        q = int(s * 2) + 2
        yy, xx = np.mgrid[-q:q + 1, -q:q + 1]
        b.put(rgb("#d9d6cc"), np.clip(s - np.hypot(xx, yy * rng.uniform(1, 2.4)) + .5, 0, 1).astype(np.float32), X, Y, .35)


# ---------- other shapes, and the whole picture ----------
_WHOLE = {"fill", "photo", "crumple", "light", "dust"}


def reshape(recipe: dict, shape: str) -> dict:
    """The same design in another format. pad: the design keeps its proportions and the background grows; stretch: areas follow the new height, type and people keep their proportions."""
    r = copy.deepcopy(recipe)
    if shape in ("", "own", r.get("shape")):
        return r
    if shape not in SHAPES:
        raise PhotoError(f"unknown shape {shape}; use {', '.join(SHAPES)}")
    w, h = r["size"]
    a, c = SHAPES[shape]
    nh = round(w * c / a)
    if abs(nh - h) < 2:
        return r
    r["size"], r["shape"] = [w, nh], shape
    k = nh / h
    for L in r["layers"]:
        kind = L["type"]
        if r.get("fit") == "pad":
            z = min(1.0, k)
            x = L["at"][0] if "at" in L else min(p[0] for p in L.get("points") or L.get("quad") or [[0]])
            i = min(r.get("slides", 1) - 1, max(0, int(x // w)))    # shrinks towards the middle of its own slide
            ox, oy = w * (1 - z) * (i + .5), (nh - h * z) / 2
            if kind in ("film", "light", "crumple") or L.get("bleed") or (kind in ("fill", "dust") and "at" not in L and "area" not in L):
                if kind == "fill" and L.get("at", [0, 1])[1] <= 0:  # the ground of one slide grows with it
                    L["at"][3] = nh
                continue
            if kind == "person" and L["at"][1] + L["height"] >= h - 4:                     # cut off by the lower edge: stays there
                oy *= 2
            _scale(L, z, z, ox, oy)
            for key in ("cap", "lead", "height", "fit", "within", "size", "step", "border", "r", "width", "lip", "radius", "gap", "thick", "lean"):
                if isinstance(L.get(key), (int, float)):
                    L[key] *= z
        else:
            z = min(1.0, k) if kind not in _WHOLE else 1
            if kind == "person":
                room = L["height"] * z
                L["at"][1] = nh - (h - L["at"][1] - L["height"]) * min(1, k) - room if L.get("stand", True) else L["at"][1] * k
                L["height"] = room
            elif kind == "text" and L.get("hold"):                 # stays at its distance from the top or the bottom
                L["at"][1] = L["at"][1] if L["hold"] == "top" else nh - (h - L["at"][1])
            elif kind in _WHOLE:
                _scale(L, 1, k, 0, 0)
            else:
                _scale(L, 1, k, 0, 0, size=False)
            if kind in ("text", "para", "stars", "stamp", "icon") and not L.get("hold"):   # less height: smaller type, so lines do not run into each other
                for key in ("cap", "lead", "within", "step", "r", "gap"):
                    if isinstance(L.get(key), (int, float)):
                        L[key] *= z
    return r


def _scale(L: dict, kx: float, ky: float, ox: float, oy: float, size: bool = True) -> None:
    for key in ("at", "area"):
        if key in L:
            v = L[key]
            v[0], v[1] = v[0] * kx + ox, v[1] * ky + oy
            if len(v) > 2 and size:
                v[2] *= kx
            if len(v) > 3 and size:
                v[3] *= ky
    if "quad" in L:
        L["quad"] = [[x * kx + ox, y * ky + oy] for x, y in L["quad"]]
    if "points" in L:
        if size:
            L["points"] = [[x * kx + ox, y * ky + oy] for x, y in L["points"]]
        else:                                                      # a drawn line moves, but is not stretched
            my = float(np.mean([p[1] for p in L["points"]]))
            L["points"] = [[x, y + my * (ky - 1)] for x, y in L["points"]]
    if "fade" in L:
        L["fade"]["line"] = [[x * kx, y * ky] for x, y in L["fade"]["line"]]


@layer
def l_stars(b: Board, L: dict) -> None:
    """A row of five-pointed stars. at: [x, y] of the first centre, n, r, gap, color."""
    r, a = L["r"] * b.px, np.arange(10) * np.pi / 5 - np.pi / 2
    n = int(2 * r) + 5
    p = np.stack([np.cos(a), np.sin(a)], 1) * np.where(np.arange(10) % 2, .40, 1)[:, None] * r + n / 2
    m = np.zeros((n, n), np.uint8)
    cv2.fillPoly(m, [np.round(p * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    for i in range(L.get("n", 5)):
        b.put(rgb(L.get("color", "#111111")), m.astype(np.float32) / 255, (L["at"][0] + i * L["gap"]) * b.px - n / 2, L["at"][1] * b.px - n / 2)


@layer
def l_page(b: Board, L: dict) -> None:
    """A finished slide lying in the picture as a printed magazine. slide: which one (painted earlier), quad: its four corners from top left, clockwise; thick: height of the paper block."""
    w, h = b.r["size"][0] * b.px, b.r["size"][1] * b.px
    x = (L["slide"] - 1) * w
    tall = min(h, w * L.get("ratio", 9))                           # in a taller format the magazine keeps its own proportions
    page = b.a[round((h - tall) / 2):round((h + tall) / 2), round(x):round(x + w)].copy()
    q = np.float32(L["quad"]) * b.px
    pad = 60 * b.px
    o = np.maximum(q.min(0) - pad, 0).astype(int)
    size = tuple(int(v) for v in np.minimum(q.max(0) + pad, [L.get("until", b.w) * b.px, b.H]) - o)
    q = np.float32(q - o)
    big = 2 if np.linalg.norm(q[1] - q[0]) < page.shape[1] * .75 else 1
    if big == 2:                                                   # shrink first, so small print stays clean
        k = float(np.linalg.norm(q[1] - q[0]) * 1.5 / page.shape[1])
        page = cv2.resize(page, None, fx=min(1, k), fy=min(1, k), interpolation=cv2.INTER_AREA)
    H, W = page.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]), q)
    hull = lambda pts: cv2.fillPoly(np.zeros((size[1], size[0]), np.uint8), [np.round(np.float32(pts) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4).astype(np.float32) / 255
    m, t = hull(q), np.float32([L.get("lean", 0), L.get("thick", 0)]) * b.px
    under = np.maximum.reduce([hull([q[3], q[2], q[2] + t, q[3] + t]), hull([q[0], q[3], q[3] + t, q[0] + t]), hull(q + t)])
    b.shadow(np.maximum(m, under), *o, L.get("shadow"))
    along = np.linspace(0, 1, size[0], dtype=np.float32)[None, :, None]
    b.put(np.broadcast_to(rgb("#8d8a88") * (1.05 - .45 * along), (size[1], size[0], 3)).astype(np.float32), under, *o)
    im = cv2.warpPerspective(page, M, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    b.put(np.clip(im, 0, 1), m, *o)


def paint(recipe: dict, photos: list[Path], px: float, cache: Path, words: dict | None = None, seed: int = 0, log=print) -> np.ndarray:
    """Every layer, then the finish. Returns one wide picture; slides are cut from it."""
    w = {"year": datetime.date.today().year, "date": datetime.date.today().strftime("%d.%m.%Y"), **recipe.get("words", {}), **(words or {})}
    b = Board(recipe, photos, px, cache, w, seed, log)
    for L in recipe["layers"]:
        if any(str(w.get(k)) != str(v) for k, v in L.get("if", {}).items()):
            continue
        if L["type"] not in KINDS:
            raise PhotoError(f"unknown layer type {L['type']}; use {', '.join(KINDS)}")
        b.end = round(L["until"] * px) if "until" in L else 0      # a layer that must not run into the next slide
        KINDS[L["type"]](b, L)
    f = recipe.get("finish", {})
    if f:
        b.a = look.grade(b.a, f, px, 90 + seed)
    return np.clip(b.a, 0, 1)
