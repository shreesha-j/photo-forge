"""Ethereal: a figure on black, a two-colour gradient map, glowing inverted hair, a soft floor, a small title, dust.

Studied from a reel by Charles Liu (@charles.unemployed). Every step is an operation Photoshop has too (invert, screen,
overlay, gradient map), so psd.py can build the same picture there from live layers."""
from __future__ import annotations

import base64
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from . import cut, draw, look
from .effects import blur, crisp, even, mix, noise, place, ramp
from .look import smooth
from .pics import PhotoError, files, load, ready, save, see

ROOT = Path(__file__).resolve().parent.parent

# Gradient maps, measured in the reel: brightness 0..1 -> colour. The second one lies on top of the first.
BASE = ((0, "#1b1e20"), (.05, "#342846"), (.20, "#453164"), (.33, "#533c77"), (.47, "#65518c"), (.61, "#897faf"), (.75, "#b4afcf"), (1, "#dcd8ee"))
TONES = {
    "teal": ((0, "#1b1e20"), (.115, "#1b1e20"), (.165, "#3e2a50"), (.21, "#493161"), (.26, "#495277"), (.305, "#3d6e7f"), (.35, "#508183"), (.40, "#688c85"), (.45, "#7c9286"), (.54, "#9d9a85"), (.65, "#afa084"), (.80, "#b8a486"), (1, "#c4b190")),
    "violet": None,                                                # the first map alone
    "ember": ((0, "#1d1a19"), (.115, "#1d1a19"), (.165, "#4a1420"), (.21, "#6e1a22"), (.26, "#96291f"), (.305, "#b8431f"), (.36, "#cf6428"), (.45, "#dc8a44"), (.56, "#e6b070"), (.70, "#edcb98"), (1, "#f4e3c4")),
    "rose": ((0, "#1b1b22"), (.115, "#1b1b22"), (.165, "#1f2c5c"), (.21, "#2f3a80"), (.26, "#5a448f"), (.305, "#8c4d92"), (.36, "#b75d8c"), (.45, "#d27f92"), (.56, "#dfa3a4"), (.70, "#e8c3ba"), (1, "#f3e2d8")),
    "moss": ((0, "#191d1a"), (.115, "#191d1a"), (.165, "#1b3a3a"), (.21, "#1f4d42"), (.26, "#33643f"), (.305, "#567a3c"), (.36, "#7f8f45"), (.45, "#a3a35a"), (.56, "#bfb679"), (.70, "#d3c99a"), (1, "#e8e2c4")),
    "ice": ((0, "#181c22"), (.115, "#181c22"), (.165, "#16305a"), (.21, "#1b4378"), (.26, "#285f95"), (.305, "#3f7dab"), (.36, "#639bbd"), (.45, "#8db7cb"), (.56, "#b0cdd6"), (.70, "#cddfe2"), (1, "#eaf1ef")),
}
WORDS = (("SLOW LIGHT", "ONE MORE"), ("FAR FROM HERE", "PART TWO"), ("SOFT NOISE", "LATE SHOW"), ("NO SIGNAL", "ROOM NINE"), ("LONG WAY UP", "DAY ONE"), ("HALF ASLEEP", "SIDE B"))


# ---------- the hair (or hat) ----------
def landmarks(jpg: Path) -> list[dict]:
    """Face outline and brows as points 0..1 (Apple Vision, offline), next to the photo as a small file."""
    j = jpg.with_name(jpg.stem + "_face.json")
    if not j.exists():
        r = subprocess.run(["osascript", "-l", "JavaScript", str(ROOT / "tools" / "face.js"), str(jpg)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        rows = [t for t in r.stdout.splitlines() if t.startswith("{")]
        if not rows:
            return []
        j.write_text(rows[-1])
    out = []
    for f in json.loads(j.read_text())["faces"]:
        x, y, w, h = f["box"]
        one = {"box": f["box"]}
        for n in ("leftEyebrow", "rightEyebrow", "faceContour"):
            if n in f:
                q = np.frombuffer(base64.b64decode(f[n]), np.float64).reshape(-1, 2)
                one[n] = np.stack([x + q[:, 0] * w, y + (1 - q[:, 1]) * h], 1)
        out.append(one)
    return out


def _hair_of(a: np.ndarray, m: np.ndarray, f: list[float], marks: dict | None = None) -> np.ndarray:
    """Soft mask of the hair or hat on one head, 0..1. The face outline is surely skin, the top of the head surely hair;
    between them the strongest edge decides (watershed), which is the hairline or the brim and not a shadow."""
    H, W = m.shape
    fx, fy, fw, fh = f[0] * W, f[1] * H, f[2] * W, f[3] * H
    x0, x1 = max(0, int(fx - 1.3 * fw)), min(W, int(fx + 2.3 * fw))
    y0, y1 = max(0, int(fy - 1.3 * fh)), min(H, int(fy + 2.6 * fh))
    k = min(1.0, 200 / fw)
    size = (max(8, int((x1 - x0) * k)), max(8, int((y1 - y0) * k)))
    shrink = cv2.INTER_AREA
    c, s = cv2.resize(a[y0:y1, x0:x1], size, interpolation=shrink), cv2.resize(m[y0:y1, x0:x1], size, interpolation=shrink)
    yy, xx = np.mgrid[:size[1], :size[0]].astype(np.float32)
    X, Y = (xx / k + x0 - fx) / fw, (yy / k + y0 - fy) / fh        # 0..1 = inside the face box
    none = np.zeros((H, W), np.float32)
    # the face below the brows
    face = np.zeros(s.shape, np.uint8)
    if marks and "faceContour" in marks and "leftEyebrow" in marks and "rightEyebrow" in marks:
        q = np.concatenate([marks["faceContour"], marks["leftEyebrow"], marks["rightEyebrow"]]) * (W, H)
        q = (q - (x0, y0)) * k
        mid = q.mean(0)
        cv2.fillConvexPoly(face, cv2.convexHull(np.round(mid + (q - mid) * .93).astype(np.int32)), 1)
        brow = float(np.concatenate([marks["leftEyebrow"], marks["rightEyebrow"]])[:, 1].min() * H - fy) / fh
    else:
        face[(((X - .5) / .38) ** 2 + ((Y - .60) / .42) ** 2 < 1) & (Y > .24)] = 1
        brow = .22
    rows = np.where((s > .6).sum(1) > 3)[0]
    if not len(rows) or not face.any():
        return none
    top = float(Y[rows[0], 0])
    crown = (s > .8) & (np.abs(X - .5) < .6) & (Y > top + .03) & (Y < min(top + .20, brow - .22))
    if crown.sum() < 12:
        return none
    lab = cv2.cvtColor(cv2.bilateralFilter(c.astype(np.float32), 0, .08, 3), cv2.COLOR_RGB2LAB)
    cv2.setRNGSeed(3)
    kinds = lambda z: cv2.kmeans(lab[z].reshape(-1, 3), min(3, int(z.sum())), None, (3, 20, .5), 2, cv2.KMEANS_PP_CENTERS)[2]
    near = lambda q: np.min([np.linalg.norm(lab - v, axis=2) for v in q], 0)
    ds, dc = near(kinds(face > 0)), near(kinds(crown))
    beside = (np.abs(X - .5) > .5) & (face == 0)
    skin = float(np.median(lab[..., 0][face > 0]))
    side = beside & (Y > .60) & (Y < 1.0) & (s > .6)
    long = side.sum() > 60 and ((dc < ds) & (dc < 22))[side].mean() > .5
    sure = np.zeros(s.shape, np.int32)
    sure[crown] = 3
    sure[(dc < ds * .5) & (dc < 14) & (s > .7) & (face == 0) & (Y < (1.5 if long else .35)) & (beside | (Y < brow - .30))] = 3
    around = cv2.dilate(face, np.ones((3, 3), np.uint8), iterations=max(1, int(.05 * fh * k)))
    sure[(dc < ds * .36) & (dc < 18) & (s > .7) & ((around == 0) | (Y < brow - .03)) & (Y < .60)] = 3     # the same cloth or hair further down: brims, flaps
    sure[(lab[..., 0] < skin * .22) & (s > .7) & (around == 0) & (Y < .55)] = 3      # far darker than any skin: a lining, a dark brim
    high = (Y < min(top + .42, brow - .34)) | (beside & (Y < brow - .12))
    sure[(s > .8) & (Y > top + .03) & high & (ds > (dc * .5 if skin > 30 else 6))] = 3      # a cap in the colour of skin: high up, only clear skin is skin
    sure[(ds < dc * .5) & (ds < 12) & (s > .7) & (Y > brow - .32) & (np.abs(X - .5) < .42) & (cv2.dilate(face, np.ones((3, 3), np.uint8), iterations=max(1, int(.10 * fh * k))) > 0)] = 2
    sure[face > 0] = 2
    sure[(np.abs(X - .5) < .28) & (Y > .95)] = 2
    sure[(Y > (1.25 if long else .95)) & (~long | (dc > 26)) & (s > .5)] = 2
    sure[Y > 2.2] = 2
    sure[s < .35] = 1
    c8 = np.clip(lab * np.float32([2.55, 1.6, 1.6]) + np.float32([0, 128, 128]), 0, 255).astype(np.uint8)
    cv2.watershed(c8, sure)
    g = (sure == 3).astype(np.uint8)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    g = cv2.dilate(g, np.ones((3, 3), np.uint8)) * (s > .02)
    rim = cv2.dilate(g, np.ones((13, 13), np.uint8)) * ((s < .6) & (s > .01)) * (face == 0)      # the loose hairs at the outside belong to it
    g = cv2.GaussianBlur(np.maximum(g, rim).astype(np.float32), (0, 0), 1.3)
    big = np.clip(cv2.resize(g, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC), 0, 1)
    fine = cut.guided(look.lum(a[y0:y1, x0:x1]).astype(np.float32), big, max(2, int(fw * .02)), 2e-3)
    out = none
    out[y0:y1, x0:x1] = np.clip((fine - .2) / .55, 0, 1)
    return out


def hair_mask(a: np.ndarray, m: np.ndarray, faces: list, marks: list | None = None) -> np.ndarray:
    H, W = m.shape
    out = np.zeros((H, W), np.float32)
    good = [f for f in faces if f[2] > .45 * faces[0][2] and m[min(H - 1, int((f[1] + f[3] / 2) * H)), min(W - 1, int((f[0] + f[2] / 2) * W))] > .5]
    for f in good:
        mine = min(marks or [], key=lambda q: abs(q["box"][0] - f[0]) + abs(q["box"][1] - f[1]), default=None)
        out = np.maximum(out, _hair_of(a, m, f, mine))
    if out.max() < .5:                                             # seen from behind: the head is what lies above the neck
        ys = np.where((m > .5).sum(1) > W * .004)[0]
        if not len(ys):
            return out
        t, b = ys[0], ys[-1]
        wide = np.array([(m[y] > .5).sum() for y in range(t, t + max(8, int((b - t) * .30)))], np.float32)
        wide = blur(np.repeat(wide[:, None], 3, 1), max(1, len(wide) * .02))[:, 1]
        q = len(wide) // 4                                         # the head's width; below it the shoulders begin
        full = np.maximum.accumulate(wide)[np.minimum(np.arange(len(wide)), max(q, int(.4 * len(wide))))]
        thin = np.where(np.diff(wide[q:]) < 0)[0]                  # a neck: it gets narrower first
        past = np.where(wide[q:] > (full[q:] * 1.10 if len(thin) < 3 else full[q:] * 1.02))[0]
        neck = q + int(past[0]) if len(past) else len(wide) // 2
        yy = np.arange(H, dtype=np.float32)[:, None]
        out = m * (1 - smooth(yy, t + neck * .92, t + neck * 1.08 + 2))
    return out


# ---------- laying the figure on the poster ----------
def parts(path: Path, seen: dict) -> dict:
    a = load(path)
    c = cut.subject(path)
    if c is None:
        raise PhotoError(f"nobody stands out in {path.name}: this look needs a photo of a person")
    q = cv2.imread(str(c), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    if q.shape[:2] != a.shape[:2]:
        q = cv2.resize(q, a.shape[1::-1], interpolation=cv2.INTER_AREA)
    if not seen["faces"] and not seen.get("people"):
        raise PhotoError(f"no head in {path.name}: this look needs a person with the hair or hat in the picture")
    faces = sorted(([float(v) for v in f[:4]] for f in seen["faces"]), key=lambda f: -f[2] * f[3])
    m = q[..., 3]
    return {"rgb": q[..., 2::-1].copy(), "m": m, "hair": hair_mask(a, m, faces, landmarks(path) if faces else None), "faces": faces}


def lay(p: dict, h: int, w: int) -> dict:
    """The figure large and low; sides that the photo cut off stay on the edge of the poster."""
    m = p["m"]
    H, W = m.shape
    n, part, st, _ = cv2.connectedComponentsWithStats((m[::4, ::4] > .4).astype(np.uint8))
    if n > 2:                                                      # pieces behind a table or a rail would float
        keep = np.isin(part, [i for i in range(1, n) if st[i, 4] > .30 * st[1:, 4].max()]).astype(np.uint8)
        m = m * cv2.resize(cv2.dilate(keep, np.ones((3, 3), np.uint8)), (W, H), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(m > .5)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rim = max(3, W // 150)
    left, right, low = ((m[:, :rim] > .5).mean() > .04), ((m[:, -rim:] > .5).mean() > .04), ((m[-rim:] > .5).mean() > .02)
    foot = (m[max(y0, y1 - max(2, (y1 - y0) // 40)):y1] > .5).any(0).sum()
    low = low or foot > .55 * (x1 - x0)                            # cut straight by a table: goes to the edge of the poster
    tall = .72 if low else .76
    k = min(tall * h / (y1 - y0), (.98 if left and right else .84) * w / (x1 - x0))
    if left and right:
        k = max(k, w / W)
    cx = (x0 + x1) / 2
    ox = w - W * k if right and not left else 0 if left and not right else (w - W * k) / 2 if left else w * (.60 if (x1 - x0) * k < .55 * w else .54) - cx * k
    if not (left or right):
        ox = float(np.clip(ox, .02 * w - x0 * k, .98 * w - x1 * k)) if (x1 - x0) * k < .96 * w else w / 2 - cx * k
    oy = max(h - y1 * k, .17 * h - y0 * k) if low else .945 * h - y1 * k     # the title keeps its place
    M = np.float32([[k, 0, ox], [0, k, oy]])
    src = {"rgb": p["rgb"], "m": m, "hair": p["hair"]}
    if k < .7:                                                     # shrink first, or fine hair turns to steps
        size = (max(1, round(W * k)), max(1, round(H * k)))
        src = {n: cv2.resize(v, size, interpolation=cv2.INTER_AREA) for n, v in src.items()}
        M = np.float32([[W * k / size[0], 0, ox], [0, H * k / size[1], oy]])
    put = lambda v, b=cv2.BORDER_CONSTANT: np.clip(cv2.warpAffine(v, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=b), 0, 1)
    out = {n: put(v, cv2.BORDER_REPLICATE if n == "rgb" else cv2.BORDER_CONSTANT) for n, v in src.items()}
    out["faces"] = [[(f[0] * W * k + ox) / w, (f[1] * H * k + oy) / h, f[2] * W * k / w, f[3] * H * k / h] for f in p["faces"]]
    out["foot"] = min(1.0, (y1 * k + oy) / h)
    out["scale"] = k
    return out


# ---------- the layers ----------
def layers(p: dict, h: int, w: int, seed: int) -> dict:
    """Grey layers 0..1 in the order they are stacked."""
    u = w / 1080
    rng = np.random.default_rng(seed)
    s = lay(p, h, w)
    m, hair = s["m"], np.clip(blur(s["hair"], 1.6 * u) * 1.25, 0, 1)
    y = look.lum(s["rgb"]).astype(np.float32)
    v = even(y, m)
    v = np.clip(.62 * v + .38 * y, 0, 1)
    if (hair > .7).any():                                          # a light hat is darkened first, or it would not glow
        v = v * (1 - hair * (1 - min(1.0, .24 / max(.01, float(np.median(v[hair > .7]))))))
    v = v + (v - blur(v, 5 * u)) * (.35 + 1.5 * hair)              # strands show once they are inverted
    v = v * (1 - hair) + np.clip(v, 0, .60) * hair
    v = .055 + .90 * np.clip(.46 * v + .54 * blur(v * m, 6 * u) / np.maximum(blur(m, 6 * u), .05), 0, 1)      # diffusion, and no holes in the shadows
    soft = np.clip(.5 * m + .5 * blur(m, 3.2 * u), 0, 1)           # the figure melts a little into the dark
    face = np.zeros((h, w), np.float32)
    for f in s["faces"][:3]:
        if f[2] < .45 * s["faces"][0][2]:
            continue
        cv2.ellipse(face, (int((f[0] + f[2] / 2) * w), int((f[1] + f[3] * .54) * h)), (max(1, int(f[2] * w * .50)), max(1, int(f[3] * h * .60))), 0, 0, 360, 1, -1)
    if s["faces"]:
        face = blur(face, s["faces"][0][2] * w * .13) * m * (1 - hair)
    v = np.clip(v + (y - blur(y, 9 * u)) * face * 1.1, 0, 1)      # eyes and lips stay readable in the light
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    # floor: a slanted sheet of light with a soft far edge and long grain
    c0 = float((m.sum(0) * xx[0]).sum() / max(1e-6, m.sum())) / w      # it rises towards the figure
    side = 1 if c0 > .5 else -1
    line = (min(.755, s["foot"] - .13) - side * .075 * (xx / w - .5) * 2 + noise(1, w, 420 * u, seed + 1) * .006) * h
    far = smooth((yy - line) / u, -45, 105)
    grain_long = cv2.resize(noise(max(4, round(h / u / 4)), max(4, round(w / u / 34)), 1.5, seed + 2), (w, h), interpolation=cv2.INTER_CUBIC)
    floor = far * np.clip(.55 + grain_long * .022 + noise(h, w, 150 * u, seed + 3) * .022 - .10 * smooth(np.abs(xx / w - .5), .15, .6), 0, 1)
    if s["foot"] < .99:                                            # standing: a shadow under the shoes
        ys = m[int(max(0, (s["foot"] - .06)) * h):int(s["foot"] * h)]
        col = np.where(ys.max(0) > .5)[0] if ys.size else []
        if len(col):
            e = np.exp(-(((xx - (col[0] + col[-1]) / 2) / (max(40 * u, (col[-1] - col[0]) * .75))) ** 2 + ((yy - s["foot"] * h) / (20 * u)) ** 2))
            floor = floor * (1 - .72 * e)
    glow = np.clip(blur(hair * m, 46 * u) * .11 + blur(hair * m, 14 * u) * .20, 0, 1) * (1 - m)
    grain = np.clip(.5 + noise(h, w, 1.25 * u, seed + 4) * .040 + noise(h, w, 2.6 * u, seed + 5) * .022, 0, 1)
    return {"floor": np.clip(floor, 0, 1), "person": np.clip(v, 0, 1), "m": soft, "hair": hair, "face": np.clip(face * .52, 0, 1), "glow": glow, "grain": grain, "dust": dust(h, w, u, seed)}


def dust(h: int, w: int, u: float, seed: int) -> np.ndarray:
    """Specks, threads and thin scratches in pale and rusty tones (rgb, to be screened)."""
    rng = np.random.default_rng(seed + 90)
    out = np.zeros((h, w, 3), np.float32)
    pale, rust = np.float32([.80, .76, .66]), np.float32([.40, .22, .16])
    clump = noise(h, w, 170 * u, seed + 91)
    for _ in range(int(900 * h / w)):
        x, y = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        if clump[y, x] < rng.uniform(-.8, 1.6):
            continue
        c = (pale if rng.random() < .42 else rust) * float(rng.uniform(.25, .95))
        cv2.circle(out, (int(x * 16), int(y * 16)), int(max(.5, rng.gamma(1.6, .48)) * u * 16), c.tolist(), -1, cv2.LINE_AA, 4)
    for _ in range(15):                                            # threads
        n = 14
        t = np.cumsum(rng.normal(0, .5, n)) * .55 + rng.uniform(0, 6.3)
        q = np.cumsum(np.stack([np.cos(t), np.sin(t)], 1) * rng.uniform(1.4, 4.6) * u, 0) + (rng.uniform(0, w), rng.uniform(0, h))
        cv2.polylines(out, [np.round(q * 16).astype(np.int32)], False, (rust * float(rng.uniform(.5, 1.1))).tolist(), max(1, round(.9 * u)), cv2.LINE_AA, 4)
    for _ in range(4):                                             # scratches from the film running through the camera
        x, y0, L = rng.uniform(0, w), rng.uniform(0, h * .7), rng.uniform(.10, .35) * h
        q = np.float32([(x + np.sin(i / 3) * 1.2 * u, y0 + L * i / 12) for i in range(13)])
        cv2.polylines(out, [np.round(q * 16).astype(np.int32)], False, (pale * float(rng.uniform(.07, .18))).tolist(), max(1, round(.8 * u)), cv2.LINE_AA, 4)
    return np.clip(cv2.GaussianBlur(out, (0, 0), .45 * u), 0, 1)


def grey(L: dict, invert: bool = True) -> np.ndarray:
    """Everything below the gradient maps, with Photoshop's own formulas."""
    scr = lambda a, b: 1 - (1 - a) * (1 - b)
    v = L["floor"] * (1 - L["m"]) + L["person"] * L["m"]
    if invert:
        v = v * (1 - L["hair"] * .80) + (1 - v) * L["hair"] * .80
        v = scr(scr(v, L["face"]), L["glow"])
    g = L["grain"]
    return np.clip(np.where(v < .5, 2 * v * g, 1 - 2 * (1 - v) * (1 - g)), 0, 1).astype(np.float32)


def colour(v: np.ndarray, tone: str) -> np.ndarray:
    first = ramp(v, *BASE)
    return first if TONES[tone] is None else ramp(np.clip(first @ np.float32([.3, .59, .11]), 0, 1), *TONES[tone])


def title(h: int, w: int, say: str, small: str) -> np.ndarray:
    """Two centred lines at the top: a small spaced one over a bold one."""
    u = w / 1080
    say = say.replace(" ", "  ")
    big = draw.line(say, "bodoni bold", 25 * u, .92, .02)
    if big.shape[1] > .8 * w:
        big = draw.line(say, "bodoni bold", 25 * u * .8 * w / big.shape[1], .92, .02)
    out = place((h, w), big, w / 2, 71 * u)
    return np.maximum(out, place((h, w), draw.line(small, "bodoni bold", 11 * u, 1, .22), w / 2, 52 * u)) if small else out


def finish(L: dict, tone: str, say: str, small: str) -> np.ndarray:
    b = colour(grey(L), tone)
    b = 1 - (1 - b) * (1 - L["dust"])
    h, w = b.shape[:2]
    return np.clip(mix(b, np.broadcast_to(np.float32([.95, .94, .92]), b.shape), title(h, w, say, small)), 0, 1).astype(np.float32)


def run(target: str | list, tones: str = "teal", shape: str = "3:4", width: int = 2160, say: str | None = None, small: str | None = None, seed: int = 4, out: Path | None = None, psd: bool = False, layers_only: bool = False, log=print) -> list[Path]:
    from .make import OUT, one_at_a_time, retire
    from .make import small as post
    out = out or OUT / "ethereal"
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
    rw, rh = (float(v) for v in shape.split(":"))
    w, h = width, round(width * rh / rw)
    made = []
    with one_at_a_time():
        for i, f in enumerate(photos):
            t0 = time.time()
            r = ready(f, out / "work" / "cache")
            try:
                p = parts(r, see([r], out / "work" / "cache")[0])
            except PhotoError as e:
                if len(photos) == 1:
                    raise
                log(f"  skipped: {e}")
                continue
            L = layers(p, h, w, seed + i)
            words = WORDS[(seed + i) % len(WORDS)]
            big, little = (say.upper(), (small or "").upper()) if say is not None else words
            for t in todo:
                b = finish(L, t, big, little)
                name = f"{f.stem}_{t}.jpg"
                for q, fn in ((out / name, save), (out / "to-post-1080" / name, post)):
                    retire(q)
                    fn(b, q)
                made.append(out / name)
            if psd or layers_only:
                from .psd import build
                made.append(build(L, todo[0], big, little, out / f"{f.stem}_{todo[0]}.psd", out / "work" / "psd" / f.stem, log, show=layers_only, start=not layers_only))
            log(f"  {f.stem}: {', '.join(todo)}  {w} x {h}  {time.time() - t0:.0f} s")
    return made
