"""Halftone fade: the photo, large, dissolves upwards into cream paper; one giant serif word stands behind the subject in a colour
taken from the photo; the untouched photo sits small in the corner like a stamp.

Look and steps from a reel by Charles Liu (@charles.unemployed), measured from its last frames; the words are ours.
All positions are parts of the poster's width; the poster is 1 wide and 4/3 high."""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import cut, draw, look
from .draw import rgb
from .look import smooth
from .pics import PhotoError, files, load, ready, save, see

PAPER = "#f3ebd7"
TITLE, TYPE = ("/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf", "TimesNewRomanPS-BoldMT"), ("/System/Library/Fonts/Supplemental/Courier New Bold.ttf", "CourierNewPS-BoldMT")
WORDS = (("WANDER", "nothing to chase,\nonly the view.", "one more step,\nthen another."), ("STILL", "the noise went on\nwithout me.", "a slow morning,\nkept for later."),
         ("LINGER", "stay a minute more,\nthe light is good.", "no plans today,\nand none missed."), ("EMBER", "what is left glowing\nis enough.", "warm hands,\na long evening."),
         ("ROAM", "the map ends here,\nthe day does not.", "far from the door,\nclose to the sky."), ("GOLDEN", "an hour like this\nneeds no reason.", "hold it lightly,\nit comes back."))


def colours(a: np.ndarray, m: np.ndarray, faces: list) -> list[np.ndarray]:
    """Strong colours of the photo that can carry a title, best first; skin is left out."""
    s = cv2.resize(a, (160, max(1, round(160 * a.shape[0] / a.shape[1]))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(s, cv2.COLOR_RGB2LAB)
    keep = np.ones(s.shape[:2], bool)
    h, w = keep.shape
    skin = []
    for f in faces:
        x0, y0, x1, y1 = int(f[0] * w), int(f[1] * h), int((f[0] + f[2]) * w) + 1, int((f[1] + f[3]) * h) + 1
        skin.append(np.median(lab[y0:y1, x0:x1].reshape(-1, 3), 0))
        keep[y0:y1, x0:x1] = False
    z = lab[keep].reshape(-1, 3)
    cv2.setRNGSeed(5)
    _, k, c = cv2.kmeans(z, min(9, len(z)), None, (3, 30, .5), 3, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(k.ravel(), minlength=len(c)) / len(k)
    out = []
    for i, v in enumerate(c):
        chroma = math.hypot(v[1], v[2])
        near = min((math.hypot(v[1] - q[1], v[2] - q[2]) + .3 * abs(v[0] - q[0]) for q in skin), default=99)
        out.append((min(chroma, 60) * share[i] ** .4 * (.3 if near < 12 else 1) * (.5 if v[0] < 10 else 1), v, chroma))
    out.sort(key=lambda q: -q[0])
    deep = []
    for _, v, chroma in out:
        hue = math.atan2(v[2], v[1])
        want = min(68.0, max(chroma * 1.35, 24.0)) if chroma > 5 else chroma
        q = np.float32([[[min(36.0, max(24.0, v[0] * .8)), want * math.cos(hue), want * math.sin(hue)]]])
        deep.append(np.clip(cv2.cvtColor(q, cv2.COLOR_LAB2RGB)[0, 0], 0, 1))
    return deep


def subject(path: Path, seen: dict) -> dict:
    a = load(path)
    c = cut.subject(path)
    if c is None:
        raise PhotoError(f"nothing stands out in {path.name}: this look needs a person or a thing in front of a background")
    q = cv2.imread(str(c), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    if q.shape[:2] != a.shape[:2]:
        q = cv2.resize(q, a.shape[1::-1], interpolation=cv2.INTER_AREA)
    m = q[..., 3]
    n, lab, st, _ = cv2.connectedComponentsWithStats((m > .4).astype(np.uint8))
    if n > 2:
        keep = np.isin(lab, [i for i in range(1, n) if st[i, 4] > .04 * st[1:, 4].max()]).astype(np.uint8)
        m = m * (cv2.dilate(keep, np.ones((9, 9), np.uint8)) > 0)
    ys, xs = np.where(m > .5)
    return {"rgb": a, "cut": q[..., 2::-1].copy(), "m": m, "box": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), "faces": seen["faces"], "name": path.name}


def lay(p: dict, w: int) -> tuple[float, float, float]:
    """Scale and position of the photo: full width, foot on the lower edge, the subject's top about where the title is."""
    H, W = p["m"].shape
    h = w * 4 / 3
    x0, y0, x1, y1 = p["box"]
    k0 = max(w / W, .84 * w / H)                                   # it always covers the width and all below the fade
    k = max(k0, min(.74 * w / (y1 - y0), .92 * w / (x1 - x0), 1.7 * k0))
    face = max(p["faces"], key=lambda f: f[2] * f[3], default=None)
    if face:                                                       # a face stays clear of the small print
        k = min(k, max(k0, .30 * w / (face[3] * H)))
    top = .345 * w if face else .33 * w
    oy = min(max(top - k * y0, h - k * H), .50 * w)
    if y0 < .012 * H:                                              # the photo ends at the head: hide the straight edge as low as possible
        oy = max(oy, h - k * H)
    cx = face[0] * W + face[2] * W / 2 if face and (x1 - x0) > .8 * W else (x0 + x1) / 2
    ox = min(0, max(w - k * W, .52 * w - k * cx))
    return k, ox, oy


def warp(a: np.ndarray, k: float, ox: float, oy: float, w: int, h: int) -> np.ndarray:
    M = np.float32([[k, 0, ox], [0, k, oy]])
    if k < .6:
        s = 1.6 * k
        size = (max(1, round(a.shape[1] * s)), max(1, round(a.shape[0] * s)))
        M[:, :2] /= size[0] / a.shape[1]
        a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    edge = cv2.BORDER_REPLICATE if a.ndim == 3 else cv2.BORDER_CONSTANT
    return np.clip(cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=edge), 0, 1)


def worms(h: int, w: int, px: float, seed: int) -> np.ndarray:
    """Even noise 0..1 with grains about px wide and no larger clumps: cut at a level it gives dots, then worms, then holes."""
    r = np.random.default_rng(seed)
    q = max(1.0, px / 3.2)
    n = r.normal(0, 1, (math.ceil(h / q), math.ceil(w / q))).astype(np.float32)
    s = px / q
    n = cv2.GaussianBlur(n, (0, 0), s * .26) - cv2.GaussianBlur(n, (0, 0), s * .52)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    n /= n.std()
    return .5 * (1 + np.vectorize(math.erf, otypes=[np.float32])(np.linspace(-4, 4, 2048) / math.sqrt(2)))[np.clip((n + 4) / 8 * 2047, 0, 2047).astype(np.int32)]


def halftone(h: int, w: int, pitch: float, size: np.ndarray, angle: float = 18) -> np.ndarray:
    """Round dots on a turned grid; size: radius in parts of the pitch, a value for each pixel."""
    y, x = np.mgrid[:h, :w].astype(np.float32)
    a = math.radians(angle)
    u, v = (x * math.cos(a) + y * math.sin(a)) / pitch, (-x * math.sin(a) + y * math.cos(a)) / pitch
    d = np.hypot(u - np.floor(u) - .5, v - np.floor(v) - .5)
    return np.clip((size - d) * pitch + .5, 0, 1)


def typeset(h: int, w: int, t: dict) -> np.ndarray:
    """One line: ink from x on the baseline y, `sx` narrower or wider. The same numbers go to Photoshop."""
    big = 2 if t["size"] > 150 else 4
    f = draw.font(t["file"], round(t["size"] * big))
    left, _, right, _ = f.getbbox(t["text"], anchor="ls")
    up, down = math.ceil(t["size"]), math.ceil(t["size"] * .35)
    im = Image.new("L", (math.ceil((right - min(0, left)) + 8 * big), (up + down) * big), 0)
    ImageDraw.Draw(im).text((4 * big - min(0, left), (up + t["y"] % 1) * big), t["text"], font=f, fill=255, anchor="ls")
    im = im.resize((max(1, round(im.width / big * t["sx"])), up + down), Image.Resampling.LANCZOS)
    out = Image.new("L", (w, h), 0)
    out.paste(im, (round(t["x"] - (4 - min(0, left) / big) * t["sx"]), math.floor(t["y"]) - up))
    return np.asarray(out, np.float32) / 255


def lines(w: float, word: str, one: str, two: str, top: float, colour: np.ndarray, caption: str) -> tuple[dict | None, list[dict]]:
    small = []
    dark = colour * .66
    size = .0229 * w
    for text, x, y, step in ((one, .0590, .1224, .0282), (two, None, .1810, .0292)):
        rows = [r for r in text.split("\n") if r][:3]
        if x is None:
            x = .785 - .01375 * max((len(r) for r in rows), default=0)      # ends just before the stamp
        for i, r in enumerate(rows):
            small.append({"text": r, "x": x * w, "y": (y + i * step) * w, "size": size, "sx": 1.0, "file": TYPE[0], "font": TYPE[1], "ink": dark})
    if caption:
        small.append({"text": caption, "x": .8125 * w, "y": .2492 * w, "size": .0150 * w, "sx": 1.0, "file": TYPE[0], "font": TYPE[1], "ink": dark})
    if not word:
        return None, small
    f = draw.font(TITLE[0], 1000)
    l, _, r, _ = f.getbbox(word, anchor="ls")
    cap = .662
    high = .259 * w                                                # height of the capitals
    sx = .966 * w / ((r - l) / 1000 * high / cap)
    if sx < .60:                                                   # a long word gets lower rather than thinner
        high *= sx / .60
        sx = .60
    if sx > 1.18:
        sx = 1.18
    size = high / cap
    ink = (r - l) / 1000 * size * sx
    return {"text": word, "x": (w - ink) / 2 - l / 1000 * size * sx, "y": top * w + high, "size": size, "sx": sx, "file": TITLE[0], "font": TITLE[1], "ink": colour, "high": high}, small


def hidden(t: dict, m: np.ndarray, top: float) -> list[float]:
    """For each letter of the title, how much of its box the subject covers."""
    f = draw.font(t["file"], 1000)
    k = t["size"] / 1000 * t["sx"]
    y0, y1 = round(top), round(top + t["high"])
    out = []
    for i, ch in enumerate(t["text"]):
        if ch == " ":
            continue
        x = t["x"] + f.getlength(t["text"][:i]) * k
        l, _, r, _ = f.getbbox(ch, anchor="ls")
        box = m[y0:y1, max(0, round(x + l * k)): max(1, round(x + r * k))]
        out.append(float(box.mean()) if box.size else 0.0)
    return out


def spot(m: np.ndarray, w: int, head: float, word: str) -> tuple[float, float]:
    """Cost and height of the best place for a word: a quarter of it behind the subject, and no letter gone altogether."""
    best = (99.0, .40)
    for top in np.arange(.265, .50, .01):
        t, _ = lines(w, word, "", "", float(top), np.zeros(3, np.float32), "")
        hid = float(m[round(top * w): round(top * w + t["high"])].mean())
        lost = max(hidden(t, m, top * w))
        cost = abs(hid - .24) + 2 * max(0, hid - .42) + .10 * abs(float(np.clip(head - top, -1, 1)) / (t["high"] / w) - .35) + .12 * abs(top - .40) + 1.5 * max(0, lost - .66)
        best = min(best, (cost, float(top)))
    return best


def word_for(p: dict, w: int, used: set) -> int:
    """The ready word that stays easiest to read behind this subject."""
    k, ox, oy = lay(p, w)
    m = warp(p["m"], k, ox, oy, w, round(w * 4 / 3))
    head = (oy + k * p["box"][1]) / w
    return min(range(len(WORDS)), key=lambda i: spot(m, w, head, WORDS[i][0])[0] + .25 * (i in used))


def layers(p: dict, w: int, word: str, one: str, two: str, color: str | None, caption: str = "ORIGINAL", seed: int = 4, log=print) -> dict:
    h = round(w * 4 / 3)
    u = w / 1080
    k, ox, oy = lay(p, w)
    if k > 1.6:
        log(f"  {p['name']} is enlarged {k:.1f} times: a larger photo would be sharper")
    photo, fig, m = warp(p["rgb"], k, ox, oy, w, h), warp(p["cut"], k, ox, oy, w, h), warp(p["m"], k, ox, oy, w, h)
    strong = lambda a: np.clip(a + (a - .5) * .10 * (1 - np.abs(2 * a - 1)), 0, 1)      # a little more contrast, ends kept
    photo, fig = strong(photo), strong(fig)
    pick = rgb(color) if color else colours(p["rgb"], p["m"], p["faces"])[0]
    top = spot(m, w, (oy + k * p["box"][1]) / w, word)[1] if word else .40
    t, small = lines(w, word, one, two, top, pick, caption)
    foot = top + (t["high"] / w if t else .26)
    ink = typeset(h, w, t) if t else np.zeros((h, w), np.float32)
    y, x = np.mgrid[:h, :w].astype(np.float32) / w
    cloud = look.noise(h, w, .11 * w, seed) * .032 + look.noise(h, w, .035 * w, seed + 1) * .010
    lift = smooth(y + cloud, foot - .155, foot + .085)             # 0 paper, 1 photo
    top_edge = smooth(y, (oy + 2) / w, (oy + 2) / w + .05)         # never the photo's own upper edge
    lift = lift * top_edge
    grain = worms(h, w, 3.1 * u, seed + 2)
    dither = np.clip((lift - grain) * 5 + .5, 0, 1) * (lift > .012)
    alpha = np.clip(.68 * dither + .32 * lift, 0, 1)
    alpha = np.where(lift > .97, np.maximum(alpha, (lift - .97) / .03), alpha)
    paper = np.clip(rgb(PAPER) * (1 + look.noise(h, w, .09 * w, seed + 3)[..., None] * .008 + look.noise(h, w, 1.4 * u, seed + 4)[..., None] * .010), 0, 1)
    # light dots in the letters, smaller towards the foot; the letters get darker there
    down = np.clip((y - (foot - (t["high"] / w if t else .26))) / (t["high"] / w if t else .26), 0, 1)
    dots = halftone(h, w, 9.1 * u, .37 - .30 * smooth(down, .15, 1.0))
    shade = .38 * smooth(down, .45, 1.05)
    # the subject throws a soft shadow on the paper, not on its own photo
    s = cv2.warpAffine(m, np.float32([[1, 0, .021 * w], [0, 1, .010 * w]]), (w, h))
    shadow = cv2.GaussianBlur(s, (0, 0), .0045 * w) * (1 - lift) * (1 - m) * .30
    # the photo itself, whole, as a stamp
    H, W = p["m"].shape
    tw, th = .1530, .2030
    r = W / H
    bw, bh = (tw, tw / r) if r > tw / th else (th * r, th)
    x1, y0 = .9650, .0254
    at = tuple(round(v * w) for v in (x1 - bw, y0, x1, y0 + bh))
    stamp = cv2.resize(p["rgb"], (at[2] - at[0], at[3] - at[1]), interpolation=cv2.INTER_AREA)
    for q in small:
        if q["text"] == caption:
            q["x"], q["y"] = at[0], at[3] + .0207 * w
    return {"w": w, "h": h, "paper": paper, "photo": photo, "alpha": alpha, "title": t, "ink": ink, "colour": pick, "dots": dots, "shade": shade, "shadow": shadow, "fig": fig, "m": m,
            "stamp": stamp, "stamp_at": at, "small": small, "grain": look.noise(h, w, 1.3 * u, seed + 6) * .016}


DOT = .34                                                        # how far the dots in the title go towards a light, warm version of its colour


def dot_colour(c: np.ndarray) -> np.ndarray:
    return np.clip(c + (np.float32([1, .62, .52]) if c[0] > max(c[1], c[2]) else rgb(PAPER)) * DOT, 0, 1)


def paint(L: dict) -> np.ndarray:
    mix = lambda a, m, c: a * (1 - m[..., None]) + c * m[..., None]
    a = mix(L["paper"], L["alpha"], L["photo"])
    a = mix(a, L["ink"], L["colour"])
    a = mix(a, L["dots"] * L["ink"], dot_colour(L["colour"]))
    a = a * (1 - (L["shade"] * L["ink"])[..., None])
    a = a * (1 - L["shadow"][..., None] * np.float32([1, .95, .85]))
    a = mix(a, L["m"], L["fig"])
    for t in L["small"]:
        a = mix(a, typeset(L["h"], L["w"], t), t["ink"])
    x0, y0, x1, y1 = L["stamp_at"]
    a[y0:y1, x0:x1] = L["stamp"]
    return np.clip(a + L["grain"][..., None], 0, 1)


def run(target: str | list, color: str | None = None, word: str | None = None, one: str | None = None, two: str | None = None, caption: str = "ORIGINAL", width: int = 2160, seed: int = 4,
        variants: int = 1, out: Path | None = None, psd: bool = False, layers_only: bool = False, log=print) -> list[Path]:
    """color: a hex colour for the word, or none for the strongest colour of the photo; variants: also try its next colours."""
    from .make import OUT, one_at_a_time, retire
    from .make import small as post
    out = out or OUT / "fade"
    photos = []
    for t in [target] if isinstance(target, str) else target:
        p = Path(t).expanduser()
        photos += files(p) if p.is_dir() else [p]
    if not photos:
        raise PhotoError(f"no photos in {target}")
    made = []
    with one_at_a_time():
        cache = out / "work" / "cache"
        used: set = set()
        for i, f in enumerate(photos):
            t0 = time.time()
            r = ready(f, cache)
            try:
                p = subject(r, see([r], cache)[0])
            except PhotoError as e:
                if len(photos) == 1:
                    raise
                log(f"  skipped: {e}")
                continue
            n = word_for(p, 540, used) if word is None else (seed + i) % len(WORDS)
            used = used | {n} if len(used) < len(WORDS) - 1 else {n}
            a, b, c = WORDS[n]
            say = a if word is None else " ".join(word.upper().split())
            l1, l2 = (b if one is None else one.replace("\\n", "\n")), (c if two is None else two.replace("\\n", "\n"))
            found = [None] if color else colours(p["rgb"], p["m"], p["faces"])[:max(1, variants)]
            for n, v in enumerate(found):
                hexed = color or "#%02x%02x%02x" % tuple(int(round(q * 255)) for q in v)
                L = layers(p, width, say, l1, l2, hexed, caption, seed + i, log)
                fn = f"{f.stem}{'' if n == 0 else f'_{n + 1}'}.jpg"
                b8 = paint(L)
                for q, how in ((out / fn, save), (out / "to-post-1080" / fn, post)):
                    retire(q)
                    how(b8, q)
                made.append(out / fn)
                if (psd or layers_only) and n == 0:
                    from .psd import fade
                    made.append(fade(L, out / f"{f.stem}.psd", out / "work" / "psd" / f.stem, log, show=layers_only, start=not layers_only))
            log(f"  {f.stem}: {width} x {round(width * 4 / 3)}  {time.time() - t0:.0f} s")
    return made
