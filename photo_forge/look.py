"""Colour, light and film: every grade is a small dict of numbers, so a look measured from a reference and a hand-made one work the same way."""
from __future__ import annotations

import cv2
import numpy as np

LUM = np.float32([.2126, .7152, .0722])

LOOKS: dict[str, dict] = {
    "none": {},
    "clean": {"contrast": .12, "vibrance": .12},
    # studied: North Cascades on 35mm (deep warm shadows, thin bright cyan sky, brown-green ground)
    "daylight film": {"exposure": -.20, "contrast": .46, "black": .012, "sat": .92, "vibrance": .1, "shadow": [.020, .006, -.022], "light": [.012, .006, -.016],
                      "hue": {"blue": [-6, .58, .11], "cyan": [18, .58, .07], "red": [4, .80, 0], "green": [-16, .92, -.12], "yellow": [-5, 1.04, -.04]}, "roll": .80, "bloom": .10, "vignette": .16, "soft": .35, "grain": .034},
    # studied: overpass at dusk on tungsten film (teal shadows, red glow around lamps)
    "night film": {"exposure": .16, "contrast": .30, "black": .025, "sat": 1.02, "shadow": [-.028, .008, .030], "light": [-.045, .004, .020],
                   "hue": {"yellow": [6, .84, 0], "blue": [-12, 1.05, 0], "red": [0, 1.15, 0]}, "roll": .80, "halo": .75, "bloom": .22, "vignette": .14, "soft": .35, "grain": .050},
    "studio mono": {"mono": 1, "contrast": .34, "exposure": .06, "black": .015, "roll": .92, "grain": .018},
    "dusty": {"contrast": .10, "black": .055, "sat": .60, "shadow": [.022, .006, -.016], "light": [.020, .008, -.030], "hue": {"blue": [-14, .62, .02]}, "roll": .88},
    "sunny": {"contrast": .20, "exposure": .05, "vibrance": .16, "hue": {"blue": [-8, .80, .10]}, "light": [.010, .003, -.010], "roll": .95},
    "quiet": {"exposure": -.16, "contrast": .26, "black": .022, "sat": .72, "shadow": [.002, .004, .008], "light": [.014, .006, -.012], "hue": {"blue": [-10, .72, -.02], "green": [-14, .74, -.04]}, "roll": .88},
}
_HUES = {"red": 0, "yellow": 55, "green": 115, "cyan": 180, "blue": 215, "magenta": 310}


def lum(a: np.ndarray) -> np.ndarray:
    return a @ LUM


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise(h: int, w: int, size: float, seed: int) -> np.ndarray:
    """Soft random field, about -1..1, with features of roughly `size` pixels."""
    rng = np.random.default_rng(seed)
    k = max(1.0, size / 2.2)
    n = rng.standard_normal((int(h / k) + 4, int(w / k) + 4)).astype(np.float32)
    if k == 1.0:
        n = cv2.GaussianBlur(n, (0, 0), max(.35, size / 2.6))
    n = n[:h, :w] if k == 1.0 else cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return n / (n.std() * 2 + 1e-6)


def _even(m: np.ndarray, y: np.ndarray, r: int) -> np.ndarray:
    """m made smooth inside areas and kept sharp at the edges of y (guided filter, worked out small)."""
    h, w = y.shape
    k = max(1, r // 4)
    size = (max(2, w // k), max(2, h // k))
    small = lambda v: cv2.resize(v, size, interpolation=cv2.INTER_AREA)
    y2, m2, s = small(y), small(m), (2 * (r // k) + 1,) * 2
    my, mm = cv2.blur(y2, s), cv2.blur(m2, s)
    a = (cv2.blur(y2 * m2, s) - my * mm) / (cv2.blur(y2 * y2, s) - my * my + 1.5e-3)
    b = mm - a * my
    big = lambda v: cv2.resize(cv2.blur(v, s), (w, h), interpolation=cv2.INTER_LINEAR)
    return big(a) * y + big(b)


def _hues(a: np.ndarray, table: dict) -> np.ndarray:
    a = np.clip(a, 0, 1)
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    h, y, r = hsv[..., 0], lum(a).astype(np.float32), max(8, max(a.shape[:2]) // 90)
    dh, ds, dv = np.zeros_like(h), np.zeros_like(h), np.zeros_like(h)
    for name, (turn, sat, light) in table.items():
        d = np.abs((h - _HUES[name] + 180) % 360 - 180)
        k = np.clip(1 - d / 52, 0, 1)
        k = k * k * (3 - 2 * k) * smooth(hsv[..., 1], .06, .32)     # hazy, nearly grey areas have no reliable hue
        dh += k * turn
        ds += k * (sat - 1)
        dv += k * light
    dh, ds, dv = (_even(v.astype(np.float32), y, r) if np.any(v) else v for v in (dh, ds, dv))    # so a pale sky never breaks into patches
    hsv[..., 0] = (h + dh) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * np.clip(1 + ds, 0, 3), 0, 1)
    out = cv2.cvtColor(hsv.astype(np.float32), cv2.COLOR_HSV2RGB)
    dv = np.where(dv > 0, dv * (1 - smooth(y, .62, .95)), dv)      # light areas are not pushed into white
    return out * (1 + dv[..., None])


def _tone(a: np.ndarray, p: dict) -> np.ndarray:
    if p.get("exposure"):
        a = a * 2 ** p["exposure"]
    if p.get("temp") or p.get("tint"):
        t, g = p.get("temp", 0), p.get("tint", 0)
        a = a * np.float32([1 + .18 * t, 1 - .10 * g, 1 - .20 * t])
    over = p.get("roll", .96)                                      # highlights bend over instead of clipping
    a = np.where(a > over, over + (1 - over) * (1 - np.exp(-(a - over) / (1 - over + 1e-6))), np.maximum(a, 0))
    c = p.get("contrast", 0)
    if c:
        s = a * a * (3 - 2 * a)
        a = a + (s - a) * c * 1.6
    if p.get("shadows"):                                           # open or close the dark parts only
        a = a + p["shadows"] * np.clip(1 - a, 0, 1) ** 3 * a * 2.2
    return a


def grade(a: np.ndarray, p: dict | str, px: float = 1.0, seed: int = 7) -> np.ndarray:
    """Apply a look. px: how many pixels one design unit has, so grain and glow keep their size at every resolution."""
    p = LOOKS[p] if isinstance(p, str) else p
    if not p:
        return a
    a = _tone(a.astype(np.float32), p)
    if p.get("match"):
        a = _apply_match(a, p["match"])
    if p.get("hue"):
        a = _hues(a, p["hue"])
    y = lum(a)[..., None]
    if p.get("vibrance"):
        s = a.max(-1, keepdims=True) - a.min(-1, keepdims=True)
        a = y + (a - y) * (1 + p["vibrance"] * (1 - s))
    if p.get("sat", 1) != 1:
        a = y + (a - y) * p["sat"]
    if p.get("mono"):
        a = np.repeat(np.clip(a @ np.float32([.34, .56, .10]), 0, 1)[..., None], 3, -1)
    if p.get("shadow") or p.get("light"):
        y = np.clip(lum(a), 0, 1)[..., None]
        a = a + np.float32(p.get("shadow", [0, 0, 0])) * (1 - y) ** 2 * 1.6 + np.float32(p.get("light", [0, 0, 0])) * y ** 2 * 1.4
    if p.get("black"):
        a = p["black"] + a * (1 - p["black"])
    a = np.clip(a, 0, 1)
    if p.get("soft"):                                              # a lens and an emulsion, not a phone's sharpening
        a = a + (cv2.GaussianBlur(a, (0, 0), .8 * px) - a) * p["soft"]
    if p.get("halo"):
        a = halo(a, p["halo"], px)
    if p.get("bloom"):
        a = bloom(a, p["bloom"], px)
    if p.get("vignette"):
        a = vignette(a, p["vignette"])
    if p.get("grain"):
        a = grain(a, p["grain"], px, seed)
        if p.get("mono"):                                          # silver grain has no colour
            a = np.repeat(a.mean(-1, keepdims=True), 3, -1)
    return np.clip(a, 0, 1)


def _far(a: np.ndarray, s: float) -> np.ndarray:
    """Wide blur, done small."""
    k = max(1, int(s / 6))
    if k == 1:
        return cv2.GaussianBlur(a, (0, 0), s)
    h, w = a.shape[:2]
    b = cv2.resize(a, (max(2, w // k), max(2, h // k)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(b, (0, 0), s / k), (w, h), interpolation=cv2.INTER_CUBIC)


def halo(a: np.ndarray, k: float, px: float) -> np.ndarray:
    """The red-orange ring that film without a backing layer gives to lamps: only small, very bright spots in the dark."""
    y = lum(a)
    hot = smooth(y, .80, .97)
    hot = hot * smooth(_far(1 - y, 60 * px), .45, .72)
    near, wide = np.maximum(_far(hot, 5 * px), 0), np.maximum(_far(hot, 17 * px), 0)
    glow = near[..., None] * np.float32([1.0, .26, .10]) * 1.1 + wide[..., None] * np.float32([1.0, .16, .06]) * 1.5
    return 1 - (1 - a) * (1 - np.clip(glow * k * (1 - .75 * hot[..., None]), 0, .95))


def bloom(a: np.ndarray, k: float, px: float) -> np.ndarray:
    b = np.maximum(_far(a * smooth(lum(a), .55, .95)[..., None], 14 * px), 0)
    return 1 - (1 - a) * (1 - np.clip(b * k, 0, 1))


def vignette(a: np.ndarray, k: float) -> np.ndarray:
    h, w = a.shape[:2]
    y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    return a * (1 - k * smooth((x * x + y * y).astype(np.float32), .5, 2.1))[..., None]


def grain(a: np.ndarray, k: float, px: float, seed: int = 7) -> np.ndarray:
    """Clumps, strongest in the middle tones, slightly different per colour layer."""
    h, w = a.shape[:2]
    y = np.clip(lum(a), 0, 1)
    amp = k * (.35 + 2.6 * y * (1 - y))
    base = noise(h, w, 1.5 * px, seed) * .75 + noise(h, w, 3.2 * px, seed + 1) * .4
    out = np.empty_like(a)
    for c in range(3):
        out[..., c] = a[..., c] + amp * (base * .8 + noise(h, w, 1.7 * px, seed + 5 + c) * .38)
    return out


# ---------- a reference's colours, measured and put on another photo ----------
_BANDS = ((0, 30), (30, 62), (62, 101))


def measure(a: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Tone curve and colour per brightness band of a picture (or of its masked part)."""
    k = min(1, 900 / max(a.shape[:2]))
    s = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else a
    lab = cv2.cvtColor(np.clip(s, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    if mask is not None:
        m = cv2.resize(mask.astype(np.float32), (s.shape[1], s.shape[0])).ravel() > .5
        lab = lab[m] if m.sum() > 500 else lab
    out = {"tone": [round(float(v), 2) for v in np.percentile(lab[:, 0], np.linspace(1, 99, 15))], "band": []}
    for lo, hi in _BANDS:
        q = lab[(lab[:, 0] >= lo) & (lab[:, 0] < hi)]
        if len(q) < len(lab) * .02:
            out["band"].append(None)
        else:
            out["band"].append([round(float(v), 2) for v in (np.median(q[:, 1]), np.median(q[:, 2]), np.hypot(q[:, 1], q[:, 2]).mean())])
    return out


def match(src: np.ndarray, ref: dict, tone: float = .65, colour: float = .6, mask: np.ndarray | None = None) -> dict:
    """The correction that takes `src` towards the measured reference. Kept partial on purpose: the mood moves over, not the subject's colours."""
    own = measure(src, mask)
    x, y = np.array(own["tone"]), np.array(ref["tone"])
    y = x + np.clip(y - x, -24, 24) * tone
    keep = [0] + [i for i in range(1, len(x)) if x[i] - x[i - 1] > .4]
    x, y = x[keep], np.maximum.accumulate(y[keep])
    x, y = np.r_[0, x, 100], np.r_[max(0, min(y[0] - x[0], 6)), y, min(100, max(y[-1] + (100 - x[-1]) * .8, y[-1]))]
    grid = np.linspace(0, 100, 65)
    curve = np.interp(grid, x, y)
    curve = np.maximum.accumulate(cv2.GaussianBlur(np.pad(curve, 8, mode="reflect", reflect_type="odd")[None].astype(np.float32), (0, 0), 2.2)[0][8:-8])
    ab, chroma = [], []
    for o, r in zip(own["band"], ref["band"]):
        if o is None or r is None:
            ab.append(None)
            chroma.append(None)
        else:
            ab.append([float(np.clip((r[i] - o[i]) * colour, -9, 9)) for i in (0, 1)])
            chroma.append(float(np.clip(1 + (r[2] / max(o[2], 3) - 1) * colour, .55, 1.45)))
    fill = lambda v, d: [next((v[j] for j in sorted(range(3), key=lambda j: abs(j - i)) if v[j] is not None), d) for i in range(3)]
    return {"curve": [round(float(v), 2) for v in curve], "ab": fill(ab, [0.0, 0.0]), "chroma": fill(chroma, 1.0)}


def _apply_match(a: np.ndarray, m: dict) -> np.ndarray:
    lab = cv2.cvtColor(np.clip(a, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    at = [15, 46, 82]
    grid = np.linspace(0, 100, len(m["curve"]))
    lut = lambda v: np.interp(np.linspace(0, 100, 1024), at, v).astype(np.float32)
    i = np.clip(L * 10.23, 0, 1023).astype(np.int32)
    hue, c = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])), np.hypot(lab[..., 1], lab[..., 2])
    skin = smooth(hue, 15, 32) * (1 - smooth(hue, 68, 82)) * smooth(c, 8, 18) * .7        # skin keeps most of its own colour
    ch = lut(m["chroma"])[i]
    ch = ch + (1 - ch) * skin
    lab[..., 1] = lab[..., 1] * ch + lut([v[0] for v in m["ab"]])[i] * (1 - skin)
    lab[..., 2] = lab[..., 2] * ch + lut([v[1] for v in m["ab"]])[i] * (1 - skin)
    lab[..., 0] = np.interp(np.linspace(0, 100, 4096), grid, m["curve"]).astype(np.float32)[np.clip(L * 40.95, 0, 4095).astype(np.int32)]
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)


def palette(pics: list[np.ndarray], n: int) -> list[list[float]]:
    """n colours that sum up the photos, from strong and warm to dark."""
    px = np.concatenate([cv2.resize(p, (60, 60), interpolation=cv2.INTER_AREA).reshape(-1, 3) for p in pics]).astype(np.float32)
    lab = cv2.cvtColor(px[None], cv2.COLOR_RGB2LAB)[0]
    cv2.setRNGSeed(3)
    _, lb, c = cv2.kmeans(lab, n * 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, .2), 4, cv2.KMEANS_PP_CENTERS)
    size = np.bincount(lb.ravel(), minlength=n * 2) / len(lab)
    pick = [int(np.argmax(np.hypot(c[:, 1], c[:, 2]) + 30 * size))]
    while len(pick) < n:                                           # each next colour is the one least like those already chosen
        d = np.min([np.linalg.norm((c - c[i]) * [.6, 1, 1], axis=1) for i in pick], axis=0) * (size + .02) ** .25
        pick.append(int(np.argmax(d)))
    c = c[pick]
    ch = np.hypot(c[:, 1], c[:, 2])                                # muted, like printed colour chips
    c[:, 1:] *= np.minimum(1, (11 + .33 * ch) / np.maximum(ch, 1))[:, None]
    warm = c[:, 1] + .35 * c[:, 2]
    dark = c[:, 0] < 22
    first = int(np.argmax(np.where(dark, -99, warm)))
    mid = (c[:, 0] > 35) & (c[:, 0] < 80)
    second = int(np.argmin(np.where(mid, c[:, 1] + c[:, 2], 99) + 200 * (np.arange(n) == first)))
    rest = sorted((i for i in range(n) if i not in (first, second)), key=lambda i: -c[i, 0])
    c = c[[first, second, *rest]]
    return cv2.cvtColor(c[None].astype(np.float32), cv2.COLOR_LAB2RGB)[0].clip(0, 1).tolist()
