"""Plain photo edits: light, colour, crop, straighten, background, cut-out, text, frame, sizes. One photo or a whole folder with the same settings."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from . import cut, draw, engine, look
from .draw import rgb
from .make import OUT, one_at_a_time, retire, small
from .pics import PhotoError, files, focus, load, ready, save, see


def straighten(a: np.ndarray, deg: float) -> np.ndarray:
    """Turn, then crop to the largest frame of the same proportions without empty corners."""
    h, w = a.shape[:2]
    t = np.deg2rad(abs(deg))
    k = min(w / (w * np.cos(t) + h * np.sin(t)), h / (w * np.sin(t) + h * np.cos(t)))
    M = cv2.getRotationMatrix2D((w / 2 - .5, h / 2 - .5), deg, 1)
    b = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    cw, ch = int(w * k), int(h * k)
    return np.clip(b[(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw], 0, 1)


def crop(a: np.ndarray, shape: str, at: tuple[float, float], face: bool) -> np.ndarray:
    """Largest crop of this shape that keeps the point `at` in a good place."""
    if shape not in engine.SHAPES:
        raise PhotoError(f"unknown shape {shape}; use original, {', '.join(engine.SHAPES)}")
    h, w = a.shape[:2]
    p, q = engine.SHAPES[shape]
    cw, ch = (w, round(w * q / p)) if w * q / p <= h else (round(h * p / q), h)
    x = int(np.clip(at[0] * w - cw / 2, 0, w - cw))
    y = int(np.clip(at[1] * h - ch * (.38 if face else .5), 0, h - ch))
    return a[y:y + ch, x:x + cw]


def lens(a: np.ndarray, keep: np.ndarray, far: np.ndarray, k: float) -> np.ndarray:
    """Background blur that grows with distance, with round highlights and no glow of the person around the edge."""
    h, w = a.shape[:2]
    q = max(1, max(h, w) // 1800)
    s = lambda v: cv2.resize(v, (w // q, h // q), interpolation=cv2.INTER_AREA)
    sa, sk, sf = s(a) ** 2.2, s(keep), s(far)
    body = sf[sk > .6]
    near = float(np.median(body)) if len(body) else 1.0
    dist = np.clip((near - sf) / max(near, .15), 0, 1)
    dist = cv2.GaussianBlur(np.where(sk > .5, 0, np.maximum(dist, .25 * (sk < .5))), (0, 0), 6)
    out, big = sa.copy(), max(h, w) / q * .022 * k
    w0 = 1 - np.clip(sk * 1.6, 0, 1)
    fill = sa * w0[..., None]
    for f in (.3, .65, 1.0):                                       # three discs, blended by distance
        r = max(1, int(big * f))
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        disc = np.clip(r + .5 - np.hypot(xx, yy), 0, 1).astype(np.float32)
        shine = 1 + 3 * look.smooth(look.lum(sa), .5, .95)[..., None]
        n = cv2.filter2D(fill * shine, -1, disc)
        d = cv2.filter2D(w0[..., None].repeat(3, 2) * shine, -1, disc)
        t = np.clip((dist * 1.25 - (f - .35)) / .35, 0, 1)[..., None]
        out = out * (1 - t) + n / np.maximum(d, 1e-3) * t
    out = cv2.resize(np.clip(out, 0, 1) ** (1 / 2.2), (w, h), interpolation=cv2.INTER_CUBIC)
    t = cv2.resize(np.clip(dist * 6, 0, 1), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    out = a * (1 - t) + out * t
    out = look.grain(out, .010, max(1, w / 1600), 3) * t + out * (1 - t)       # the blurred part keeps a little texture, so it does not look pasted
    return a * keep[..., None] + out * (1 - keep[..., None])


def _rgba(p: Path) -> np.ndarray:
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    return np.dstack([im[..., 2::-1], im[..., 3]])


def frame(a: np.ndarray, kind: str, color: str) -> np.ndarray:
    """white, black (or any colour): even border. polaroid: wide foot. thin: a fine line inside."""
    h, w = a.shape[:2]
    s = min(h, w)
    if kind == "thin":
        t, o = max(2, round(s * .0022)), round(s * .035)
        m = np.zeros((h, w, 1), np.float32)
        m[o:h - o, o:w - o] = 1
        m[o + t:h - o - t, o + t:w - o - t] = 0
        return a * (1 - m * .92) + rgb(color or "#ffffff") * m * .92
    e = round(s * .05)
    foot = round(s * .20) if kind == "polaroid" else e
    c = rgb({"white": "#ffffff", "black": "#0a0a0a", "polaroid": "#f7f5ef"}.get(kind, kind))
    out = np.empty((h + e + foot, w + 2 * e, 3), np.float32)
    out[:] = c
    if kind == "polaroid":
        out *= 1 + draw.speckle(*out.shape[:2], s / 1000, 3)[..., None] * .012
    out[e:e + h, e:e + w] = a
    return np.clip(out, 0, 1)


def words(a: np.ndarray, say: str, o, person: np.ndarray | None) -> np.ndarray:
    """Text on the photo; with `behind`, the person stays in front of it."""
    h, w = a.shape[:2]
    m = np.zeros((h, w), np.float32)
    cap = o.text_size * h
    rows = [draw.line(s, o.font, cap, 1.0, .02) for s in say.split("|")]
    rows = [r if r.shape[1] < w * .92 else draw.line(s, o.font, cap * w * .92 / r.shape[1], 1.0, .02) for r, s in zip(rows, say.split("|"))]
    y = {"top": .08, "middle": .5, "bottom": .92}[o.text_at] * h
    tall = sum(r.shape[0] for r in rows) + cap * .3 * (len(rows) - 1)
    y -= {"top": 0, "middle": tall / 2, "bottom": tall}[o.text_at]
    for r in rows:
        x0, y0 = max(0, (w - r.shape[1]) // 2), max(0, round(y))
        t = m[y0:y0 + r.shape[0], x0:x0 + r.shape[1]]
        t[:] = np.maximum(t, r[:t.shape[0], :t.shape[1]])
        y += r.shape[0] + cap * .3
    if person is not None:
        m = m * (1 - person)
    return a * (1 - m[..., None]) + rgb(o.text_color) * m[..., None]


def edit(f: Path, o, ref: dict | None, out: Path = OUT, log=print) -> list[Path]:
    t, cache = time.time(), out / "work" / "cache"
    p = ready(f, cache)
    s = see([p], cache)[0]
    a = load(p)
    h, w = a.shape[:2]
    px = max(h, w) / 1600
    who = None
    if o.blur or o.background or o.cutout or (o.text and o.behind):
        c = cut.subject(p, o.cutter)
        if c is None:
            raise PhotoError(f"no clear person or object found in {f.name}, so its background cannot be changed")
        who = _rgba(c)
    p_ = {k: v for k, v in {"exposure": o.exposure, "contrast": o.contrast, "temp": o.warmth, "sat": o.saturation, "shadows": o.shadows}.items() if v is not None}
    if ref:
        p_["match"] = look.match(a, ref, .65 * o.strength, .6 * o.strength)
    def colour(x):
        x = look.grade(x, p_, px) if p_ else x
        return look.grade(x, o.look, px, 7) if o.look else x
    if o.cutout:
        rgba = np.dstack([colour(who[..., :3]), who[..., 3]])
        q = out / f"{f.stem}_cutout.png"
        retire(q)
        log(f"  {q.name}  {time.time() - t:.0f} s")
        return [save(rgba, q)]
    if o.background:
        a = background(who, o.background, cache, px)
    elif o.blur:
        a = lens(a, who[..., 3], cut.depth(p), o.blur)
    a = colour(a)
    if o.text:
        a = words(a, o.text, o, who[..., 3] if o.behind and who is not None else None)
    at, deg = focus(s), o.turn
    if o.straighten:
        deg = float(np.clip(s["tilt"], -8, 8)) if abs(s["tilt"]) < 8 else 0.0
        if not deg:
            log("  note: no clear horizon found, so the photo was not turned (use --turn 1.5 to set it by hand)")
    if deg:
        a = straighten(a, deg)
    made = []
    for shape in o.shape.split(","):
        b = a if shape == "original" else crop(a, shape, at, bool(s["faces"] or s["people"]))
        if o.frame:
            b = frame(b, o.frame, o.frame_color)
        n = f.stem + "_edit" + ("" if shape == "original" else "_" + shape.replace(":", "x"))
        for q, fn in ((out / f"{n}.jpg", save), (out / "to-post-1080" / f"{n}.jpg", small)):
            retire(q)
            fn(b, q)
        made.append(out / f"{n}.jpg")
        log(f"  {n}.jpg  {b.shape[1]} x {b.shape[0]}  {time.time() - t:.0f} s")
    return made


def background(who: np.ndarray, new: str, cache: Path, px: float) -> np.ndarray:
    """The person on a plain colour, a soft studio wall ("studio"), or another picture. The light of the new picture is gently carried over."""
    h, w = who.shape[:2]
    m = who[..., 3:]
    if Path(new).expanduser().is_file():
        b = load(ready(Path(new).expanduser(), cache))
        z = max(w / b.shape[1], h / b.shape[0])
        b = engine._resample(b, (b.shape[1] - w / z) / 2, (b.shape[0] - h / z) / 2, z, w, h)
        front = look.grade(who[..., :3], {"match": look.match(who[..., :3], look.measure(b), .25, .35)}, px)
    else:
        front = who[..., :3]
        c = rgb("#b9b8b6" if new == "studio" else new)
        yy, xx = np.mgrid[0:1:h * 1j, 0:1:w * 1j].astype(np.float32)
        t = look.smooth(np.hypot((xx - .5) * w / h, yy - .38), 0, .95)[..., None]
        b = np.clip(c * (1.10 - .34 * t), 0, 1) if new == "studio" else np.broadcast_to(c, who[..., :3].shape)
        b = look.grain(b.copy(), .008, px, 5)
    return b * (1 - m) + front * m


def run(target: str, o, out: Path = OUT, log=print) -> list[Path]:
    p = Path(target).expanduser()
    todo = files(p) if p.is_dir() else [p]
    if not todo:
        raise PhotoError(f"no photos in {p}")
    ref = None
    if o.match:
        from .study import fetch
        got = fetch(o.match, log=log)
        ref = look.measure(load(Path(got["pictures"][0])))
    made = []
    with one_at_a_time():
        for f in todo:
            made += edit(f, o, ref, out, log)
    return made
