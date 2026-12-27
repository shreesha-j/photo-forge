"""Photos + recipe -> finished files."""
from __future__ import annotations

import copy
import fcntl
import json
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import cv2

from . import engine
from .pics import PLAIN, ROOT, PhotoError, files, load, ready, save, see

RECIPES, MINE, OUT = ROOT / "recipes", ROOT / "my-photos", ROOT / "my-edits"
GUIDE = """Put your photos here, then run:  ./photo make all

photos/       everything. The tool picks what suits each style by itself (faces, people, upright or wide).
film-frame/   optional: every photo in here becomes its own film frame.
cover/        optional: 1 = you from head to toe, 2 and 3 = two portraits.
torn/         optional: 1 = the big photo on the right, 2 and 3 = the two on the left.
poster/       optional: 1 = a mountain or skyline under a clear sky, 2 = a wide landscape.
carousel/     optional: 1 to 6, in the order they appear.
cover-story/  optional: 1 = you from the waist up, 2 = you standing, 3 and 4 = two close portraits (use one person for all four).

Files are used in name order (1.jpg, 2.jpg, ...). jpg, png, heic, RAW and PSD work. Your files are only read, never changed.
"""


HELD: list = []


@contextmanager
def one_at_a_time():
    """Two big pictures at once would fill the memory; the second one waits."""
    with open(Path(tempfile.gettempdir()) / "photo-forge.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        HELD.append(f)
        try:
            yield
        finally:
            HELD.remove(f)


@contextmanager
def let_others():
    """Gives the turn away while Photoshop works: its own script may be waiting for a picture from here."""
    for f in HELD:
        fcntl.flock(f, fcntl.LOCK_UN)
    try:
        yield
    finally:
        for f in HELD:
            fcntl.flock(f, fcntl.LOCK_EX)


def recipes() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted(RECIPES.glob("*.json"))}


def recipe(name: str) -> dict:
    p = Path(name).expanduser()
    if p.suffix == ".json" and p.is_file():
        return {"name": p.stem, **json.loads(p.read_text())}
    if name not in recipes():
        raise PhotoError(f"no style called {name}. Ready: {', '.join(recipes())}. A path to a recipe .json works too")
    return recipes()[name]


def setup() -> Path:
    for d in ("photos", *recipes()):
        (MINE / d).mkdir(parents=True, exist_ok=True)
    (MINE / "READ ME.txt").write_text(GUIDE)
    return MINE


def _score(want: str, s: dict, w: int, h: int) -> float:
    """How well a photo fits a spot."""
    p = max(s["people"], key=lambda b: b[2] * b[3], default=None)
    face = max((b[2] * b[3] for b in s["faces"]), default=0)
    v = 0.0
    if "person" in want:
        v += 2 * bool(s["faces"]) + (2 if p else -4) + min(1, face * 40)
    if want == "whole person" and p:
        v += 4 * (p[1] + p[3] < .985 and p[1] > .01) + 2 * p[3] + 2 * (h > w)
    if want in ("upright", "landscape", "mountain", "wide"):
        v -= 1.5 * bool(p) if want != "upright" else 0
        v += 2 * ((h > w) if want == "upright" else (w > h))
    return v


def pick(slots: list[str], pool: list[Path], cache: Path) -> list[Path]:
    """The best photo for each spot, none twice while there are enough."""
    got = see(pool, cache)
    size = [cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8).shape for p in pool]
    left, out = list(range(len(pool))), []
    for want in slots:
        left = left or list(range(len(pool)))
        i = max(left, key=lambda j: (_score(want, got[j], size[j][1], size[j][0]), -j))
        left.remove(i)
        out.append(pool[i])
    return out


def gather(r: dict, photos: str | None, use: str | None, cache: Path) -> list[Path]:
    """Ready copies for this recipe: named files, else the style's own folder, else the best from photos/."""
    slots = r.get("slots", ["any"])
    if use:
        own = [Path(u.strip()).expanduser() for u in use.split(",") if u.strip()]
        return [ready(f, cache) for f in own]
    base = Path(photos).expanduser() if photos else MINE
    if photos and not base.is_dir():
        raise PhotoError(f"no such folder: {base}")
    own = files(base / r["name"])
    if own:
        got = [ready(f, cache) for f in own]
        if r.get("each") or len(got) >= len(slots):
            return got
        rest = [ready(f, cache) for f in files(base / "photos")]
        return got + (pick(slots[len(got):], rest, cache) if rest else [])
    pool = files(base / "photos") or files(base)
    if not pool:
        raise PhotoError(f"put photos in {base / 'photos'} first (jpg, png, heic, RAW and PSD work)")
    return pick(slots, [ready(f, cache) for f in pool], cache)


def scale(r: dict, photos: list[Path], width: int | None) -> float:
    """Pixels per design unit. A one-photo style keeps the photo's own pixels; layouts are 3240 wide (three times Instagram)."""
    w = r["size"][0]
    if width:
        return width / w
    if r.get("native"):
        h0, w0 = load(photos[0]).shape[:2]
        w1, h1 = r["size"][0] - 281 * w / 1052, r["size"][1] - 50 * w / 1052
        return float(min(w0 / w1, h0 / h1, 5200 / w))
    return r.get("out", 3240) / w


def retire(p: Path) -> None:
    """An older result moves to _old/ instead of being overwritten."""
    if p.exists():
        old = p.parent / "_old"
        old.mkdir(exist_ok=True)
        shutil.move(str(p), str(old / f"{p.stem}_{time.strftime('%Y%m%d-%H%M%S', time.localtime(p.stat().st_mtime))}{p.suffix}"))


def small(a, out: Path) -> Path:
    """The copy to post: 1080 wide, shrunk and sharpened here so the app does not have to."""
    k = 1080 / a.shape[1]
    b = engine._resample(a, 0, 0, k, 1080, round(a.shape[0] * k)) if k < 1 else a
    return save(b, out, 95)


def make(r: dict, photos: list[Path], shape: str = "own", width: int | None = None, words: dict | None = None, seed: int = 0, out: Path = OUT, tag: str = "", log=print) -> list[Path]:
    r = engine.reshape(r, "" if shape == "own" else shape)
    px, t = scale(r, photos, width), time.time()
    cache = out / "work" / "cache"
    a = engine.paint(r, photos, px, cache, words, seed, log)
    n, W = r.get("slides", 1), round(r["size"][0] * px)
    name = r["name"] + (f"_{tag}" if tag else "") + ("" if shape in ("own", "") else "_" + shape.replace(":", "x"))
    made = []
    for i in range(n):
        f = f"{name}_{i + 1}" if n > 1 else name
        part = a[:, i * W:(i + 1) * W]
        for p, fn in ((out / f"{f}.jpg", save), (out / "to-post-1080" / f"{f}.jpg", small)):
            retire(p)
            fn(part, p)
        made.append(out / f"{f}.jpg")
    if n > 1:                                                      # the joined strip, to see the whole at once
        retire(out / f"{name}_all.jpg")
        k = min(1, 5400 / a.shape[1])
        save(engine._resample(a, 0, 0, k, round(a.shape[1] * k), round(a.shape[0] * k)) if k < 1 else a, out / f"{name}_all.jpg")
    log(f"  {name}: {n} picture(s), {W} x {a.shape[0]}, {time.time() - t:.0f} s")
    return made


def run(name: str, photos=None, use=None, shapes=("own",), width=None, words=None, color=None, seed=0, out: Path = OUT, log=print) -> list[Path]:
    r = copy.deepcopy(recipe(name))
    if color and r.get("accent"):
        dark = "#" + "".join(f"{round(int(color.lstrip('#')[i:i + 2], 16) * .30):02x}" for i in (0, 2, 4)) if len(color.lstrip("#")) == 6 else "#1a1a1a"
        t = json.dumps(r).replace(r["accent"], color)
        for c in r.get("accent_ink", []):                          # small type printed on the accent: a dark shade of the new colour
            t = t.replace(c, dark)
        r = json.loads(t)
    elif color:
        log(f"  note: {name} has no accent colour to change")
    pics = gather(r, photos, use, out / "work" / "cache")
    made = []
    with one_at_a_time():
        for shape in shapes:
            for i, group in enumerate([[p] for p in pics] if r.get("each") and (use or len(pics) > len(r["slots"])) else [pics]):
                made += make(r, group, shape, width, words, seed, out, str(i + 1) if r.get("each") and len(pics) > 1 else "", log)
    return made


__all__ = ["PLAIN", "gather", "make", "pick", "recipe", "recipes", "run", "setup"]
