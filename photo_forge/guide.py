"""How-to cards: a sample photo with an invented person, what the style makes of it, and how to take your own."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import draw, niche
from .draw import rgb
from .effects import mix, place
from .pics import PhotoError, ready, save, see

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "library" / "samples"

# style: (title, sample photos, [(what, how), ...])
CARDS = {
    "tintype": ("Silver metal plate", ["tintype"], [
        ("Place", "Beside a big window. A plain wall behind you."),
        ("Light", "Only the window, from one side. Lamps off."),
        ("Phone", "At eye height, one big step away. Waist up."),
        ("You", "Look into the lens. Keep still, no smile.")]),
    "double": ("A landscape inside you", ["double"], [
        ("Place", "Outside, with nothing but sky behind your head."),
        ("Light", "Soft light on a cloudy day or just after sunset."),
        ("Phone", "Level with your ear, exactly from the side."),
        ("You", "Look straight ahead. Plain clothes, dark if you can."),
        ("Also", "Take one landscape: dark trees, a peak, a pale sky.")]),
    "prism": ("Glass prism", ["prism"], [
        ("Place", "A street at night, many small lamps far behind you."),
        ("Light", "Stand near a shop window so your face is lit."),
        ("Phone", "Portrait mode or 2x zoom, waist up."),
        ("You", "Stand still, look past the phone.")]),
    "aerochrome": ("Pink forest", ["aerochrome"], [
        ("Place", "A path with a lot of green leaves around you."),
        ("Light", "Around noon, sun on the leaves."),
        ("Phone", "Ten steps away. You are small, the trees are big."),
        ("You", "Wear white, grey or black. Not green.")]),
    "redscale": ("Burnt orange", ["redscale"], [
        ("Place", "A shore, a roof or a field with an open horizon."),
        ("Light", "The last half hour before sunset, sun behind you."),
        ("Phone", "Low and far enough to see all of you. Tap on the sky."),
        ("You", "Turn sideways. Your outline should be clear and dark.")]),
    "instant": ("Faded instant print", ["instant"], [
        ("Place", "A cafe or kitchen table, a simple wall behind you."),
        ("Light", "Warm afternoon sun through a window."),
        ("Phone", "Across the table, you in the middle."),
        ("You", "Talk and laugh. Take ten photos, keep the least posed.")]),
    "trichrome": ("Three colours of time", ["trichrome"], [
        ("Place", "A safe path or railing with fast water far behind you."),
        ("Light", "A cloudy day is best."),
        ("Phone", "Ten steps away, head to toe. Lean it on something."),
        ("You", "Stand like a statue. Only the water moves.")]),
    "halfframe": ("Two small frames", ["halfframe-a", "halfframe-b"], [
        ("Idea", "Two photos that belong together: one near, one far."),
        ("Near", "Hands, a cup, shoes, a ticket. By a window."),
        ("Far", "The same day, you small on a road, from behind."),
        ("Phone", "Upright for both.")]),
}


def shots(name: str, cache: Path) -> list[niche.Shot]:
    fs = [SAMPLES / f"{n}.jpg" for n in CARDS[name][1]]
    if name == "double":
        fs.append(SAMPLES / "double-view.jpg")
    for f in fs:
        if not f.exists():
            raise PhotoError(f"sample photo is missing: {f}")
    ok = [ready(f, cache) for f in fs]
    return [niche.Shot(r, f.stem, s) for r, f, s in zip(ok, fs, see(ok, cache))]


def card(name: str, before: list[np.ndarray], after: np.ndarray, h: int, w: int) -> np.ndarray:
    title, _, rows = CARDS[name]
    u = w / 1080
    page = (np.zeros((h, w, 3), np.float32) + rgb("#f3efe6")).astype(np.float32)
    ink, red = rgb("#1b1a18"), rgb("#c5402a")

    def put(t, x, y, c=ink, k=1.0):                                # x, y: the left end of the line and the top of its capitals
        nonlocal page
        page = mix(page, np.broadcast_to(c, page.shape), place((h, w), t, x + t.shape[1] / 2, y) * k)

    put(draw.line(title, "heavy", 42 * u), 48 * u, 58 * u)
    pw, ph, y0 = round(480 * u), round(600 * u), round(176 * u)
    for i, (word, c) in enumerate((("1  Take this", ink), ("2  Get this", red))):
        put(draw.line(word, "avenir bold", 17 * u), (48 + i * 504) * u, 138 * u, c)
    x0 = round(48 * u)
    if len(before) == 1:
        page[y0:y0 + ph, x0:x0 + pw] = before[0]
    else:                                                          # two upright photos side by side
        for i, b in enumerate(before[:2]):
            x = x0 + i * (pw - b.shape[1])
            page[y0:y0 + ph, x:x + b.shape[1]] = b
    x1 = round(552 * u)
    page[y0:y0 + ph, x1:x1 + pw] = cv2.resize(after, (pw, ph), interpolation=cv2.INTER_AREA)
    top, step = 836, min(90, 420 / len(rows))
    for i, (what, how) in enumerate(rows):
        y = (top + i * step) * u
        page[round(y):round(y) + max(1, round(1.2 * u)), x0:w - x0] = rgb("#cfc8ba")
        t = draw.line(how, "avenir medium", 21 * u)
        if t.shape[1] > 836 * u:
            t = draw.line(how, "avenir medium", 21 * u * 836 * u / t.shape[1])
        put(draw.line(what, "avenir bold", 21 * u), 48 * u, y + (step / 2 - 10) * u, red)
        put(t, 196 * u, y + (step / 2 - 10) * u)
    put(draw.line("The person in the sample is computer-made, not real.", "avenir medium", 12.5 * u), 48 * u, 1298 * u, k=.62)
    return np.clip(page, 0, 1)


def run(names: str | None = None, width: int = 2160, seed: int = 5, out: Path | None = None, log=print) -> list[Path]:
    from .make import OUT, one_at_a_time, retire, small
    out = out or OUT / "how-to"
    todo = list(CARDS) if not names or names == "all" else [n.strip() for n in names.split(",")]
    for n in todo:
        if n not in CARDS:
            raise PhotoError(f"no how-to card for {n}. Ready: {', '.join(CARDS)}")
    made = []
    with one_at_a_time():
        for n in todo:
            s = shots(n, out / "work" / "cache")
            w, h = width, round(width * 1.25)
            after = np.clip(niche.STYLES[n][0](s, h, w, w / 1080, seed), 0, 1).astype(np.float32)
            u = w / 1080
            two = n == "halfframe"
            before = [q.fit(round(600 * u), round((234 if two else 480) * u)) for q in (s if two else s[:1])]
            page = card(n, before, after, h, w)
            for q, a, fn in ((out / f"{n}.jpg", page, save), (out / "to-post-1080" / f"{n}.jpg", page, small), (out / "results" / f"{n}.jpg", after, small)):   # samples are about 900 wide: no bigger results
                retire(q)
                fn(a, q)
            made.append(out / f"{n}.jpg")
            log(f"  {n}")
    return made
