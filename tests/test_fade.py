"""The halftone fade on a made-up photo: a red wall, a pale figure."""
import json

import cv2
import numpy as np
import pytest

from photo_forge import fade as f
from photo_forge import psd
from photo_forge.pics import load, save


@pytest.fixture
def photo():
    h, w = 800, 600
    a = np.zeros((h, w, 3), np.float32) + np.float32([.66, .08, .06])
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (320, 620), (90, 420), 0, 0, 360, 1, -1)
    a = a * (1 - m[..., None]) + np.float32([.93, .86, .80]) * m[..., None]
    a = np.clip(a + np.random.default_rng(1).normal(0, .01, a.shape).astype(np.float32), 0, 1)
    ys, xs = np.where(m > .5)
    return {"rgb": a, "cut": a, "m": m, "box": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), "faces": [], "name": "made up"}


@pytest.fixture
def layers(photo):
    return f.layers(photo, 540, "ROAM", "one\ntwo", "three", None, log=lambda *_: None)


def test_colour_comes_from_the_photo(photo):
    r, g, b = f.colours(photo["rgb"], photo["m"], [])[0]
    assert r > .35 and g < .25 and b < .25


def test_paper_above_photo_below(layers):
    a = f.paint(layers)
    assert a.shape == (720, 540, 3) and 0 <= a.min() and a.max() <= 1
    assert np.abs(np.median(a[90:120, 30:200].reshape(-1, 3), 0) - f.rgb(f.PAPER)).max() < .03
    assert np.abs(np.median(a[-60:, 10:80].reshape(-1, 3), 0) - np.float32([.66, .08, .06])).max() < .08
    assert layers["alpha"][-100:].min() > .99 and layers["alpha"][:120].max() < .01


def test_the_subject_stands_before_the_title(layers):
    t = layers["title"]
    band = slice(round(t["y"] - t["high"]), round(t["y"]))
    m, ink = layers["m"][band], layers["ink"][band]
    assert .05 < m.mean() < .5 and max(f.hidden(t, layers["m"], t["y"] - t["high"])) < .97
    a = f.paint(layers)[band]
    both = (m > .99) & (ink > .99)
    assert both.sum() > 100 and np.abs(a[both] - layers["fig"][band][both]).mean() < .03


@pytest.mark.parametrize("word", ["OH", "STILL", "SOMEWHERE ELSE"])
def test_any_word_fills_the_width_or_stays_inside(word):
    t, _ = f.lines(1080, word, "", "", .4, np.zeros(3), "")
    x = np.where(f.typeset(1440, 1080, t).max(0) > .3)[0]
    assert x[0] >= 8 and x[-1] <= 1072 and t["high"] <= .26 * 1080


def test_grain_is_even():
    n = f.worms(300, 300, 4, 1)
    for level in (.2, .5, .8):
        assert (n < level).mean() == pytest.approx(level, abs=.04)
    assert np.std([n[y:y + 50, x:x + 50].mean() for y in range(0, 300, 50) for x in range(0, 300, 50)]) < .03


def test_run_and_photoshop_script(photo, layers, tmp_path, monkeypatch):
    p = tmp_path / "wall.jpg"
    save(photo["rgb"], p)
    monkeypatch.setattr(f, "see", lambda ps, c: [{"faces": []}])
    monkeypatch.setattr(f, "subject", lambda path, seen: photo)
    made = f.run(str(p), variants=2, width=360, out=tmp_path / "o", log=lambda *_: None)
    assert made[0].name == "wall.jpg" and load(made[0]).shape == (480, 360, 3)
    t = psd.fade(layers, tmp_path / "a.psd", tmp_path / "w", start=False).read_text()
    job = json.loads(t[t.index("{"):t.index(";\n")])
    assert job["title"]["text"] == "ROAM" and [x["text"] for x in job["type"]] == ["one", "two", "three", "ORIGINAL"]
    for n in ("photo", "dots", "shade", "shadow", "cut", "stamp"):
        assert cv2.imread(job[n], -1).shape == (720, 540, 4)
