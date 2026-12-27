"""The ethereal look on a made-up person: which parts turn, which colours come out, and the script for Photoshop."""
import json

import cv2
import numpy as np
import pytest

from photo_forge import ethereal as e
from photo_forge import psd
from photo_forge.pics import PhotoError, load, save

FACE = [.375, .30, .25, .1875]                                   # x, y, w, h of the made-up face


@pytest.fixture
def person():
    h, w = 800, 600
    a = np.full((h, w, 3), .9, np.float32)
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(a, (300, 760), (170, 280), 0, 0, 360, (.25, .3, .5), -1)
    cv2.circle(a, (300, 290), 112, (.06, .05, .05), -1)          # dark hair
    cv2.ellipse(a, (300, 325), (66, 84), 0, 0, 360, (.80, .60, .48), -1)
    cv2.ellipse(m, (300, 760), (170, 280), 0, 0, 360, 1, -1)
    cv2.circle(m, (300, 290), 112, 1, -1)
    cv2.ellipse(m, (300, 325), (66, 84), 0, 0, 360, 1, -1)
    return np.clip(a + np.random.default_rng(1).normal(0, .01, a.shape).astype(np.float32), 0, 1), m


@pytest.fixture
def layers(person):
    a, m = person
    hair = e.hair_mask(a, m, [FACE])
    return e.layers({"rgb": a, "m": m, "hair": hair, "faces": [FACE]}, 720, 540, 4)


def test_hair_and_not_face(person):
    a, m = person
    h = e.hair_mask(a, m, [FACE])
    assert h[195:215, 280:320].mean() > .8                       # on top of the head
    assert h[300:370, 270:330].mean() < .05                      # the face
    assert h[600:].max() < .05 and h[:100].max() < .05           # clothes, background


def test_seen_from_behind_needs_no_face(person):
    a, m = person
    h = e.hair_mask(a, m, [])
    assert h[200:280, 260:340].mean() > .6 and h[640:].max() < .05


def test_inverted_hair_is_bright_and_the_room_black(layers):
    v = e.grey(layers)
    hair = layers["hair"] > .9
    assert v[hair].mean() > .4 > .1 > v[:60].mean()
    assert v[hair].mean() > e.grey(layers, invert=False)[hair].mean() + .2


@pytest.mark.parametrize("tone", list(e.TONES))
def test_every_colour(layers, tone):
    b = e.finish(layers, tone, "SLOW LIGHT", "ONE MORE")
    assert b.shape == (720, 540, 3) and 0 <= b.min() and b.max() <= 1
    first = (e.TONES[tone] or e.BASE)[0][1]
    want = np.float32([int(first[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    assert np.abs(np.median(b[60:100, 20:120].reshape(-1, 3), 0) - want).max() < .02


def test_title_can_be_left_out(layers):
    a, b = (e.finish(layers, "teal", *t) for t in (("SLOW LIGHT", "ONE MORE"), ("", "")))
    d = np.abs(a - b).max(2)
    assert d[:60].max() > .4 and d[80:].max() == 0


def test_run_leaves_the_photo_alone(person, tmp_path, monkeypatch):
    a, m = person
    p = tmp_path / "me.jpg"
    save(a, p)
    before = p.read_bytes()
    monkeypatch.setattr(e, "see", lambda ps, c: [{"faces": [FACE]}])
    monkeypatch.setattr(e, "parts", lambda path, seen: {"rgb": a, "m": m, "hair": e.hair_mask(a, m, [FACE]), "faces": [FACE]})
    made = e.run(str(p), "teal,ice", width=360, out=tmp_path / "o", log=lambda *_: None)
    assert [f.name for f in made] == ["me_teal.jpg", "me_ice.jpg"] and load(made[0]).shape == (480, 360, 3)
    assert p.read_bytes() == before
    with pytest.raises(PhotoError, match="no colour called"):
        e.run(str(p), "pink", out=tmp_path / "o")


def test_script_for_photoshop(layers, tmp_path):
    """Without starting Photoshop: every layer file is there and the script carries both gradient maps."""
    js = psd.build(layers, "rose", "SLOW LIGHT", "", tmp_path / "a.psd", tmp_path / "w", start=False)
    t = js.read_text()
    job = json.loads(t[t.index("{"):t.index(";\n")])
    for n in ("floor", "person", "hair", "face", "glow", "grain", "dust"):
        assert cv2.imread(job[n], -1).shape[:2] == (720, 540)
    assert cv2.imread(job["person"], -1).shape[2] == 4
    assert [x["name"] for x in job["tones"] if x["on"]] == ["rose"] and len(job["tones"]) == 5
    assert len(job["type"]) == 1 and len(job["base"]) == len(e.BASE)
