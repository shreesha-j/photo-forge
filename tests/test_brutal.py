"""The grid poster on made-up people: the grid, the stacked words, the choice of photos, and the script for Photoshop."""
import json

import cv2
import numpy as np
import pytest

from photo_forge import brutal as b
from photo_forge import psd
from photo_forge.pics import PhotoError, load, save


def person(tall: bool, seed: int = 0) -> dict:
    h, w = 900, 600
    v, m = np.full((h, w), .5, np.float32), np.zeros((h, w), np.float32)
    if tall:
        cv2.ellipse(m, (300, 520), (90, 300), 0, 0, 360, 1, -1)
        cv2.circle(m, (300, 190), 55, 1, -1)
        head, touch = (300.0, 135.0, 245.0), {"left": False, "right": False, "bottom": False}
    else:
        cv2.ellipse(m, (300, 900), (300, 420), 0, 0, 360, 1, -1)
        cv2.circle(m, (300, 330), 150, 1, -1)
        head, touch = (300.0, 180.0, 480.0), {"left": False, "right": False, "bottom": True}
    ys, xs = np.where(m > .5)
    v += np.random.default_rng(seed).normal(0, .1, v.shape).astype(np.float32)
    return {"v": np.clip(v, 0, 1), "m": m, "box": (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), "head": head, "touch": touch, "name": "made up"}


@pytest.fixture
def poster():
    return b.layers([person(True), person(False)], 540, "dark", "9.27", "SHADOWS", "HOLLOW", ["ONE", "TWO", "THREE", "FOUR"], "LOOK TWICE", log=lambda *_: None)


def test_tiles_have_their_colours_and_no_overlap(poster):
    a = b.paint(poster)
    assert a.shape == (720, 540, 3) and 0 <= a.min() and a.max() <= 1
    x0, y0, x1, y1 = (round(v * 540) for v in b.GRID["big"])
    assert a[y0 + 4, x1 - 6].mean() > .9 and a[y1 + 4, x1 - 6].mean() < .1      # white tile, black ground
    on = np.zeros((720, 540))
    for g in b.GRID.values():
        x0, y0, x1, y1 = (round(v * 540) for v in g)
        on[y0:y1, x0:x1] += 1
    assert on.max() == 1


def test_words_stack_and_the_last_letter_falls():
    w = 1080
    t = b.words(w, "12.26", "SHADOWS", "HOLLOW", [])
    big = sorted(q["y"] for q in t if q["text"] == "SHADOWS")
    s, h = [q for q in t if q["text"] == "S"], [q for q in t if q["text"] == "H"]
    assert len(big) >= 4 and len(s) >= 4 and len(h) >= 4
    assert np.ptp(np.diff(big)) < .01 and big[-1] == pytest.approx(.3545 * w)
    ends = [q["x"] + q["ink"][1] for q in s] + [q["x"] + q["ink"][1] for q in t if q["text"] == "SHADOWS"]
    assert np.ptp(ends) < .01                                      # one straight right edge
    m = b.typeset(1440, w, t)
    slim, big_tile = b.GRID["slim"], b.GRID["big"]
    assert m[int(slim[1] * w) + 5: int(slim[3] * w), int(slim[0] * w):int(slim[2] * w)].max() < .05      # the letters stay off the tiles
    assert m[int(big_tile[1] * w) + 5: int(big_tile[3] * w), int(big_tile[0] * w):int(big_tile[2] * w)].max() < .05


@pytest.mark.parametrize("word", ["A", "MOONLIGHTING", "ÉTÉ"])
def test_any_word_fits(word):
    for q in b.words(1080, "1.1", word, word, []):
        if not q["turn"]:
            assert q["x"] + q["ink"][0] > 10 and q["x"] + q["ink"][1] < 1070


def test_tall_people_get_the_tall_tiles():
    who = b.choose([person(False), person(True)])
    assert who["tall"][0] == 1 and who["big"][0] == 0
    assert {i for i, _ in b.choose([person(True), person(False), person(True), person(False)]).values()} == {0, 1, 2, 3}
    assert b.choose([person(True)])["slim"] == (0, True)           # one photo only: the second tall tile comes closer


@pytest.mark.parametrize("tile", list(b.GRID))
@pytest.mark.parametrize("tall", [True, False])
def test_cut_edges_never_show(tile, tall):
    p = person(tall)
    v, m, k = b.place(p, tile, 540)
    assert m.max() > .9 and v.shape == m.shape
    if not tall:
        assert m[-1].max() > .9                                    # the photo ended there, so it runs off the tile


def test_badge_keeps_off_the_picture(poster):
    t, q = poster["tiles"][-1], poster["badge"]["at"]
    x0, y0, _, _ = t["at"]
    assert t["mask"][q[1] - y0:q[3] - y0, q[0] - x0:q[2] - x0].mean() < .02


def test_run(tmp_path, monkeypatch):
    p = tmp_path / "a.jpg"
    save(np.full((60, 40, 3), .5, np.float32), p)
    monkeypatch.setattr(b, "see", lambda ps, c: [{"faces": []}])
    monkeypatch.setattr(b, "subject", lambda path, seen: person(True))
    made = b.run(str(p), "dark,pink", width=360, out=tmp_path / "o", log=lambda *_: None)
    assert [f.name for f in made] == ["a_dark.jpg", "a_pink.jpg"] and load(made[0]).shape == (480, 360, 3)
    with pytest.raises(PhotoError, match="no colour called"):
        b.run(str(p), "teal", out=tmp_path / "o")


def test_script_for_photoshop(poster, tmp_path):
    t = psd.brutal(poster, tmp_path / "a.psd", tmp_path / "w", start=False).read_text()
    job = json.loads(t[t.index("{"):t.index(";\n")])
    assert [x["name"] for x in job["tiles"]] == ["date", *b.GRID] and "cut" not in job["tiles"][0]
    assert cv2.imread(job["tiles"][1]["cut"], -1).shape == (720, 540, 4)
    assert sum("box" in x for x in job["type"]) == 1               # only the date lies on its side
