"""combo.py and poster.py on a made-up person: every material and style, the layer list, and the script for Photoshop."""
import json

import cv2
import numpy as np
import pytest

from photo_forge import combo, poster, psd
from photo_forge.pics import PhotoError, load, save

W = 360


def person(bottom: bool = True) -> dict:
    h, w = 900, 700
    y, x = np.mgrid[:h, :w].astype(np.float32)
    a = np.stack([.35 + .3 * x / w, .5 + .2 * y / h, .75 - .3 * y / h], -1)
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (380, 900 if bottom else 560), (190, 480 if bottom else 270), 0, 0, 360, 1, -1)
    cv2.circle(m, (380, 330), 95, 1, -1)
    m = cv2.GaussianBlur(m, (0, 0), 1.5)
    skin = np.float32([.80, .58, .45]) * (.75 + .25 * np.sin(x / 40) * np.sin(y / 33))[..., None]
    a = np.clip(a * (1 - m[..., None]) + skin * m[..., None] + np.random.default_rng(1).normal(0, .015, a.shape).astype(np.float32), 0, 1).astype(np.float32)
    ys, xs = np.where(m > .5)
    v = a.mean(-1)
    return {"rgb": a, "v": np.clip((v - .2) * 1.6, 0, 1).astype(np.float32), "m": m, "box": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), "head": (380.0, 235.0, 425.0),
            "touch": {"left": False, "right": False, "bottom": bottom}, "name": "made up"}


BOTH = [(combo, q) for q in combo.MATERIALS] + [(poster, q) for q in poster.NAMES]


@pytest.mark.parametrize("mod,name", BOTH)
@pytest.mark.parametrize("kind", ["half", "whole", "no head"])
def test_every_look_paints(mod, name, kind):
    p = person(kind == "half")
    if kind == "no head":
        p["head"] = None
    L = mod.layers(p, W, name)
    a = combo.paint(L)
    assert a.shape == (480, W, 3) and np.isfinite(a).all() and a.std() > .05
    for q in L["stack"]:
        if "text" in q:
            assert q["font"] and 0 <= q["y"] <= 480 and q["size"] > 0
            if len(q["text"]) > 1:
                cols = np.where(combo.typeset(480, W, q).max(0) > .3)[0]
                assert len(cols) and cols[0] >= 0 and cols[-1] <= W - 1
        else:
            assert np.broadcast_shapes(np.shape(q["rgb"]), (480, W, 3)) == (480, W, 3) and (q["a"] is None or q["a"].shape == (480, W))


@pytest.mark.parametrize("mod,name", BOTH)
def test_long_words_stay_inside(mod, name):
    L = mod.layers(person(), W, name, "Somewhere beyond everything", None)
    title = [q for q in L["stack"] if "text" in q and q["size"] > .05 * W]
    for q in title:
        long = combo.draw.font(q["face"], 1000).getlength(q["text"]) / 1000 * q["size"] * q["sx"]
        assert q["x"] > -.05 * W and q["x"] + long < 1.06 * W, q["text"]


def test_words_are_replaced_in_order():
    assert combo.say("chrome", "don't", "A\\nB / / C")[:4] == ["DON'T", "A\nB", "SOURCE\nONE PHOTOGRAPH", "C"]
    assert combo.say("foil", "one two three four", None)[0].count("\n") == 2
    assert poster.say("soft-future", "stay right here", None)[0] == "stay right\nhere"
    assert poster.say("ink-draft", "a\\nb", " x ")[:2] == ["a b", "x"]


def test_frame_error_never_copies_the_face():
    p = person()
    y, x = np.mgrid[:900, :700]
    p["rgb"] = np.full((900, 700, 3), .5, np.float32)
    p["rgb"][(np.hypot(x - 380, y - 330) < 80)] = (0, 1, 0)       # the face is the only green thing
    for seed in range(6):
        a = combo.paint(poster.layers(p, W, "frame-error", seed=seed))
        green = ((a[..., 1] > .7) & (a[..., 0] < .4)).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(green)
        assert sum(q[4] > 60 for q in st[1:]) == 1


def test_clipped_layers_stay_inside_their_base():
    h, w = 40, 40
    base = np.zeros((h, w), np.float32)
    base[10:20, 10:20] = 1
    a = combo.paint({"w": w, "h": h, "stack": [combo.lay("g", np.zeros(3, np.float32)), combo.lay("b", np.ones(3, np.float32), base), combo.lay("c", np.float32([1, 0, 0]), np.ones((h, w), np.float32), clip=True)]})
    assert (a[15, 15] == [1, 0, 0]).all() and (a[30, 30] == 0).all()


def test_run_and_photoshop_script(tmp_path, monkeypatch):
    f = tmp_path / "a.jpg"
    save(np.full((60, 40, 3), .5, np.float32), f)
    for mod, names, n in ((combo, "gold,glass", 2), (poster, "Cloud Core,type-riot", 2)):
        monkeypatch.setattr(mod, "see", lambda ps, c: [{"faces": []}])
        monkeypatch.setattr(mod, "subject", lambda path, seen: person())
        made = mod.run(str(f), names, width=W, out=tmp_path / "o", log=lambda *_: None)
        assert len(made) == n and load(made[0]).shape == (480, W, 3)
        with pytest.raises(PhotoError, match="Ready"):
            mod.run(str(f), "nothing", out=tmp_path / "o")
    L = combo.layers(person(), W, "foil")
    t = psd.combo(L, tmp_path / "a.psd", tmp_path / "w", start=False).read_text()
    job = json.loads(t[t.index("{"):t.index(";\n")])
    assert len(job["stack"]) == len(L["stack"]) and all(q["mode"] in ("normal", "multiply", "screen") for q in job["stack"])
    assert [q["text"] for q in job["stack"] if "text" in q][:3] == ["Drawn", "by the", "light"]
    assert all(cv2.imread(q["file"], -1).shape[:2] == (480, W) for q in job["stack"] if "file" in q)


def test_a_table_row_with_one_text_leaves_no_empty_layer(tmp_path):
    L = combo.layers(person(), W, "chrome", "T", "A / B")
    assert all(q["text"].strip() for q in L["stack"] if "text" in q)
    L["stack"].append({**next(q for q in L["stack"] if "text" in q), "text": " "})
    t = psd.combo(L, tmp_path / "a.psd", tmp_path / "w", start=False).read_text()
    job = json.loads(t[t.index("{"):t.index(";\n")])
    assert all(q.get("text", "x").strip() and ("text" in q or "file" in q) for q in job["stack"])
