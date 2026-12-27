import hashlib
import json

import cv2
import numpy as np
import pytest

from photo_forge import engine, make
from photo_forge.pics import PhotoError, load

NAMES = list(make.recipes())
quiet = lambda *a: None


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_there_are_at_least_five_styles_and_each_names_its_creator():
    assert len(NAMES) >= 5
    for r in make.recipes().values():
        assert r["reference"]["link"].startswith("https://") and r["reference"]["creator"] and r["slots"] and r["about"]


@pytest.mark.parametrize("name", NAMES)
def test_style_renders_and_leaves_originals_alone(name, shot, blind, cutter, tmp_path):
    r = make.recipes()[name]
    own = [shot(f"{i}.jpg", *((900, 1200) if i % 2 else (1200, 900)), i) for i in range(len(r["slots"]))]
    before = [digest(p) for p in own]
    got = make.run(name, use=",".join(map(str, own)), width=360, out=tmp_path / "out", log=quiet)
    assert len(got) == r.get("slides", 1)
    for p in got:
        a = load(p)
        assert a.shape[1] == 360 and abs(a.shape[0] / a.shape[1] - r["size"][1] / r["size"][0]) < .01 and a.std() > .03
        assert (p.parent / "to-post-1080" / p.name).exists()
    assert [digest(p) for p in own] == before


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("shape,ratio", [("4:5", 1.25), ("1:1", 1.0), ("9:16", 16 / 9)])
def test_other_shapes(name, shape, ratio, shot, blind, cutter, tmp_path):
    own = [shot(f"{i}.jpg", 600, 800, i) for i in range(len(make.recipes()[name]["slots"]))]
    for p in make.run(name, use=",".join(map(str, own)), shapes=(shape,), width=216, out=tmp_path / "out", log=quiet):
        a = load(p)
        assert abs(a.shape[0] / a.shape[1] - ratio) < .012


def test_full_size_is_three_times_instagram(shot, blind, cutter):
    r = make.recipes()["torn"]
    assert make.scale(r, [], None) * r["size"][0] == 3240


def test_old_results_are_kept(shot, blind, cutter, tmp_path):
    own = ",".join(str(shot(f"{i}.jpg", 400, 500, i)) for i in range(3))
    for _ in range(2):
        make.run("torn", use=own, width=200, out=tmp_path / "out", log=quiet)
    assert (tmp_path / "out" / "torn.jpg").exists() and len(list((tmp_path / "out" / "_old").glob("torn_*.jpg"))) == 1


def test_colour_cut_out_keeps_red_red(shot, blind, cutter, tmp_path):
    """OpenCV reads blue first; a colour cut-out once came out with red and blue swapped."""
    r = {"name": "t", "size": [400, 500], "slots": ["person"], "layers": [{"type": "fill", "color": "#ffffff"}, {"type": "person", "slot": 0, "at": [200, 50], "height": 400}]}
    a = engine.paint(r, [shot()], .5, tmp_path, log=quiet)
    mid = a[125, 100]
    assert mid[0] > .6 and mid[2] < .3


def test_accent_words_change_colour_between_the_words(shot, blind, tmp_path):
    base = {"type": "text", "font": "heavy", "cap": 60, "at": [20, 40], "within": 330, "color": "#000000", "accent": "#ff0000"}
    a = engine.paint({"name": "t", "size": [400, 200], "slots": [], "layers": [{"type": "fill", "color": "#ffffff"}, {**base, "say": "AB *CD* EF"}]}, [], 2, tmp_path, log=quiet)
    red, black = (a[..., 0] > .8) & (a[..., 1] < .2), a.max(-1) < .2
    xs, bs = np.where(red.any(0))[0], np.where(black.any(0))[0]
    assert len(xs) and not ((bs >= xs.min()) & (bs <= xs.max())).any() and bs.min() < xs.min() and bs.max() > xs.max()


def test_accent_colour_of_a_style(shot, blind, cutter, tmp_path):
    own = ",".join(str(shot(f"{i}.jpg", 400, 500, i)) for i in range(2))
    a = load(make.run("poster", use=own, width=300, color="#1144ff", out=tmp_path / "out", log=quiet)[0])
    assert ((a[..., 2] > .7) & (a[..., 0] < .3)).mean() > .1


def test_best_photo_for_each_spot(shot, monkeypatch, tmp_path):
    ps = [shot("wide.jpg", 800, 600), shot("me.jpg", 600, 800)]
    rows = [{"faces": [], "people": [], "look": [], "tilt": 0, "text": []}, {"faces": [[.4, .2, .2, .2]], "people": [[.2, .1, .6, .85]], "look": [], "tilt": 0, "text": []}]
    monkeypatch.setattr(make, "see", lambda p, c: rows)
    assert [p.name for p in make.pick(["person", "landscape"], ps, tmp_path)] == ["me.jpg", "wide.jpg"]


@pytest.mark.parametrize("call,words", [(lambda: make.recipe("nope"), "no style called"), (lambda: engine.reshape(make.recipes()["torn"], "5:3"), "unknown shape")])
def test_clear_errors(call, words):
    with pytest.raises(PhotoError, match=words):
        call()


def test_empty_folder_says_what_to_do(tmp_path):
    with pytest.raises(PhotoError, match="put photos in"):
        make.gather(make.recipes()["torn"], str(tmp_path), None, tmp_path)


def test_the_turn_is_given_away_while_photoshop_works():
    import fcntl
    import tempfile
    from pathlib import Path

    from photo_forge.make import let_others, one_at_a_time

    def free() -> bool:
        with open(Path(tempfile.gettempdir()) / "photo-forge.lock", "w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                return False
    with one_at_a_time():
        assert not free()
        with let_others():
            assert free()
        assert not free()
