import json
import urllib.error

import cv2
import numpy as np
import pytest
from conftest import EMPTY, scene

from photo_forge import make, study
from photo_forge.pics import PhotoError, load

quiet = lambda *a: None


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "HOME", tmp_path / "refs")
    return tmp_path / "refs"


@pytest.mark.parametrize("link,name", [("https://www.instagram.com/p/C6W6CA5uzQ6/?img_index=2", "C6W6CA5uzQ6"), ("https://www.instagram.com/someone/p/AbC-1/", "AbC-1"),
                                       ("https://www.pinterest.com/pin/489203578298583082/", "489203578298583082"), ("https://in.pinterest.com/pin/a-nice-poster--123456/", "123456"), ("my shot (1).png", "my-shot-1")])
def test_link_names(link, name):
    assert study.job_id(link) == name


def test_layout_is_found_with_block_and_photo():
    a = np.full((1000, 800, 3), .9, np.float32)
    a[100:500, 100:700] = [.95, .5, .2]
    a[600:900, 80:480] = scene(400, 300)
    fr, ground = study.frames(a, [])
    kinds = {f["kind"]: f["at"] for f in fr}
    assert ground.startswith("#e") and set(kinds) == {"block", "photo"}
    assert np.allclose(kinds["block"], [.125, .1, .75, .4], atol=.02) and np.allclose(kinds["photo"], [.1, .6, .5, .3], atol=.02)


def test_picture_on_a_block_is_split():
    a = np.full((1000, 800, 3), .9, np.float32)
    a[100:700, 150:650] = [.95, .5, .2]
    a[600:850, 40:760] = scene(720, 250)
    fr, _ = study.frames(a, [])
    assert sorted(f["kind"] for f in fr) == ["block", "photo"]


def test_a_sky_is_not_a_block():
    a = np.full((1000, 800, 3), .02, np.float32)
    a[50:950, 60:740] = scene(680, 900)
    fr, _ = study.frames(a, [])
    assert [f["kind"] for f in fr] == ["photo"]


def test_tilted_photo_keeps_a_small_angle():
    a = np.full((900, 900, 3), .95, np.float32)
    M = cv2.getRotationMatrix2D((200, 150), 6, 1)
    M[:, 2] += 220
    t = cv2.warpAffine(scene(400, 300) * .6, M, (900, 900), dst=a.copy(), borderMode=cv2.BORDER_TRANSPARENT)
    fr, _ = study.frames(t, [])
    assert len(fr) == 1 and abs(abs(fr[0]["rot"]) - 6) < 1.5 and fr[0]["at"][2] > fr[0]["at"][3]


def test_wording_is_never_copied():
    t = "HEADING BACK West 2026 VOL. 0138"
    s = study.stand_in(t)
    assert len(s.split()) == len(t.split()) and not {"HEADING", "BACK", "West", "2026", "0138"} & set(s.split()) and s.split()[0].isupper()


def test_local_picture_to_finished_edit(home, shot, monkeypatch, blind, cutter, tmp_path):
    a = np.full((1000, 800, 3), .9, np.float32)
    a[100:600, 100:700] = scene(600, 500)
    f = tmp_path / "ref.png"
    cv2.imwrite(str(f), (a[..., ::-1] * 255).astype(np.uint8))
    row = {**EMPTY, "text": [{"text": "SOME TITLE", "conf": .9, "box": [.2, .75, .5, .06]}]}
    monkeypatch.setattr(study, "see", lambda ps, c: [row])
    folder, r = study.study(str(f), quiet)
    assert r["slots"] and "SOME TITLE" not in json.dumps(r) and (folder / "study.jpg").exists()
    got = make.run(str(folder / "recipe.json"), use=str(shot()), width=240, out=tmp_path / "out", log=quiet)
    b = load(got[0])
    assert b.shape[:2] == (300, 240) and abs(b[5, 5].mean() - .9) < .03 and np.abs(b[60:150, 60:180] - .9).mean() > .1


def test_a_corrected_recipe_is_not_overwritten(home, shot, monkeypatch, blind):
    f = shot("r.jpg")
    folder, _ = study.study(str(f), quiet)
    (folder / "recipe.json").write_text('{"name": "mine"}')
    assert study.study(str(f), quiet)[1] == {"name": "mine"}


def test_refusal_is_reported_plainly(home, monkeypatch):
    def no(url):
        raise urllib.error.HTTPError(url, 403, "Forbidden", None, None)
    monkeypatch.setattr(study, "_get", no)
    with pytest.raises(PhotoError, match="screenshot"):
        study.fetch("https://www.pinterest.com/pin/1/", log=quiet)


def test_pin_page_gives_picture_and_creator(home, monkeypatch, shot):
    img = shot().read_bytes()
    page = ('<meta property="og:image" content="https://i.pinimg.com/736x/aa/bb.jpg"><meta property="og:title" content="A &amp; B">'
            '"https://i.pinimg.com/originals/aa/bb.jpg" "nativeCreator":{"fullName":"Some Maker","username":"maker"}').encode()
    asked = []
    monkeypatch.setattr(study, "_get", lambda u: (asked.append(u), (page if "/pin/" in u else img, "", u))[1])
    got = study.fetch("https://www.pinterest.com/pin/77/", log=quiet)
    assert got["creator"] == "Some Maker (@maker)" and got["title"] == "A & B" and asked[1] == "https://i.pinimg.com/originals/aa/bb.jpg"
    study.fetch("https://www.pinterest.com/pin/77/", log=quiet)
    assert len(asked) == 2                                         # fetched once, then kept


def test_not_a_picture(home, tmp_path):
    with pytest.raises(PhotoError, match="not a picture or a link"):
        study.fetch(str(tmp_path / "x.txt"), log=quiet)


def test_side_by_side(shot, tmp_path):
    p = study.pair(shot("a.jpg"), shot("b.jpg", seed=2), tmp_path / "p.jpg", [(.1, .1, .3)])
    assert load(p).shape[1] == 640
