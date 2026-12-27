"""Niche styles on made-up photos: leaves, a green river, a night with lamps and a person."""
import cv2
import numpy as np
import pytest

from photo_forge import niche
from photo_forge.pics import PhotoError, load, save

EMPTY = {"faces": [], "people": [], "look": [], "tilt": 0, "text": []}


def picture(kind: str) -> np.ndarray:
    rng = np.random.default_rng(len(kind))
    h, w = 400, 320
    a = np.zeros((h, w, 3), np.float32) + np.float32([.45, .62, .90])
    if kind == "leaves":
        a[120:] = np.float32([.25, .48, .12]) * rng.uniform(.3, 1.6, (280, w, 1)).astype(np.float32)
        a[330:] = np.float32([.22, .55, .47])                      # a smooth turquoise river
    elif kind == "night":
        a[:] = .04
        for x in range(30, 300, 60):
            cv2.circle(a, (x, 110), 6, (1.0, .95, .8), -1)
    else:
        a[220:] = np.float32([.5, .4, .3])
        cv2.ellipse(a, (160, 330), (60, 140), 0, 0, 360, (.15, .15, .2), -1)
        cv2.circle(a, (160, 150), 36, (.75, .58, .46), -1)
    return np.clip(a + rng.normal(0, .015, a.shape).astype(np.float32), 0, 1)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    d = tmp_path / "in"
    d.mkdir()
    for k in ("leaves", "night", "person", "leaves two", "person two"):
        save(picture(k.split()[0]), d / f"{k.replace(' ', '-')}.jpg")
    who = {**EMPTY, "faces": [[.39, .28, .22, .19]], "people": [[.3, .28, .4, .72]]}
    monkeypatch.setattr(niche, "see", lambda ps, c: [who if "person" in p.name else EMPTY for p in ps])

    def subject(p):
        if "person" not in p.name:
            return None
        m = np.zeros((400, 320), np.uint8)
        cv2.ellipse(m, (160, 330), (60, 140), 0, 0, 360, 255, -1)
        cv2.circle(m, (160, 150), 36, 255, -1)
        f = tmp_path / (p.stem + "_cut.png")
        cv2.imwrite(str(f), np.dstack([(load(p)[..., ::-1] * 255).astype(np.uint8), m]))
        return f
    monkeypatch.setattr(niche.cut, "subject", subject)
    monkeypatch.setattr(niche, "ready", lambda f, c: f)
    return d


@pytest.fixture
def shots(folder):
    fs = niche.files(folder)
    return {f.stem: niche.Shot(f, f.stem, s) for f, s in zip(fs, niche.see(fs, None))}


@pytest.mark.parametrize("name", list(niche.STYLES))
def test_every_style_gives_a_real_picture(name, shots):
    fn, _, need, _ = niche.STYLES[name]
    pick = [shots["person"], shots["leaves"], shots["night"], shots["leaves-two"]][:need]
    b = fn(pick, 450, 360, 360 / 1080, 4)
    assert b.shape == (450, 360, 3) and np.isfinite(b).all() and np.clip(b, 0, 1).std() > .04
    assert np.array_equal(b, fn(pick, 450, 360, 360 / 1080, 4))


def test_infrared_film_turns_leaves_pink_but_not_the_river(shots):
    b = niche.STYLES["aerochrome"][0]([shots["leaves"]], 400, 320, 320 / 1080, 1)
    leaf, river = b[160:290].mean((0, 1)), b[350:390].mean((0, 1))
    assert leaf[0] > leaf[1] * 1.4
    assert river[1] > river[0]


def test_night_lamps_go_to_the_prism_and_leaves_to_infrared(shots):
    for seed in range(8):
        got = dict((n, p[0].name) for n, p in niche.choose(list(shots.values()), ["prism", "aerochrome"], seed))
        assert got["prism"] == "night" and got["aerochrome"].startswith("leaves")


def test_double_needs_a_person_first(shots):
    for seed in range(8):
        pick = niche.choose(list(shots.values()), ["double"], seed)[0][1]
        assert pick[0].name.startswith("person") and not pick[1].name.startswith("person")


def test_a_set_can_be_repeated_and_originals_stay(folder, tmp_path):
    before = {f: f.read_bytes() for f in niche.files(folder)}
    go = lambda o, **k: niche.run(str(folder), 4, None, "1:1", 240, out=tmp_path / o, log=lambda *_: None, **k)
    one, two = go("a", seed=9), go("b", seed=9)
    assert [f.name for f in one] == [f.name for f in two] and len(one) == 4
    assert load(one[0]).shape == (240, 240, 3)
    assert len({f.name.split("_")[0] for f in one}) == 4
    assert {f: f.read_bytes() for f in niche.files(folder)} == before


def test_one_photo_only_gets_styles_that_need_one(folder, tmp_path):
    made = niche.run(str(folder / "leaves.jpg"), 99, None, "4:5", 200, 1, tmp_path / "c", log=lambda *_: None)
    names = {f.name.split("_")[0] for f in made}
    assert "cyanotype" in names and not names & {"double", "halfframe", "contact", "lightbox"}


def test_unknown_style_names_the_ready_ones(folder):
    with pytest.raises(PhotoError, match="cyanotype"):
        niche.run(str(folder), names="sparkle")
