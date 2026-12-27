"""Effects on a made-up photo: a dark figure with a pale face before a bright sky and a darker ground."""
import cv2
import numpy as np
import pytest

from photo_forge import effects as fx
from photo_forge.pics import PhotoError, load, save

FACE = [[.42, .22, .16, .14]]


@pytest.fixture
def scene():
    h, w = 480, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.dstack([.55 + yy * 0, .68 + yy * 0, .85 - yy / h * .1]).astype(np.float32)
    a[300:] = (.45, .40, .25)
    a += np.random.default_rng(1).normal(0, .02, a.shape).astype(np.float32)
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (180, 390), (75, 200), 0, 0, 360, 1, -1)
    cv2.ellipse(m, (180, 140), (32, 42), 0, 0, 360, 1, -1)
    m = cv2.GaussianBlur(m, (0, 0), 1)
    body = np.zeros_like(a) + np.float32([.13, .13, .17]) + (np.sin(yy / 9) * .04)[..., None]
    body[95:185] = np.float32([.80, .62, .50]) * (.7 + .3 * xx[95:185] / w)[..., None]
    a = np.clip(a * (1 - m[..., None]) + body * m[..., None], 0, 1).astype(np.float32)
    sky = np.zeros((h, w), np.float32)
    sky[:300] = 1
    return a, m, sky


def call(name, scene, **more):
    a, m, sky = scene
    o = {"say": "Two *Words*|Below", "labels": "a,b,c,d", "real": True, "sky": sky, "tall": 1.25, **more}
    return np.asarray(fx.FX[name][0](a.copy(), m.copy(), FACE, a.shape[1] / 1080, 5, *([o] if name in fx.WORDS else [])))


@pytest.mark.parametrize("name", list(fx.FX))
def test_every_effect_gives_a_real_picture(name, scene):
    b = call(name, scene)
    assert b.ndim == 3 and b.shape[2] == 3 and np.isfinite(b).all()
    if name != "explainer":
        assert b.shape == scene[0].shape
    assert np.clip(b, 0, 1).std() > .05
    assert np.array_equal(b, call(name, scene))                    # same seed, same picture


def test_dither_has_only_two_colours(scene):
    assert len(np.unique(np.round(call("dither", scene), 3).reshape(-1, 3), axis=0)) == 2


def test_figure_becomes_the_light(scene):
    b, m = call("flashlight", scene), scene[1]
    assert b[m > .95].mean() > .93 > .75 > b[:60].mean()


def test_infrared_is_hot_inside_and_blue_outside(scene):
    b, m = call("infrared", scene), scene[1]
    r, _, bl = b[m > .95].mean(0)
    r2, _, bl2 = b[(m < .02)].mean(0)
    assert r > bl and bl2 > r2


def test_painted_keeps_the_person_and_paints_the_sky_red(scene):
    a, m, _ = scene
    b = call("painted", scene, say=None)
    core = cv2.erode(m, np.ones((9, 9))) > .99
    assert np.abs(b[core] - a[core]).mean() < .01
    r, g, _ = b[120, 90]
    assert r > .7 and g < .3
    assert np.abs(b[:15] - a[:15]).mean() < .01                    # outside the window nothing changes


def test_painted_without_sky_gets_a_red_line(scene):
    b = call("painted", scene, say=None, sky=None)
    assert ((b[..., 0] > .7) & (b[..., 1] < .25)).mean() > .01


def test_a_hat_is_not_half_turned(scene):
    _, m, _ = scene
    q = fx.head_mask(m, FACE)
    assert q[100:170][m[100:170] > .5].min() > .9                  # the whole head, up to its edge
    assert q[260:].max() < .1


def test_dark_clothes_turn_light_but_the_face_does_not(scene):
    a, m, _ = scene
    v = fx.lit(fx.look.lum(a), m, fx.head_mask(m, FACE), a.shape[1] / 1080)
    assert np.median(v[300:][m[300:] > .9]) > .5
    face = v[120:160, 165:195]
    assert np.corrcoef(face.ravel(), fx.look.lum(a)[120:160, 165:195].ravel())[0, 1] > .5


@pytest.fixture
def quick(monkeypatch, scene):
    a, m, sky = scene
    big = lambda q, s: cv2.resize(q, (s[1], s[0]))
    monkeypatch.setattr(fx, "subject_mask", lambda p, im, log=print: (big(m, im.shape), im.copy()))
    monkeypatch.setattr(fx, "see", lambda ps, c: [{"faces": FACE, "people": [[.2, .1, .6, .9]], "saliency": [.5, .5]} for _ in ps])
    monkeypatch.setattr(fx, "focus", lambda s: (.5, .3))
    monkeypatch.setattr(fx.cut, "land", lambda p: None)


@pytest.mark.parametrize("shape,ratio", [("1:1", 1), ("4:5", 1.25), ("9:16", 16 / 9)])
def test_run_writes_the_asked_shape(tmp_path, quick, scene, shape, ratio):
    src = tmp_path / "me.jpg"
    save(scene[0], src)
    before = src.read_bytes()
    made = fx.run(str(src), "crt,painted,explainer", shape, 300, out=tmp_path / "out", say="Hi", log=lambda *_: None)
    assert len(made) == 3
    for f in made:
        b = load(f)
        assert abs(b.shape[0] / b.shape[1] - ratio) < .02 and b.shape[1] == 300
    assert src.read_bytes() == before


def test_unknown_effect_names_the_ready_ones(tmp_path):
    with pytest.raises(PhotoError, match="thermal"):
        fx.run(str(tmp_path / "x.jpg"), "sparkle")
