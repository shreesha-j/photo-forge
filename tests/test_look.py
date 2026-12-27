import cv2
import numpy as np
import pytest
from conftest import scene

from photo_forge import look


@pytest.mark.parametrize("name", [n for n in look.LOOKS])
def test_every_look_stays_in_range(name):
    a = look.grade(scene(300, 400), name, .3)
    assert a.shape == (400, 300, 3) and a.min() >= 0 and a.max() <= 1 and np.isfinite(a).all()


def test_mono_is_grey():
    a = look.grade(scene(200, 200), "studio mono")
    assert np.ptp(a, axis=2).max() < 1e-5


@pytest.mark.parametrize("name", ["daylight film", "sunny", "night film"])
def test_hazy_sky_does_not_break_into_patches(name):
    """A pale sky whose hue is only noise once came out in hard-edged blotches."""
    rng = np.random.default_rng(1)
    y = np.linspace(0, 1, 500, dtype=np.float32)[:, None, None]
    sky = (np.float32([.66, .74, .90]) * (1 - y) + np.float32([.84, .85, .87]) * y).repeat(400, 1)
    blocks = cv2.resize(rng.normal(0, .006, (63, 50, 3)).astype(np.float32), (400, 500), interpolation=cv2.INTER_NEAREST)
    p = {k: v for k, v in look.LOOKS[name].items() if k not in ("grain", "vignette", "bloom", "halo")}
    before, after = look.lum(sky + blocks), look.lum(look.grade(np.clip(sky + blocks, 0, 1), p))
    step = lambda v: np.abs(np.diff(v, axis=1)).max()
    assert step(after) < 3 * step(before)


def test_match_moves_towards_the_reference():
    src, ref = scene(300, 300), np.clip(scene(300, 300, 3) * [1.0, .8, .6], 0, 1).astype(np.float32)
    m = look.measure(ref)
    out = look.grade(src, {"match": look.match(src, m)})
    lab = lambda a: cv2.cvtColor(a.astype(np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3).mean(0)
    assert np.linalg.norm(lab(out) - lab(ref)) < .9 * np.linalg.norm(lab(src) - lab(ref))


def test_match_leaves_skin_mostly_alone():
    a = np.zeros((40, 80, 3), np.float32)
    a[:, :40], a[:, 40:] = [.78, .56, .44], [.45, .50, .56]        # skin beside grey-blue
    m = {"curve": list(np.linspace(0, 100, 65)), "ab": [[0, -9]] * 3, "chroma": [1, 1, 1]}
    lab = lambda v: cv2.cvtColor(v, cv2.COLOR_RGB2LAB)
    d = np.abs(lab(look._apply_match(a, m)) - lab(a))[..., 2]
    assert d[:, :40].mean() < .5 * d[:, 40:].mean()


def test_palette_has_the_colours_asked_for():
    assert len(look.palette([scene(100, 100)], 8)) == 8
