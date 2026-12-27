import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "montage-forge")]

EMPTY = {"faces": [], "people": [], "look": [], "tilt": 0, "text": []}


def scene(w: int, h: int, seed: int = 0) -> np.ndarray:
    """A made-up landscape: sky, ridge, ground with texture."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:1:h * 1j, 0:1:w * 1j].astype(np.float32)
    sky = np.float32([.45, .62, .88]) * (1 - y[..., None]) + np.float32([.92, .88, .80]) * y[..., None]
    land = np.float32([.32, .38, .22]) + rng.normal(0, .05, (h, w, 1)).astype(np.float32)
    ridge = .55 + .12 * np.sin(x * 5 + seed)
    return np.clip(np.where((y > ridge)[..., None], land, sky), 0, 1)


@pytest.fixture
def shot(tmp_path):
    def make(name="a.jpg", w=900, h=1200, seed=0):
        p = tmp_path / name
        cv2.imwrite(str(p), (scene(w, h, seed)[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 96])
        return p
    return make


@pytest.fixture
def blind(monkeypatch):
    """No Apple Vision: every photo has one face in the upper middle."""
    from photo_forge import engine, make, edit, study
    row = {**EMPTY, "faces": [[.42, .25, .16, .14]], "people": [[.3, .2, .4, .8]], "look": [[.3, .2, .4, .6]]}
    for m in (engine, make, edit, study):
        monkeypatch.setattr(m, "see", lambda ps, cache: [row for _ in ps])


@pytest.fixture
def cutter(monkeypatch):
    """No model: the person is a red oval, written as a png the way cut.subject does it."""
    from photo_forge import cut
    from photo_forge.pics import load

    def subject(jpg, how="model"):
        a = load(jpg)
        h, w = a.shape[:2]
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, (w // 2, int(h * .6)), (w // 5, int(h * .35)), 0, 0, 360, 255, -1, cv2.LINE_AA)
        out = jpg.with_name(jpg.stem + "_cut.png")
        rgb = np.zeros((h, w, 3), np.uint8)
        rgb[:] = (40, 40, 200)                                     # OpenCV order: this is red
        cv2.imwrite(str(out), np.dstack([rgb, m]))
        return out
    monkeypatch.setattr(cut, "subject", subject)
    monkeypatch.setattr(cut, "land", lambda p: subject(p))
    monkeypatch.setattr(cut, "near", lambda p: subject(p))
    monkeypatch.setattr(cut, "depth", lambda p: np.linspace(0, 1, load(p).shape[0], dtype=np.float32)[:, None].repeat(load(p).shape[1], 1))
