import cv2
import numpy as np
import pytest

from photo_forge import cut, edit
from photo_forge.cli import parser
from photo_forge.pics import PhotoError, load, ready


def do(f, tmp_path, *more):
    o = parser().parse_args(["edit", str(f), *more])
    return edit.run(str(f), o, tmp_path / "out", lambda *a: None)


def test_crops_have_the_right_shape_and_full_size(shot, blind, tmp_path):
    a, b, c = (load(p) for p in do(shot(w=900, h=1200), tmp_path, "--shape", "4:5,1:1,9:16"))
    assert a.shape[:2] == (1125, 900) and b.shape[:2] == (900, 900) and c.shape[:2] == (1200, 675)


def test_plain_copy_is_nearly_the_same(shot, blind, tmp_path):
    f = shot()
    assert np.abs(load(do(f, tmp_path)[0]) - load(f)).mean() < .01


def test_straighten_turns_a_crooked_horizon_level(tmp_path, monkeypatch):
    """The turn once went the wrong way and doubled the slope. Uses Apple Vision for real."""
    a = np.zeros((900, 1200, 3), np.uint8)
    a[:450], a[450:] = (230, 190, 150), (60, 70, 50)
    M = cv2.getRotationMatrix2D((600, 450), 4, 1.2)
    f = tmp_path / "sea.jpg"
    cv2.imwrite(str(f), cv2.warpAffine(a, M, (1200, 900), borderMode=cv2.BORDER_REPLICATE))
    slope = lambda v: abs(float(np.diff([(v[:, x].mean(-1) > .45).sum() for x in (60, v.shape[1] - 60)])[0]))
    row = edit.see([ready(f, tmp_path / "c")], tmp_path / "c")[0]
    if not row["tilt"]:
        pytest.skip("no horizon found by this macOS version")
    assert slope(load(do(f, tmp_path, "--straighten")[0])) < .4 * slope(load(f))


def test_blur_softens_only_the_background(shot, blind, cutter, tmp_path):
    f = shot()
    a, b = load(f), load(do(f, tmp_path, "--blur", "1")[0])
    fine = lambda v: float(np.abs(v - cv2.GaussianBlur(v, (0, 0), 2)).mean())
    assert fine(b[1000:1150, 20:120]) < .6 * fine(a[1000:1150, 20:120])
    assert np.abs(b[600:700, 400:500] - a[600:700, 400:500]).mean() < .02


def test_cut_out_is_transparent(shot, blind, cutter, tmp_path):
    p = do(shot(), tmp_path, "--cutout")[0]
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    assert p.suffix == ".png" and m.shape[2] == 4 and m[5, 5, 3] == 0 and m[720, 450, 3] == 255 and m[720, 450, 2] > 150


def test_background_colour_and_words_behind(shot, blind, cutter, tmp_path):
    a = load(do(shot(), tmp_path, "--background", "#00ff00", "--text", "HELLO", "--behind", "--text-at", "middle", "--text-size", ".2")[0])
    assert a[10, 10, 1] > .9 and a[10, 10, 0] < .1
    assert a[600, 450, 0] > .6 and a[600, 450, 1] < .4            # the person covers the word


@pytest.mark.parametrize("kind", ["white", "black", "thin", "polaroid", "#336699"])
def test_frames(kind, shot, blind, tmp_path):
    a = load(do(shot(), tmp_path, "--frame", kind)[0])
    assert a.shape[1] == (900 if kind == "thin" else 990)


def test_busy_mac_is_left_alone(monkeypatch):
    monkeypatch.setattr(cut, "free_memory", lambda: 3.0)
    with pytest.raises(PhotoError, match="free memory"):
        cut.make_room(wait=0, step=0, log=lambda *a: None)


def test_free_memory_is_read():
    assert .1 < cut.free_memory() < 2000


def test_missing_photo(tmp_path):
    with pytest.raises(PhotoError, match="no such photo"):
        do(tmp_path / "none.jpg", tmp_path)
