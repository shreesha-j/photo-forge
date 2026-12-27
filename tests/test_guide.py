"""How-to cards: every style shown must exist, its samples must be there and the words must fit."""
import numpy as np
import pytest

from photo_forge import draw, guide, niche
from photo_forge.pics import PhotoError

EMPTY = {"faces": [], "people": [], "look": [], "tilt": 0, "text": []}


def test_every_card_has_a_style_samples_and_words_that_fit():
    for name, (title, samples, rows) in guide.CARDS.items():
        assert name in niche.STYLES
        assert all((guide.SAMPLES / f"{n}.jpg").exists() for n in samples)
        assert 4 <= len(rows) <= 5
        assert draw.line(title, "heavy", 42).shape[1] < 984
        for _, how in rows:
            assert draw.line(how, "avenir medium", 21).shape[1] <= 836


@pytest.mark.parametrize("name", ["redscale", "halfframe"])
def test_card_shows_before_and_after(name, tmp_path, monkeypatch):
    monkeypatch.setattr(guide, "see", lambda ps, c: [EMPTY] * len(ps))
    monkeypatch.setattr(guide, "ready", lambda f, c: f)
    f, = guide.run(name, 540, out=tmp_path, log=lambda *_: None)
    a = niche.load(f)
    assert a.shape == (675, 540, 3)
    left, right = a[88:388, 24:264], a[88:388, 276:516]
    assert left.std() > .08 and right.std() > .08 and np.abs(left - right).mean() > .05
    assert (tmp_path / "to-post-1080" / f.name).exists() and (tmp_path / "results" / f.name).exists()


def test_unknown_card_names_the_ready_ones():
    with pytest.raises(PhotoError, match="tintype"):
        guide.run("sparkle")
