"""Targets and drawing: tone maps in range, the halftone follows the tone and
leaves empty ground empty."""

import numpy as np
import pytest

from ki import (
    NIGHT,
    PAPER,
    Look,
    Target,
    contact_sheet,
    halftone,
    halftone_coverage,
    load_pieces,
    make_target,
    piece_params,
    resolve,
)


@pytest.mark.parametrize("name", ["disc", "snowflake", "fir", "star", "bowl", "text:SILENT"])
def test_targets_are_tone_maps(name):
    ink, alive = make_target(name, Target(size=48))
    assert ink.shape == alive.shape == (48, 48)
    assert ink.min() >= 0 and ink.max() <= 1 and alive.max() > 0.9
    assert (ink <= alive + 1e-6).all()  # ink only where something lives
    m = Target().margin
    border = round(48 * m) - 1
    assert alive[:border].sum() == 0 and alive[:, :border].sum() == 0  # the margin is empty


def test_fir_has_two_tones():
    ink, alive = make_target("fir", Target(size=64))
    inside = ink[alive > 0.99]
    assert np.isclose(inside, 0.8, atol=0.01).any() and np.isclose(inside, 1.0).any()


def test_unknown_target():
    with pytest.raises(ValueError):
        make_target("dragon")


def test_halftone_follows_tone():
    ramp = np.tile(np.linspace(0, 1, 32, dtype=np.float32), (32, 1))
    cov = halftone_coverage(ramp, 540, 540, Look(fill=1.0))
    left, right = cov[:, 60:200].mean(), cov[:, 340:480].mean()
    assert 0 < left < right
    empty = halftone_coverage(np.zeros((16, 16), np.float32), 200, 200)
    assert empty.max() == 0


def test_full_ink_is_solid():
    cov = halftone_coverage(np.ones((16, 16), np.float32), 400, 400, Look(fill=1.0))
    assert cov[150:250, 150:250].min() > 0.99


def test_images_have_the_palette():
    ink = make_target("disc", Target(size=32))[0]
    for pal in (PAPER, NIGHT):
        img = np.asarray(halftone(ink, 300, 400, pal, signature=None))
        assert img.shape == (400, 300, 3)
        bg = tuple(int(pal["bg"][i : i + 2], 16) for i in (1, 3, 5))
        assert tuple(img[0, 0]) == bg
    sheet = contact_sheet([ink] * 4, list("abcd"), 100, 2)
    assert sheet.size == (200, 200)


def test_pieces_resolve():
    for slug, entry in load_pieces().items():
        _, tgt, *_ = piece_params(entry)
        assert tgt.size == entry.get("grid", Target().size), slug
    with pytest.raises(ValueError):
        resolve(Look, {"colour": "red"})
