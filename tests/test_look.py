"""Targets and drawing: tone maps in range, the halftone follows the tone and
leaves empty ground empty."""

import numpy as np
import pytest

from ki import (
    NIGHT,
    PAPER,
    POP,
    Dots,
    Look,
    Target,
    View,
    cell_dots,
    cells_sheet,
    contact_sheet,
    halftone,
    halftone_coverage,
    hex_rgb,
    load_pieces,
    make_target,
    piece_params,
    resolve,
)


@pytest.mark.parametrize(
    "name", ["disc", "snowflake", "fir", "star", "bowl", "text:SILENT", "image:heart.png"]
)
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


def test_heart_is_open_whites_and_closed_blacks():
    e = load_pieces()["heart"]
    _, t, *_ = piece_params(e)
    ink, alive = make_target(e["target"], t)
    body = ink[alive > 0.99]
    assert 0.15 < (body < 0.2).mean() and 0.15 < (body > 0.8).mean()
    assert (body < 0.2).mean() + (body > 0.8).mean() > 0.6  # little in between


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


def test_cell_dots_are_the_cells():
    ink = np.array([[0.0, 0.5, 1.0, 0.0]] * 4, np.float32)
    alive, mem = np.ones((4, 4), np.float32), np.zeros((4, 4), np.float32)
    alive[:, 3] = 0  # dead: nothing drawn
    mem[0, 0] = 1
    px = cell_dots(ink, alive, mem, 80, 80, POP, fill=1.0)
    at = {(y, x): px[y * 20 + 10, x * 20 + 10] for y in range(4) for x in range(4)}
    for where, name in {(0, 0): "accent", (1, 0): "light", (1, 1): "mid", (1, 2): "dark"}.items():
        np.testing.assert_allclose(at[where], hex_rgb(POP[name]))
    bg = hex_rgb(POP["bg"])
    assert (px[:, 60:] == bg).all() and (px[::20, ::20] == bg).all()  # dead cells, corners
    shown = (np.abs(px - bg).sum(-1) > 0).mean((0,), keepdims=False)
    assert shown[:20].mean() > shown[20:40].mean() > shown[40:60].mean()  # shade: smaller dots
    sheet = cells_sheet([(ink, alive, mem), (ink, alive, None)], ["a", "b"], 80, 2, POP, Dots())
    assert sheet.size == (160, 80)


def test_pieces_resolve():
    for slug, entry in load_pieces().items():
        _, tgt, *_ = piece_params(entry)
        assert tgt.size == entry.get("grid", Target().size), slug
    with pytest.raises(ValueError):
        resolve(Look, {"colour": "red"})


def test_cell_dots_camera_keeps_the_cells_around_the_focus():
    ink = np.zeros((9, 9), np.float32)
    alive = np.ones((9, 9), np.float32)
    bg = hex_rgb(POP["bg"])

    def drawn(view):  # which cells have a dot, at 20 px a cell
        px = cell_dots(ink, alive, None, 180, 180, POP, fill=1.0, view=view)
        return np.abs(px[10::20, 10::20] - bg).sum(-1) > 0

    assert drawn(View()).all()
    one = drawn(View(focus=(4.5, 4.5), far=0.0, near=0.0))
    assert one[4, 4] and one.sum() == 1
    nine = drawn(View(focus=(4.5, 4.5), far=0.0))
    assert nine[3:6, 3:6].all() and nine.sum() == 9
    band = drawn(View(window=(0.3, 0.7, 0.05)))  # rows 3 to 5 lie inside
    assert band[3:6].all() and not band[:2].any() and not band[7:].any()
