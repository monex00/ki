"""The reel: its timeline, its loop, its frames."""

from dataclasses import replace
from itertools import pairwise

import numpy as np

from ki import (
    ALIVE,
    NIGHT,
    PAPER,
    POP,
    Arch,
    Look,
    Script,
    Signal,
    View,
    cut_path,
    halftone_coverage,
    halftone_dots,
    pull_apart,
    random_weights,
    run_script,
    wound,
)
from render import Act, Reel, Story, Tale, reel_frame, reel_frames, reel_timeline, story_beats

TINY = Reel(width=108, height=192, fps=10, seed_hold=0.2, grow=0.4, grown_hold=0.2,
            sweep=0.2, regrow=0.4, regrown_hold=0.2, circle=0.3, drift=0.2)  # fmt: skip


def tiny_acts(reel=TINY):
    arch = Arch()
    w = random_weights(arch, np.random.default_rng(0))
    script = Script(grow=6, regrow=6, angle=-90, wiggle=0.03)
    period = reel_frames(reel, 2) / reel.fps
    return [
        Act(reel, w, arch, 16, script, NIGHT, "A", Look(), period),
        Act(reel, w, arch, 16, replace(script, angle=0), PAPER, "B", Look(), period),
    ]


def test_timeline_adds_up():
    tl = reel_timeline(TINY, 2)
    assert [k for k, *_ in tl] == ["act", "open", "act", "close"]
    for (_, _, s0, d0), (_, _, s1, _) in pairwise(tl):
        assert abs(s0 + d0 - s1) < 1e-9
    assert reel_frames(TINY, 2) == round((tl[-1][2] + TINY.circle) * TINY.fps)


def test_reel_loops_and_frames_are_frames():
    acts = tiny_acts()
    tl = reel_timeline(TINY, 2)
    n = reel_frames(TINY, 2)
    first, after = (reel_frame(TINY, acts, tl, k) for k in (0, n))
    assert first.shape == (TINY.height, TINY.width, 3) and first.dtype == np.uint8
    # the closing circle ends on the first frame, and the dots' wobble is back
    # where it started: the frame after the last is the first, the reel loops
    assert np.abs(first.astype(int) - after).max() <= 1
    # every frame in the middle of the reel draws
    for k in range(0, n, 3):
        f = reel_frame(TINY, acts, tl, k)
        assert f.shape == first.shape


def test_run_script_channel_matches_full_state():
    arch = Arch()
    w = random_weights(arch, np.random.default_rng(1))
    script = Script(grow=4, regrow=3)
    full = run_script(w, arch, 12, script)
    ink = run_script(w, arch, 12, script, channel=0)
    assert set(full) == set(ink)
    for t in full:
        np.testing.assert_array_equal(full[t][..., 0], ink[t])


def test_wobble_moves_dots_and_loops():
    ink = np.zeros((16, 16), np.float32)
    ink[4:12, 4:12] = 0.5
    still = halftone_coverage(ink, 200, 200, Look())
    look = Look(wobble=0.15, wobble_hz=0.5, wobble_period=4.0)
    assert np.allclose(
        halftone_coverage(ink, 200, 200, look, time=0.0).sum(), still.sum(), rtol=0.02
    )
    moved = halftone_coverage(ink, 200, 200, look, time=1.3)
    assert np.abs(moved - still).mean() > 1e-3  # the dots move
    back = halftone_coverage(ink, 200, 200, look, time=4.0)
    np.testing.assert_allclose(back, halftone_coverage(ink, 200, 200, look, time=0.0), atol=1e-3)


def test_hand_cut_strays_but_still_halves():
    straight = wound(64, "half", angle=0)
    hand = wound(64, "half", angle=0, wiggle=0.03, hand=7)
    np.testing.assert_array_equal(wound(64, "half", angle=0, wiggle=0.0, hand=7), straight)
    assert (hand != straight).any()  # not a straight line
    assert abs(hand.mean() - 0.5) < 0.08  # still about half
    np.testing.assert_array_equal(hand, wound(64, "half", angle=0, wiggle=0.03, hand=7))


def test_cells_view_draws_one_dot_per_cell():
    ink = np.zeros((9, 9), np.float32)
    ink[4, 4] = ink[2, 6] = 1.0
    look = Look(fill=1.0)
    view = View(cells=1.0, focus=(4.5, 4.5))
    cov, (f,) = halftone_dots(ink, 180, 180, look, fields=(ink,), view=view)
    area = np.pi * (look.cell_dot * 20 + 0.5) ** 2  # 20 px per cell
    assert abs(cov.sum() - 2 * area) < 0.05 * 2 * area
    assert cov[90, 90] == 1 and cov[50, 130] == 1 and cov[90, 130] == 0
    assert (f[cov > 0.5] == 1).all()  # a dot has its own cell's value all over
    alone, _ = halftone_dots(ink, 180, 180, look, fields=(ink,), view=View(
        cells=1.0, focus=(4.5, 4.5), far=0.0))  # fmt: skip
    assert alone[90, 90] == 1 and alone[50, 130] < 0.5
    np.testing.assert_array_equal(
        halftone_dots(ink, 90, 120, look, view=View())[0], halftone_coverage(ink, 90, 120, look)
    )


def test_pull_apart_opens_a_gap_and_closes():
    grid = np.ones((32, 32), np.float32)
    along, _ = cut_path(32, (0.5, 0.5), 0.3, 0.02, 1)
    np.testing.assert_array_equal(pull_apart(grid, along, 0.3, 0), grid)
    opened = pull_apart(grid, along, 0.3, 2.0)
    assert (opened[np.abs(along) < 2] == 0).all() and opened[16, 4] == 1 == opened[16, 28]


def test_story_draws_every_beat_and_loops():
    arch = Arch(signal=2)
    w = random_weights(arch, np.random.default_rng(0))
    crack = {"kind": "crack", "center": (0.5, 0.5), "width": 0.1, "wiggle": 0.03}
    story = Story(
        width=108, height=192, fps=10, grow_steps=8, heal_steps=5, live_hz=3,
        cuts=({**crack, "angle": 20, "hand": 1}, {**crack, "angle": 150, "hand": 2}),
        captions={"crack1": "A", "heal1": "B", "end": "A"},
    )  # fmt: skip
    tale = Tale(story, w, arch, 16, Signal(kind="memory"), PAPER, Look())
    beats = story_beats(story)
    assert [b for b, *_ in beats][:5] == ["crack1", "apart1", "broken1", "heal1", "crack2"]
    for (_, s0, d0), (_, s1, _) in pairwise(beats):
        assert abs(s0 + d0 - s1) < 1e-9
    for _, start, length in beats:
        f = tale.frame(round((start + length / 2) * story.fps))
        assert f.shape == (192, 108, 3) and f.dtype == np.uint8
    np.testing.assert_array_equal(tale.frame(tale.frames), tale.frame(0))
    # the form at the end is the form at the start, and so is the line above
    end, length = beats[-1][1:]
    np.testing.assert_array_equal(
        tale.state("end", length, length, end + length)[0], tale.cracked(0, 0.0, 0.0)[0]
    )
    assert tale.caption(0) == tale.caption(end + length) == "A"
    # opening on the growth: the same frames, turned
    late = Tale(replace(story, begin="grow"), w, arch, 16, Signal(kind="memory"), PAPER, Look())
    at = round({b: s for b, s, _ in beats}["grow"] * story.fps)
    np.testing.assert_array_equal(late.frame(0), tale.frame(at))
    np.testing.assert_array_equal(late.frame(late.frames - at), tale.frame(0))


def test_story_cuts_a_half_off():
    arch = Arch(signal=2)
    w = random_weights(arch, np.random.default_rng(0))
    story = Story(
        width=108, height=192, fps=10, grow_steps=8, heal_steps=5, live_hz=3, gap=0.0,
        cuts=({"kind": "half", "center": (0.5, 0.5), "angle": 0},),
    )  # fmt: skip
    tale = Tale(story, w, arch, 16, Signal(kind="memory"), POP, Look())
    tale.growth[-1][3:13, 3:13, ALIVE] = 1.0  # a square form, as if grown
    tale.paths = tale.cut_paths()
    grown = tale.grown()[1] > 0.5
    half = wound(16, "half", angle=0)
    line = tale.halved(0, "crack", 1.0)[1] > 0.5
    assert (line <= grown).all() and (grown & ~line).any() and (line & half).any()  # a thin line
    moving = tale.halved(0, "apart", 0.5)[1] > 0.5
    # half way: the half has moved off (5 cells), what stays has not
    assert not moving[:, 8:13].any() and moving[3:13, 13:].any()
    assert (moving[:, :8] == grown[:, :8]).all()
    gone = tale.halved(0, "broken", 0.0)[1] > 0.5
    assert not (gone & half).any() and (gone == (grown & ~half)).all()
    for _, start, length in story_beats(story):
        assert tale.frame(round((start + length / 2) * story.fps)).shape == (192, 108, 3)
