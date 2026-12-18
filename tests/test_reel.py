"""The reel: its timeline, its loop, its frames."""

from dataclasses import replace
from itertools import pairwise

import numpy as np

from ki import (
    NIGHT,
    PAPER,
    Arch,
    Look,
    Script,
    halftone_coverage,
    random_weights,
    run_script,
    wound,
)
from render import Act, Reel, reel_frame, reel_frames, reel_timeline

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
