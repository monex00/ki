"""The rule: numpy == torch, determinism, the alive mask,
damage, weights on disk."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.ndimage import label

from ki import (
    ALIVE,
    INK,
    TRIGGER,
    Arch,
    Damage,
    Script,
    Signal,
    cut,
    init_weights,
    load_weights,
    memory_target,
    perceive,
    random_weights,
    random_wound,
    run_script,
    save_weights,
    seed_state,
    step,
    wound,
)
from train import NCA, Train, overflow_loss, seed_loss, train, wanted

PERCEPTIONS = ["sobel", "isotropic"]


def busy_state(arch, rng, size=24, batch=None):
    """A state with life spread around, so every branch of the rule is used."""
    shape = (size, size, arch.channels) if batch is None else (batch, size, size, arch.channels)
    s = rng.standard_normal(shape).astype(np.float32) * 0.5
    s[..., ALIVE] = rng.uniform(-0.2, 1.0, shape[:-1]).astype(np.float32)
    return s


@pytest.mark.parametrize("perception", PERCEPTIONS)
def test_numpy_equals_torch_one_step(perception):
    arch = Arch(perception=perception)
    rng = np.random.default_rng(1)
    w = random_weights(arch, rng)
    s = busy_state(arch, rng, batch=3)
    mask = rng.random(s.shape[:-1]) < arch.fire_rate
    ours = step(s, w, arch, mask=mask)
    with torch.no_grad():
        theirs = NCA(arch, w)(torch.from_numpy(s), torch.from_numpy(mask)).numpy()
    np.testing.assert_allclose(ours, theirs, atol=1e-5)
    np.testing.assert_allclose(
        perceive(s, arch),
        NCA(arch, w).perceive(torch.from_numpy(s)).detach().numpy(),
        atol=1e-5,
    )


@pytest.mark.parametrize("perception", PERCEPTIONS)
def test_numpy_equals_torch_many_steps(perception):
    arch = Arch(perception=perception)
    rng = np.random.default_rng(2)
    w = random_weights(arch, rng, scale=0.05)
    s = seed_state(24, arch)
    t = torch.from_numpy(s.copy())[None]
    model = NCA(arch, w)
    for _ in range(20):
        mask = rng.random(s.shape[:-1]) < arch.fire_rate
        s = step(s, w, arch, mask=mask)
        with torch.no_grad():
            t = model(t, torch.from_numpy(mask)[None])
    np.testing.assert_allclose(s, t[0].numpy(), atol=1e-5)
    assert (s[..., ALIVE] != 0).sum() > 9  # it did grow past the seed's 3x3


def test_fresh_rule_changes_nothing():
    arch = Arch()
    s = seed_state(16, arch)
    w = init_weights(arch, np.random.default_rng(0))
    np.testing.assert_array_equal(step(s, w, arch, np.random.default_rng(0)), s)


def test_dead_cells_are_emptied():
    arch = Arch()
    s = np.zeros((12, 12, arch.channels), np.float32)
    s[2, 2, :] = 1.0  # alive
    s[8, 8, INK] = 0.7  # ink but no life anywhere near
    s[8, 8, ALIVE] = 0.05
    out = step(s, init_weights(arch, np.random.default_rng(0)), arch, np.random.default_rng(0))
    assert out[2, 2, ALIVE] == 1.0 and out[8, 8].sum() == 0


def test_same_seed_same_frames():
    arch = Arch()
    w = random_weights(arch, np.random.default_rng(3), scale=0.05)
    sc = Script(grow=15, regrow=10, seed=7)
    a, b = run_script(w, arch, 24, sc), run_script(w, arch, 24, sc)
    assert sorted(a) == sorted(b)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    c = run_script(w, arch, 24, replace(sc, seed=8))
    assert a[5].any() and not np.array_equal(a[5], c[5])


def test_script_cuts_half():
    arch = Arch()
    w = random_weights(arch, np.random.default_rng(3), scale=0.05)
    f = run_script(w, arch, 24, Script(grow=12, regrow=1, cut="half", angle=0))
    after = f[12.5]
    assert after[:, 12:].sum() == 0  # angle 0 points right: the right half is gone
    np.testing.assert_array_equal(after[:, :12], f[12][:, :12])


def test_wounds():
    rng = np.random.default_rng(0)
    disc = wound(40, "disc", center=(0.5, 0.5), radius=0.25)
    assert disc[20, 20] and not disc[0, 0] and abs(disc.sum() - np.pi * 100) < 15
    half = wound(40, "half", angle=90)  # points up: top half
    assert half[:20].all() and not half[20:].any()
    line = wound(40, "line", center=(0.5, 0.5), angle=0, width=0.1)  # vertical band
    assert line[:, 19:21].all() and not line[:, :17].any()
    for _ in range(20):
        m = random_wound(32, rng, Damage())
        assert m.dtype == bool and 0 < m.sum() < m.size
    s = np.ones((40, 40, 4), np.float32)
    assert cut(s, disc)[20, 20].sum() == 0 and cut(s, disc)[0, 0].sum() == 4


def test_weights_round_trip(tmp_path):
    arch = Arch(perception="isotropic", hidden=32)
    w = random_weights(arch, np.random.default_rng(0))
    save_weights(tmp_path / "w.npz", w, arch, piece="x", target={"size": 8})
    w2, arch2, meta = load_weights(tmp_path / "w.npz")
    assert arch2 == arch and meta == {"piece": "x", "target": {"size": 8}}
    for k in w:
        np.testing.assert_array_equal(w[k], w2[k])


def test_training_runs_and_exports(tmp_path):
    """A few optimiser steps on a tiny grid: finite loss, weights the numpy
    model reads, the resolved params next to them, and the same twice."""
    entry = {"slug": "t", "target": "disc", "grid": 16, "arch": {"hidden": 32}}
    cfg = Train(
        iters=3, batch=4, pool=8, steps=(4, 6), save_every=3, threads=2,
        eval_seeds=2, eval_grow=5, eval_after=20, eval_every=5,
    )  # fmt: skip
    w, losses = train("t", entry, cfg, tmp_path / "a", log=lambda *_: None)
    assert len(losses) == 3 and all(np.isfinite(losses))
    for f in ("params.json", "eval.json", "eval.png", "loss.csv"):
        assert (tmp_path / "a" / f).exists(), f
    ev = json.loads((tmp_path / "a" / "eval.json").read_text())
    assert ev["after_cut"] == [0, 5, 10, 15, 20] and np.shape(ev["error"]) == (2, 5)
    w_disk, arch, meta = load_weights(tmp_path / "a" / "weights.npz")
    assert arch.hidden == 32 and meta["target"]["size"] == 16
    assert np.abs(w_disk["w2"]).sum() > 0  # it learned something
    w_again, losses_again = train("t", entry, cfg, tmp_path / "b", log=lambda *_: None)
    assert losses == losses_again
    for k in w:
        np.testing.assert_array_equal(w[k], w_again[k])


def test_memory_cut_triggers_the_edge_and_targets_the_wound():
    arch = Arch(signal=2)
    sig = Signal(kind="memory", reach=2)
    s = np.zeros((20, 20, arch.channels), np.float32)
    s[4:16, 4:16, ALIVE] = 1.0
    m = np.zeros((20, 20), bool)
    m[4:16, 9:11] = True  # a crack through the middle
    out = cut(s, m, arch, sig)
    assert out[m].sum() == 0  # the wound is empty
    trig = out[..., TRIGGER] > 0
    assert trig[4:16, 7:9].all() and trig[4:16, 11:13].all()  # both edges, 2 cells deep
    assert not trig[4:16, 4:7].any()  # not further
    assert not trig[0:4].any()  # never outside the form
    np.testing.assert_array_equal(cut(s, m), cut(s, m, arch, Signal()))  # no signal: plain
    alive = np.zeros((20, 20), np.float32)
    alive[4:16, 4:16] = 1
    mem = memory_target(np.zeros((20, 20), np.float32), m, alive, sig)
    assert mem.max() == 1 and mem[10, 10] > 0.9 and mem[10, 5] < 0.05
    assert mem[0:4].max() == 0  # only where the form is
    more = memory_target(mem, np.roll(m, 3, axis=0), alive, sig)
    assert (more >= mem).all()  # memory only adds up


def test_memory_training_runs(tmp_path):
    entry = {
        "slug": "k", "target": "bowl", "grid": 16, "signal": "memory",
        "arch": {"hidden": 32, "signal": 2},
        "damage": {"kinds": ["line"], "width": [0.1, 0.15], "wiggle": 0.03},
    }  # fmt: skip
    cfg = Train(
        iters=4, batch=4, pool=8, steps=(4, 6), save_every=4, threads=2, damage_after=1,
        eval_seeds=2, eval_grow=5, eval_after=20, eval_every=5,
    )  # fmt: skip
    _, losses = train("k", entry, cfg, tmp_path / "k", log=lambda *_: None)
    assert all(np.isfinite(losses))
    ev = json.loads((tmp_path / "k" / "eval.json").read_text())
    assert len(ev["memory_median_error"]) == len(ev["after_cut"])
    _, _, meta = load_weights(tmp_path / "k" / "weights.npz")
    assert meta["signal"]["kind"] == "memory"


def test_crack_branches_off_its_line():
    line = wound(64, "line", center=(0.5, 0.5), angle=70, width=0.04, wiggle=0.03, hand=5)
    crack = wound(64, "crack", center=(0.5, 0.5), angle=70, width=0.04, wiggle=0.03, hand=5)
    assert (crack >= line).all() and crack.sum() > line.sum()  # the line, and more
    assert crack.mean() < 0.15  # still a crack, not a chunk
    again = wound(64, "crack", center=(0.5, 0.5), angle=70, width=0.04, wiggle=0.03, hand=5)
    np.testing.assert_array_equal(crack, again)
    other = wound(64, "crack", center=(0.5, 0.5), angle=70, width=0.04, wiggle=0.03, hand=6)
    assert (other != crack).any()
    rng = np.random.default_rng(0)
    d = Damage(kinds=("crack",), width=(0.03, 0.04), wiggle=0.03)
    assert all(random_wound(48, rng, d).any() for _ in range(5))


def test_fracture_is_a_thin_broken_line():
    def broken(hand, angle=30):
        return wound(128, "fracture", center=(0.5, 0.5), angle=angle, width=0.0155, hand=hand)

    for hand in range(6):
        m = broken(hand)
        np.testing.assert_array_equal(m, broken(hand))
        assert 128 <= m.sum() < 128 * 128 * 0.06  # right across, and thin
        _, pieces = label(m, np.ones((3, 3)))
        assert pieces == 1  # the branches leave the line, nothing floats
    assert (broken(1) != broken(2)).any() and (broken(1) != broken(1, 90)).any()
    d = Damage(kinds=("fracture",), width=(0.012, 0.02))
    rng = np.random.default_rng(0)
    assert all(random_wound(128, rng, d).any() for _ in range(5))


def test_seed_loss_pulls_a_dying_seed_back():
    """Zero while seeds are well; when they die in their first steps, where
    the main loss has no gradient left, it has one, and following it they live."""
    arch = Arch(hidden=32)
    cfg = Train(seed_steps=8)
    w = init_weights(arch, np.random.default_rng(0))
    gen = torch.Generator().manual_seed(0)
    model = NCA(arch, w)  # a fresh rule changes nothing: the seed stays at 1
    assert seed_loss(model, cfg, gen, "cpu").item() == 0
    rng = np.random.default_rng(1)
    w["w2"] = (0.02 * rng.standard_normal(w["w2"].shape)).astype(np.float32)
    w["w2"][:, ALIVE] = -0.1  # every firing cell loses life
    model = NCA(arch, w)

    def living():
        s = torch.from_numpy(seed_state(19, arch)).repeat(16, 1, 1, 1)
        with torch.no_grad():
            for _ in range(8):
                s = model(s, torch.rand(s.shape[:3], generator=gen) < arch.fire_rate)
        return int((s[..., ALIVE] > arch.alive_threshold).any(-1).any(-1).sum())

    assert living() == 0
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(60):
        opt.zero_grad()
        seed_loss(model, cfg, gen, "cpu").backward()
        opt.step()
    assert living() >= 14


def test_training_survives_an_exploded_state_and_stops_a_lost_run(tmp_path):
    entry = {"slug": "t", "target": "disc", "grid": 16, "arch": {"hidden": 32}}
    cfg = Train(
        iters=6, batch=4, pool=8, steps=(4, 6), save_every=6, threads=2,
        eval_seeds=2, eval_grow=5, eval_after=20, eval_every=5,
    )  # fmt: skip
    # every state counts as exploded: no update ever, and the run says so
    with pytest.raises(RuntimeError, match="explode"):
        train("t", entry, replace(cfg, blown=0.0, max_blown=3), tmp_path / "a", log=lambda *_: None)
    # the same, allowed to go on: the weights are never poisoned
    w, losses = train(
        "t", entry, replace(cfg, blown=0.0, max_blown=99), tmp_path / "b", log=lambda *_: None
    )
    assert np.isnan(losses).all() and all(np.isfinite(v).all() for v in w.values())


def test_memory_seam_is_the_edge_of_what_is_left():
    alive = np.zeros((20, 20), np.float32)
    alive[4:16, 4:16] = 1
    half = np.zeros((20, 20), bool)
    half[:, 10:] = True  # the right half of the form goes
    whole = memory_target(np.zeros_like(alive), half, alive, Signal(kind="memory", band=0.5))
    seam = memory_target(np.zeros_like(alive), half, alive, Signal(kind="memory", band=0.5, seam=2))
    assert (whole[4:16, 10:16] > 0.5).all()  # without a seam: the whole wound
    assert (seam[4:16, 10:12] > 0.5).all() and (seam[4:16, 13:] < 0.1).all()  # with: two cells
    crack = np.zeros((20, 20), bool)
    crack[4:16, 9:11] = True  # a thin wound is all seam
    np.testing.assert_allclose(
        memory_target(np.zeros_like(alive), crack, alive, Signal(kind="memory", band=0.5, seam=2)),
        memory_target(np.zeros_like(alive), crack, alive, Signal(kind="memory", band=0.5)),
    )


def test_second_target_where_the_memory_says_it_was_cut(tmp_path):
    a = torch.zeros(4, 4, 2)
    b = torch.ones(4, 4, 2)
    mem = torch.zeros(2, 4, 4)
    mem[1, :, 2:] = 1  # the second state was cut on its right half
    want = wanted(a, b, mem)
    assert want.shape == (2, 4, 4, 2)
    assert (want[0] == 0).all() and (want[1, :, :2] == 0).all() and (want[1, :, 2:] == 1).all()
    assert (wanted(a, None, mem) == 0).all()
    entry = {
        "slug": "f", "target": "disc", "target_b": "star", "grid": 16, "signal": "memory",
        "arch": {"hidden": 32, "signal": 2}, "damage": {"kinds": ["half"]},
    }  # fmt: skip
    cfg = Train(
        iters=4, batch=4, pool=8, steps=(4, 6), save_every=4, threads=2, damage_after=1,
        eval_seeds=2, eval_grow=5, eval_after=20, eval_every=5,
    )  # fmt: skip
    _, losses = train("f", entry, cfg, tmp_path / "f", log=lambda *_: None)
    assert all(np.isfinite(losses))
    ev = json.loads((tmp_path / "f" / "eval.json").read_text())
    assert np.isfinite(ev["median_error"]).all()


def test_overflow_loss_is_zero_inside_and_pulls_back_outside():
    s = torch.zeros(1, 4, 4, 8)
    assert overflow_loss(s, 1.0) == 0
    s[0, 0, 0, 3] = 5.0
    s[0, 1, 1, 0] = -3.0
    s.requires_grad_(True)
    loss = overflow_loss(s, 1.0)
    assert torch.isclose(loss, torch.tensor((4.0 + 2.0) / s.numel()))
    loss.backward()
    assert s.grad[0, 0, 0, 3] > 0 and s.grad[0, 1, 1, 0] < 0  # descent shrinks both
    assert (s.grad[0, 2:] == 0).all()
