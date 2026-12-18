"""The rule: numpy == torch, determinism, the alive mask,
damage, weights on disk."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from ki import (
    ALIVE,
    INK,
    Arch,
    Damage,
    Script,
    cut,
    init_weights,
    load_weights,
    perceive,
    random_weights,
    random_wound,
    run_script,
    save_weights,
    seed_state,
    step,
    wound,
)
from train import NCA, Train, train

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
