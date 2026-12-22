"""The page: its JavaScript is its numpy, its training is its rule, and the
claims its text makes hold."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import ki
from classic import classic
from ki import ALIVE, View, X, Y, draw, fields, load_art, load_figure, seed_state, step

FIGURES = ("heart", "wave")


@pytest.fixture(scope="module", params=FIGURES)
def fig(request):
    return load_figure(request.param)


def half(fig):
    s = fig.grown.copy()
    s[:, : fig.grid[1] // 2] = 0
    return s


def body(s):
    return s[..., ALIVE] > 0.5


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("start", ["seed", "half"])
def test_javascript_is_the_numpy_rule(fig, start, tmp_path):
    s = half(fig) if start == "half" else seed_state(fig.grid, 24, fig.seed)
    tosses = np.random.default_rng(1).random((25, *fig.grid)) < 0.5
    (tmp_path / "meta.json").write_text(json.dumps(fig.meta()))
    (tmp_path / "rule").write_bytes(np.concatenate([fig.w[k].ravel() for k in ("w1", "b1", "w2")]).tobytes())
    (tmp_path / "state").write_bytes(s.tobytes())
    (tmp_path / "tosses").write_bytes(tosses.astype(np.uint8).tobytes())
    js = ROOT / "public/living.js"
    subprocess.run(["node", str(ROOT / "tests/twin.mjs"), str(tmp_path), str(js)], check=True)
    for t in tosses:
        s = step(s, fig.w, mask=t)
    got = np.frombuffer((tmp_path / "out").read_bytes(), np.float32).reshape(s.shape)
    np.testing.assert_allclose(got, s, atol=2e-4)
    f = np.frombuffer((tmp_path / "fields").read_bytes(), np.float32).reshape(*fig.grid, 4).copy()
    want = fields(s)
    assert np.array_equal(f[..., 2] > 1.5, want[..., 4] > 0)
    f[..., 2] -= 2 * want[..., 4]
    on = body(s)
    np.testing.assert_allclose(f[on][:, :3], want[on][:, :3], atol=3e-3)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_pieces_do_not_cross():
    """The right-hand piece goes to the right, however big it is or high it stands."""
    js = (ROOT / "public/living.js").as_uri()
    code = (
        f"const {{settle}} = await import({json.dumps(js)});"
        "console.log(JSON.stringify([settle([[60, 40], [40, 60]], [[0, 50], [100, 50]]),"
        "settle([[60, 40], [40, 60]], [[50, 0], [50, 100]])]))"
    )
    out = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [[[100, 50], [0, 50]], [[50, 0], [50, 100]]]


def test_training_uses_the_same_rule(fig):
    torch = pytest.importorskip("torch")
    from learn import NCA

    model, s = NCA(fig.w), half(fig)
    a = torch.from_numpy(s[None])
    for toss in np.random.default_rng(4).random((5, *fig.grid)) < 0.5:
        s = step(s, fig.w, mask=toss)
        with torch.no_grad():
            a = model(a, torch.from_numpy(toss[None]))
    np.testing.assert_allclose(a[0].numpy(), s, atol=1e-4)


def test_training_moves():
    pytest.importorskip("torch")
    from learn import Train, train

    w = train("heart", Train(steps=1, batch=4, pool=4, live=(4, 5)))
    assert np.abs(w["w2"]).max() > 0


def test_half_a_figure_grows_whole(fig):
    rng, s, whole = np.random.default_rng(2), half(fig), body(fig.grown)
    for _ in range(300):
        s = step(s, fig.w, rng)
    assert (body(s) & whole).sum() / (body(s) | whole).sum() > 0.93


def test_cells_know_their_place(fig):
    assert ki.astray(fig.grown, fig) < 2.5


def test_a_cell_sees_only_its_neighbours(fig):
    s = fig.grown.copy()
    r, q = fig.seed
    toss = np.ones(fig.grid, bool)
    before = step(s, fig.w, mask=toss)[r, q]
    s[:, q + 3 :] = 0  # everything further than the second ring
    assert np.array_equal(step(s, fig.w, mask=toss)[r, q], before)


def test_seed_stands_in_the_middle():
    s = seed_state((9, 7), 24, (4, 3))
    assert s[4, 3, ALIVE] == 1 and s[4, 3, X] == s[4, 3, Y] == 0 and np.count_nonzero(s) == 22


def test_same_seed_same_growth():
    f = load_figure("heart")
    a, b = (ki.Dish.grow(f, 20, 31, seed=9).states[-1] for _ in range(2))
    assert np.array_equal(a, b)


def test_drawing_is_paper_and_ink(fig):
    im = draw(fig, fields(fig.grown), load_art(fig.name), ki.PAPER, View.whole(fig, 300))
    assert tuple(im[0, 0]) == (0xF4, 0xF0, 0xE8)
    assert 0.02 < (im[..., 0] < 128).mean() < 0.5


def test_scraps_and_training_are_there():
    m = json.loads(ki.public_bytes("scraps.json"))
    assert all(len(m[n]) == len(m["sizes"]) and max(m[n]) <= m["trials"] for n in FIGURES)
    steps, states = ki.load_training()
    assert len(steps) == len(states) and list(steps) == sorted(steps)
    f = load_figure("heart")
    assert ki.astray(states[-1], f) < 2.5


def test_the_text_counts_right():
    text = (ROOT / "ki.py").read_text(encoding="utf-8")
    w = load_figure("heart").w
    assert f"{sum(v.size for v in w.values()):,} numbers" in text
    assert abs(body(load_figure("heart").grown).sum() - 1900) < 50


def test_classic_is_the_same_notebook():
    assert (ROOT / "ki_classic.py").read_text(encoding="utf-8") == classic()
