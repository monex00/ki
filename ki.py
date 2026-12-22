# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo", "numpy", "pillow", "anywidget"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="Ki",
    css_file="notebook.css",
)

with app.setup:
    # Everything defined here and in @app.function / @app.class_definition
    # cells is importable:  from ki import step, draw, load_figure, ...
    # The tests and the tool that packs public/ import from this file. The
    # living figures run the same rule in public/living.js, because numpy in
    # the browser is too slow for them; the tests hold the two together.
    import base64
    import json
    import math
    import tomllib
    import urllib.request
    from dataclasses import dataclass
    from io import BytesIO
    from pathlib import Path

    import numpy as np
    from PIL import Image

    try:
        ROOT = Path(__file__).parent
    except NameError:
        ROOT = Path(".")
    PUBLIC = ROOT / "public"

    PAPER = {"bg": "#f4f0e8", "ink": "#383b3e"}
    NIGHT = {"bg": "#1d252b", "ink": "#fbfcfc"}
    SHEET = "#f4f0e8"  # the paper a figure is printed on, day or night
    GOLD = "#c39a3e"  # cells just born, and nothing else

    # The numbers a cell carries. Three of them have a meaning we chose, the
    # other 21 are the cell's own to use.
    X, ALIVE, Y = 0, 1, 2

    # The filters every cell looks through: how things change left to right,
    # and top to bottom, across its 3x3 neighbourhood.
    SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32) / 8
    SOBEL_Y = SOBEL_X.T.copy()


@app.cell
def _():
    import marimo as mo

    PAL = NIGHT if mo.app_meta().theme == "dark" else PAPER
    return PAL, mo


@app.cell
async def _():
    import sys as _sys

    # In the browser (Pyodide) marimo does not fetch anywidget by itself:
    # install it from PyPI first (pure Python, a few seconds).
    if "pyodide" in _sys.modules:
        import micropip as _micropip

        await _micropip.install("anywidget")
    import anywidget
    import traitlets

    return anywidget, traitlets


@app.cell
def _(mo):
    mo.md(r"""
    # Ki

    ### a drawing made of cells that heals when you cut it

    Draw a line across the heart, with the mouse or a finger.
    """)


@app.cell
def _(living):
    living("hero", "heart", carry="heart")


@app.cell
def _(mo):
    mo.md(r"""
    Each piece grows back into a whole heart. Nothing here is a recording: the
    heart is about 1,900 small cells, every one of them follows the same short
    rule, and none of them can see further than the cells that touch it. No
    cell knows what a heart looks like. Together they rebuild one, from
    whatever you leave them.

    $$\mathbf s \;\leftarrow\; \mathbf s + m\, f_\theta(\mathbf s,\ \partial_x \mathbf s,\ \partial_y \mathbf s)$$

    This is a **neural cellular automaton**: a grid of cells whose rule was
    not written by hand but learned. The idea is from A. Mordvintsev and
    others, [*Growing Neural Cellular Automata*](https://distill.pub/2020/growing-ca/)
    (Distill, 2020). *Ki* (木) is Japanese for tree: something that grows from
    a seed, and grows back.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Try it

    Two drawings, two learned rules: a heart, and *The Great Wave* by Hokusai.
    Cut them as often as you like, open them to see their cells, or throw
    everything away and start again from a single cell. Gold marks the cells
    that have just been born.
    """)


@app.cell
def _(living):
    living("try", "wave", carry="wave", figures=["heart", "wave"])


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## How it works

    Eight short steps, most with something to touch: what the picture is made
    of, what one cell sees and does, how it finds its place, and how the rule
    was learned. No maths needed beyond "a bit more" and "a bit less".
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 1. A picture made of cells

    From far away it is an engraving. Come closer: the picture is cut into
    small squares, each showing its own scrap of the lines. Those squares are
    the cells. How each one knows which scrap is its own is what the rest of
    this page is about.
    """)


@app.cell
def _(mo):
    closer = mo.ui.slider(0, 10, step=0.5, value=2, label="look closer", full_width=True)
    closer
    return (closer,)


@app.cell
def _(PAL, closer, heart, heart_art, mo):
    _view = View.closer(heart, closer.value / 10)
    mo.Html(picture(draw(heart, fields(heart.grown), heart_art, PAL, _view)))


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 2. What a cell sees

    A cell is 24 numbers. One says how alive it is. Two more will matter in a
    moment. The rest have no name: the cells found their own use for them, and
    pass notes to each other through them.

    At every step a cell looks at itself and at the eight cells around it, and
    at nothing else. From those nine it takes three things: its own numbers,
    how each of them changes from left to right, and how each changes from top
    to bottom.

    $$\mathbf z = \big(\mathbf s,\ \ \partial_x \mathbf s,\ \ \partial_y \mathbf s\big)$$

    Pick a cell. Below the heart is all the world it knows.
    """)


@app.cell
def _(living, mo):
    look = mo.ui.anywidget(living("look", "heart"))
    look
    return (look,)


@app.cell
def _(PAL, heart, heart_art, look, mo):
    _r, _q = look.value.get("cell") or (40, 24)
    _seen = perceive(heart.grown)[_r, _q].reshape(3, -1)
    _near = draw(heart, fields(heart.grown), heart_art, PAL, View.nine(heart, _r, _q))
    mo.Html(
        f'<div style="display:flex;flex-wrap:wrap;gap:2rem;align-items:center;justify-content:center">'
        f'{picture(_near, 240, PAL["bg"])}{bars(_seen, PAL)}</div>'
    )


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 3. One small rule

    Those 72 numbers go through a small network, and out come 24 small
    changes, one for each number of the cell:

    $$\Delta\mathbf s = W_2\,\max(0,\ W_1 \mathbf z + \mathbf b)$$

    That is the whole rule: two tables of numbers, $W_1$ and $W_2$, and a
    short list, $\mathbf b$: 18,624 numbers in all. Every cell uses the same ones, in the tip of the heart as
    in the aorta. The cells are not told apart by their rule, only by what they
    see.

    There is no clock either. At each step every cell tosses a coin and moves
    only on heads (that is the $m$ in the formula at the top), so no cell can
    count on its neighbours being on time. A cell whose neighbourhood has gone
    out, is out.

    Here is the rule at work on one cell in an empty dish, one step at a time.
    The hollow squares are cells that have been reached but are not awake yet;
    the gold ones have just woken.
    """)


@app.cell
def _(heart):
    # the first steps, by numpy, on a dish just big enough for them
    dish = Dish.grow(heart, steps=60, size=53, seed=4)
    return (dish,)


@app.cell
def _(dish, mo):
    steps = mo.ui.slider(0, len(dish.states) - 1, value=30, label="steps", full_width=True, show_value=True)
    steps
    return (steps,)


@app.cell
def _(PAL, dish, heart, heart_art, mo, steps):
    _s = dish.states[steps.value]
    _f = fields(_s, dish.born, steps.value, at=dish.at, grid=heart.grid, gold=12.0, quiet=True)
    _n = int((_s[..., ALIVE] > 0.5).sum())
    _view = View(size=(480, 480), scale=480 / len(_s), gap=0.08)
    mo.vstack(
        [
            mo.Html(picture(draw(heart, _f, heart_art, PAL, _view, at=dish.at), 400)),
            mo.md(f"step {steps.value}: {_n} cell{'s' if _n != 1 else ''}"),
        ],
        align="center",
    )


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 4. Where am I?

    Here is the trick. No cell is asked to know what a heart looks like. Each
    one has to answer a much smaller question: *where in the body am I?* Its
    answer is two of its numbers, $x$ and $y$.

    It cannot measure that, it can only ask around. If the cell on my left
    says "third from the left", I must be the fourth. A newborn cell starts
    with a poor guess and is talked into a better one, step after step.

    So let the cells draw only that. This is the same heart, with a map in
    place of the engraving: every cell shows the piece of map at the place
    where it *thinks* it is. When the cells are sure, the lines run almost straight.
    Cut it and watch the new ones argue.
    """)


@app.cell
def _(living):
    living("map", "heart")


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 5. From place to ink

    Once a cell knows its place, drawing is easy: it opens the picture at that
    address and shows the bit it finds there,

    $$\text{ink}(\text{cell}) = D(x, y)$$

    where $D$ is any picture at all. The rule never learned the engraving, so
    the engraving can be swapped while the cells go on living. It is also why
    the lines are finer than the cells, and why a wound looks like wet ink
    before it settles: the newborn cells are reading the right book at the
    wrong page.

    Change the drawing, then cut it.
    """)


@app.cell
def _(living):
    living("drawings", "heart")


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 6. How little is enough?

    A scrap has no plan of the rest in it, only cells that still know where
    they stood. That is enough: the ones on the rim have empty neighbours,
    new cells appear there, ask where they are, and the edge moves on until
    the answers say the heart ends here.

    How small can the scrap be? Move the slider, and let it grow.
    """)


@app.cell
def _(living):
    living("scrap", "heart", places=[[52, 30], [30, 36], [22, 14], [62, 38], [40, 18]])


@app.cell
def _(PAL, mo):
    _m = json.loads(public_bytes("scraps.json"))
    mo.vstack(
        [
            mo.Html(chances(_m["sizes"], {n: _m[n] for n in ("heart", "wave")}, _m["trials"], PAL)),
            mo.md(
                f"Scraps cut at random places, {_m['trials']} for each size: how many were whole again "
                f"after {_m['steps']} steps. Even one cell can be enough."
            ),
        ],
        align="center",
    )


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 7. How it learned

    At first the tables hold random numbers, and nothing grows. Training is a
    long series of small corrections. Let the cells live for 64 to 96 steps.
    Measure how wrong the result is: cells alive where there should be none,
    cells that are wrong about their place, neighbours that disagree. Nudge
    every number of the tables so that it would have been a little less wrong.
    Repeat 5,000 times.

    $$\begin{aligned}
    L =\ & (a - a^\ast)^2 && \text{alive?} \\
    +\ & 2\,|\mathbf p - \mathbf p^\ast|^2 && \text{in its place?} \\
    +\ & 4\,|\nabla(\mathbf p - \mathbf p^\ast)|^2 && \text{agreeing?}
    \end{aligned}$$

    Two habits make the difference between a drawing that appears and one that
    lasts. The cells often start from an earlier result instead of a seed, so
    they learn to *stay*. And three times in twelve that result is first cut in
    half, torn or pierced, so they learn that a hole is a place to grow.

    The slider goes through the training. Each heart grew from one cell, for
    200 steps, with the rule as it was at that moment. It is not a smooth
    climb: the wounds begin after 750 corrections, and at 1,000 the rule has
    lost its way so badly that a single cell usually dies. It gets over it.
    """)


@app.cell
def _(mo):
    learnt_steps, learnt = load_training()
    stage = mo.ui.slider(
        steps=[int(v) for v in learnt_steps], value=int(learnt_steps[0]),
        label="training steps", full_width=True, show_value=True,
    )
    stage
    return learnt, learnt_steps, stage


@app.cell
def _(PAL, heart, heart_art, learnt, learnt_steps, mo, stage):
    _s = learnt[list(learnt_steps).index(stage.value)]
    _off = astray(_s, heart)
    mo.vstack(
        [
            mo.Html(picture(draw(heart, fields(_s), heart_art, PAL, View.whole(heart)), 420)),
            mo.md(
                "nothing: every cell has died"
                if math.isinf(_off)
                else f"on average a cell is {_off:.1f} cells away from where it thinks it is"
            ),
        ],
        align="center",
    )


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 8. What differs from the paper

    The grid, the three things a cell sees, the small network, the coin toss
    and the training on damaged results are those of *Growing Neural Cellular
    Automata*. What changes here:

    - **Place instead of colour.** In the paper each cell learns its colour,
      so the picture is as coarse as the grid. Here it learns its place, and
      the picture is as fine as the drawing.
    - **Neighbours must agree.** An error between two neighbours breaks the
      lines, one that everybody shares does not show at all. In the heart at
      the top nearly every cell is wrong by about two places, all in the same
      direction: the drawing sits a little to one side, and that is all. The
      third term of the loss asks for mistakes of this kind.
    - **A bigger rule, with memory to spare.** 24 numbers a cell and 192 hidden
      units instead of 16 and 128.
    - **Seeds must survive.** Early in the training most single cells died in
      their first steps and taught nothing. A small extra term keeps them alive
      for twelve steps, until there is something to correct.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Credits

    The method: A. Mordvintsev, E. Randazzo, E. Niklasson, M. Levin,
    [*Growing Neural Cellular Automata*](https://distill.pub/2020/growing-ca/),
    Distill, 2020.

    The heart was modelled and engraved for this project. *Under the Wave off
    Kanagawa* is by Katsushika Hokusai, about 1831, redrawn here in one
    pigment from the impression in the Art Institute of Chicago (CC0).

    monex00, 2026
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## The code

    What follows is what ran above: the rule and the drawing, in numpy. The
    figures you can cut run the same rule in JavaScript (`public/living.js`).
    """)


@app.cell
def _(anywidget, traitlets):
    class Living(anywidget.AnyWidget):
        """A living figure. `carry_*` is a figure's data, sent once and shared
        by every other stage of the page."""

        _esm = public_bytes("living.js").decode()
        _css = public_bytes("living.css").decode()
        kind = traitlets.Unicode("try").tag(sync=True)
        figure = traitlets.Unicode("heart").tag(sync=True)
        figures = traitlets.List([]).tag(sync=True)
        places = traitlets.List([]).tag(sync=True)
        cell = traitlets.List([40, 24]).tag(sync=True)
        carry = traitlets.Dict({}).tag(sync=True)
        art = traitlets.Bytes(b"").tag(sync=True)
        weights = traitlets.Bytes(b"").tag(sync=True)
        grown = traitlets.Bytes(b"").tag(sync=True)

    def living(kind, figure, carry=None, **more):
        """One stage of the page: hero, try, look, map, drawings or scrap."""
        if carry:
            f = load_figure(carry)
            more |= {
                "carry": f.meta(),
                "art": public_bytes(f"{carry}.png"),
                "weights": np.concatenate([f.w[k].ravel() for k in ("w1", "b1", "w2")]).tobytes(),
                "grown": f.grown.tobytes(),
            }
        return Living(kind=kind, figure=figure, **more)

    return (living,)


@app.cell
def _():
    heart = load_figure("heart")
    heart_art = load_art("heart")
    return heart, heart_art


# --- the figures ----------------------------------------------------------------


@app.function
def public_bytes(name):
    """The bytes of public/<name>: from disk or, in the browser, from the page."""
    path = PUBLIC / name
    if path.exists():
        return path.read_bytes()
    import marimo as mo

    with urllib.request.urlopen(str(mo.notebook_location() / "public" / name)) as f:
        return f.read()


@app.function
def catalog():
    """public/figures.toml -> {name: entry}."""
    return {f["name"]: f for f in tomllib.loads(public_bytes("figures.toml").decode())["figure"]}


@app.class_definition
@dataclass(frozen=True)
class Figure:
    """A drawing, the rule that grows it, and one grown body."""

    name: str
    grid: tuple  # cells down, across
    seed: tuple  # the first cell
    k: int  # pixels of the drawing per cell
    span: float  # pixels of the drawing from black to white, each side of a line
    ink: str
    w: dict  # the rule: w1 (72, 192), b1 (192), w2 (192, 24)
    grown: np.ndarray  # (H, W, 24)
    body: np.ndarray  # (H, W) bool: where the training wanted living cells
    fire: float = 0.5  # the coin toss

    def meta(self):
        """What living.js needs to know."""
        c, hidden = self.w["w2"].shape[1], len(self.w["b1"])
        gh, gw = self.grid
        return {"name": self.name, "gh": gh, "gw": gw, "c": c, "hidden": hidden, "k": self.k,
                "span": self.span, "seed": list(self.seed), "ink": self.ink, "fire": self.fire}  # fmt: skip


@app.function
def load_figure(name):
    c = catalog()[name]
    with np.load(BytesIO(public_bytes(f"{name}.npz"))) as z:
        w = {k: z[k].astype(np.float32) for k in ("w1", "b1", "w2")}
        grown, body = z["grown"].astype(np.float32), z["body"]
    return Figure(name, tuple(c["grid"]), tuple(c["seed"]), c["k"], c["span"], c["ink"], w, grown, body)


@app.function
def load_art(name):
    """The drawing: (H k, W k, 2), ink and body, 0 to 1. Not a tone but a
    distance to the nearest line, 0.5 on the line's edge, so that it stays
    sharp at any size."""
    im = Image.open(BytesIO(public_bytes(f"{name}.png")))
    return np.asarray(im, np.float32)[..., :2] / 255


@app.function
def load_training():
    """(training steps, one grown heart for each: (n, H, W, 3), as x, alive, y)."""
    with np.load(BytesIO(public_bytes("training.npz"))) as z:
        return z["steps"], z["states"].astype(np.float32)


# --- the rule -------------------------------------------------------------------


@app.function
def correlate3(s, k):
    """Every channel of s (H, W, C) seen through a 3x3 filter; nothing outside."""
    h, w = s.shape[:2]
    p = np.pad(s, ((1, 1), (1, 1), (0, 0)))
    out = np.zeros_like(s)
    for i in range(3):
        for j in range(3):
            if k[i, j]:
                out += k[i, j] * p[i : i + h, j : j + w]
    return out


@app.function
def perceive(s):
    """What each cell sees: its numbers, and how they change across and down."""
    return np.concatenate([s, correlate3(s, SOBEL_X), correlate3(s, SOBEL_Y)], -1)


@app.function
def living_cells(s, threshold=0.1):
    """A cell is in play if it, or one of its eight neighbours, is alive."""
    a = np.pad(s[..., ALIVE], 1, constant_values=-np.inf)
    h, w = s.shape[:2]
    return np.max([a[i : i + h, j : j + w] for i in range(3) for j in range(3)], 0) > threshold


@app.function
def step(s, w, rng=None, mask=None, fire=0.5):
    """One step of every cell. s: (H, W, C). The coin tosses come from `rng`,
    or are given as `mask`."""
    before = living_cells(s)
    change = np.maximum(perceive(s) @ w["w1"] + w["b1"], 0) @ w["w2"]
    if mask is None:
        mask = rng.random(s.shape[:2]) < fire
    s = s + change * mask[..., None].astype(np.float32)
    return s * (before & living_cells(s))[..., None].astype(np.float32)


@app.function
def seed_state(grid, channels, at):
    """An empty grid with one living cell, which believes it is in the middle."""
    s = np.zeros((*grid, channels), np.float32)
    s[tuple(at)] = 1
    s[(*at, X)] = s[(*at, Y)] = 0
    return s


@app.class_definition
@dataclass(frozen=True)
class Dish:
    """The first steps from one cell, on a small square of the grid."""

    states: list
    born: np.ndarray  # the step each cell was born at
    at: tuple  # the square's top left cell on the whole grid

    @staticmethod
    def grow(fig, steps, size, seed):
        rng, half = np.random.default_rng(seed), size // 2
        s = seed_state((size, size), fig.grown.shape[-1], (half, half))
        states, born = [s], np.where(s[..., ALIVE] > 0.5, 0.0, np.inf)
        for t in range(1, steps + 1):
            s = step(s, fig.w, rng, fire=fig.fire)
            born = np.where((s[..., ALIVE] > 0.5) & np.isinf(born), t, born)
            states.append(s)
        return Dish(states, born, (fig.seed[0] - half, fig.seed[1] - half))


@app.function
def astray(s, fig):
    """How far cells are from where they think they are, in cells, on average."""
    f = fields(s, soft=False)
    on = s[..., ALIVE] > 0.5
    return float(np.hypot(f[..., 0], f[..., 1])[on].mean()) if on.any() else math.inf


# --- the drawing ----------------------------------------------------------------


@app.function
def fields(s, born=None, t=0, at=(0, 0), grid=None, gold=45.0, soft=True, quiet=False):
    """What the drawing needs of each cell, (H, W, 5): how far to the right and
    down of itself it thinks it is (in cells), whether it is alive, how new it
    is, and once more, plainly, whether it is alive. All but the last are
    averaged a little over the living cells around. `at`, `grid`: where
    this square of cells sits in the whole body. `quiet`: also mark, with a
    half, the cells that hold something but are not alive yet."""
    h, w = s.shape[:2]
    gh, gw = grid or (h, w)
    r, q = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = s[..., X] * gh / 2 - (q + at[1] + 0.5 - gw / 2)
    dy = s[..., -1 if s.shape[-1] == 3 else Y] * gh / 2 - (r + at[0] + 0.5 - gh / 2)
    on = (s[..., ALIVE] > 0.5).astype(np.float32)
    new = np.zeros_like(on) if born is None else np.exp(-np.maximum(t - born, 0) / gold)
    f = np.stack([dx * on, dy * on, on, np.where(on > 0, new, 0), on], -1).astype(np.float32)
    if not soft:
        return f
    g = np.exp(-(np.arange(-2, 3) ** 2) / 1.125)
    g /= g.sum()
    p = np.pad(f, ((2, 2), (2, 2), (0, 0)))
    p = sum(g[i] * p[i : i + h] for i in range(5))
    f = sum(g[i] * p[:, i : i + w] for i in range(5))
    f[..., [0, 1, 3]] /= np.maximum(f[..., 2:3], 1e-3)
    f[..., 4] = np.maximum(on, 0.5 * np.any(s != 0, -1)) if quiet else on
    return f


@app.class_definition
@dataclass(frozen=True)
class View:
    """What part of the cells is drawn, and how large."""

    size: tuple  # pixels down, across
    scale: float  # pixels per cell
    center: tuple = None  # the cell in the middle of the view; None: the middle one
    gap: float = 0.0  # space around each cell, each side, in cells

    @staticmethod
    def whole(fig, width=840):
        gh, gw = fig.grid
        k = width / gw
        return View((round(gh * k), width), k)

    @staticmethod
    def closer(fig, t, width=840, point=(47.0, 36.0), most=12.0):
        """From the whole figure (t = 0) to a few cells (t = 1)."""
        gh, gw = fig.grid
        zoom = most**t
        u = (1 - 1 / zoom) / (1 - 1 / most)
        c = (gh / 2 + (point[0] - gh / 2) * u, gw / 2 + (point[1] - gw / 2) * u)
        size = (round(width * 0.95), width)
        return View(size, zoom * 1.2 * size[0] / gh, c, 0.1 * min(1, t / 0.5))

    @staticmethod
    def nine(fig, r, q, width=480):
        return View((width, width), width / 3.1, (r + 0.5, q + 0.5), 0.05)


@app.function
def cubic(at, n):
    """(len(at), n): how much each of n cells counts at the places `at` (in
    cells), for a smooth curve through their middles (Catmull-Rom)."""
    b = np.floor(at - 0.5)
    t = at - 0.5 - b
    w = [((-0.5 * t + 1) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1,
         ((-1.5 * t + 2) * t + 0.5) * t, (0.5 * t - 0.5) * t * t]  # fmt: skip
    out = np.zeros((len(at), n), np.float32)
    for i in range(4):
        np.add.at(out, (np.arange(len(at)), np.clip(b + i - 1, 0, n - 1).astype(int)), w[i])
    return out


@app.function
def draw(fig, f, art, pal, view, at=(0, 0)):
    """The cells as a picture, (h, w, 3) uint8. Every point asks the cells
    around it where they think it is, and shows the drawing at that place."""
    (h, w), sc, (H, W) = view.size, view.scale, f.shape[:2]
    cy, cx = view.center or (H / 2, W / 2)
    y = (np.arange(h) + 0.5 - h / 2) / sc + cy
    x = (np.arange(w) + 0.5 - w / 2) / sc + cx
    ky, kx = cubic(y, H), cubic(x, W)
    dx, dy, near, new = (ky @ f[..., i] @ kx.T for i in range(4))
    inside = ((y >= 0) & (y <= H))[:, None] & ((x >= 0) & (x <= W))
    # the drawing at that place, first brought to about the size of the pixels
    n = max(1, int(fig.k / sc))
    a = art[: art.shape[0] // n * n, : art.shape[1] // n * n]
    a = a.reshape(a.shape[0] // n, n, a.shape[1] // n, n, 2).mean((1, 3))
    k = fig.k / n
    v = (y[:, None] + at[0] + dy) * k - 0.5
    u = (x[None] + at[1] + dx) * k - 0.5
    v, u = np.clip(v, 0, a.shape[0] - 1.001), np.clip(u, 0, a.shape[1] - 1.001)
    i, j = v.astype(int), u.astype(int)
    p, q = (v - i)[..., None], (u - j)[..., None]
    a = (a[i, j] * (1 - q) + a[i, j + 1] * q) * (1 - p) + (a[i + 1, j] * (1 - q) + a[i + 1, j + 1] * q) * p
    ink, body = np.moveaxis(np.clip((a - 0.5) * 2 * fig.span * sc / fig.k + 0.5, 0, 1), -1, 0)
    # the edge of the living tissue, with a thin line round it
    m = (near - 0.5) * 2
    live = np.clip(m * sc + 0.5, 0, 1) * inside
    if view.gap <= 0:
        rim = np.clip((min(max(0.1, 1.6 / sc), 0.35) - m) * sc + 0.5, 0, 1)
        ink = np.maximum(ink, rim * live * (body > 0.5))
    else:  # open: each cell a small square of its own
        r, c = np.clip(np.floor(y), 0, H - 1).astype(int), np.clip(np.floor(x), 0, W - 1).astype(int)
        here = f[r[:, None], c[None], 4]
        side = 0.5 - view.gap
        ey, ex = np.abs(y - r - 0.5)[:, None], np.abs(x - c - 0.5)[None]
        e = side - np.maximum(ey, ex)
        g = min(view.gap / 0.05, 1)
        ink = np.maximum(ink * (here == 1), np.clip((max(0.01, 1.2 / sc) - e) * sc + 0.5, 0, 1) * g * 0.4)
        ink = ink + (1 - ink) * smooth(0.35, 0.85, new) * g * (here == 1)
        body = body + (1 - body) * g
        live = (here > 0) * np.clip(e * sc + 0.5, 0, 1) * inside
    shown, inked = (live * body)[..., None], (live * body * ink)[..., None]
    tone = rgb(fig.ink) + (rgb(GOLD) - rgb(fig.ink)) * np.clip(new, 0, 1)[..., None]
    out = rgb(pal["bg"]) * (1 - shown) + rgb(SHEET) * (shown - inked) + tone * inked
    return np.round(np.clip(out, 0, 1) * 255).astype(np.uint8)


@app.function
def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


@app.function
def rgb(h):
    return np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


@app.function
def picture(a, width=560, bg=None):
    """An array as an <img>."""
    b = BytesIO()
    Image.fromarray(a).save(b, "PNG")
    src = base64.b64encode(b.getvalue()).decode()
    return (
        f'<img src="data:image/png;base64,{src}" alt="" '
        f'style="display:block;width:100%;max-width:{width}px;margin:0 auto">'
    )


@app.function
def bars(seen, pal, w=11, h=34):
    """What a cell sees, as three rows of 24 bars, up for more and down for less."""
    names = ("its own numbers", "change, left to right", "change, top to bottom")
    out, wide = [], w * seen.shape[1]
    for r, (row, name) in enumerate(zip(seen, names, strict=True)):
        mid = r * (2 * h + 34) + 24 + h
        out.append(f'<text x="0" y="{mid - h - 9}" font-size="12">{name}</text>')
        out.append(f'<path d="M0 {mid}H{wide}" stroke-width=".5"/>')
        for i, v in enumerate(row / max(np.abs(row).max(), 1e-6)):
            y = min(mid, mid - v * h)
            out.append(f'<rect x="{i * w + 2}" y="{y:.1f}" width="{w - 4}" height="{abs(v) * h:.1f}"/>')
    tall = 3 * (2 * h + 34) + 6
    return (
        f'<svg viewBox="0 0 {wide} {tall}" style="width:100%;max-width:{wide}px" fill="{pal["ink"]}" '
        f'stroke="{pal["ink"]}" stroke-width="0" font-family="IBM Plex Mono, monospace">{"".join(out)}</svg>'
    )


@app.function
def chances(sizes, counts, trials, pal, w=560, h=220):
    """How often a scrap of each size grew whole: one line for each figure."""
    x0, x1, y0, y1 = 48, w - 70, h - 40, 16
    px = [x0 + (x1 - x0) * math.log(s) / math.log(sizes[-1]) for s in sizes]
    out = []
    for v in (0, 0.5, 1):
        y = y0 + (y1 - y0) * v
        out.append(f'<path d="M{x0} {y}H{x1}" stroke-width=".5" opacity=".4"/>')
        out.append(f'<text x="{x0 - 8}" y="{y + 4}" text-anchor="end">{v:.0%}</text>')
    for x, s in zip(px, sizes, strict=True):
        out.append(f'<text x="{x:.1f}" y="{y0 + 18}" text-anchor="middle">{s}</text>')
    out.append(f'<text x="{(x0 + x1) / 2}" y="{h - 4}" text-anchor="middle">cells in the scrap</text>')
    last = []
    for (name, n), dash in zip(counts.items(), ("", "4 3"), strict=True):
        ys = [y0 + (y1 - y0) * v / trials for v in n]
        path = "L".join(f"{x:.1f} {y:.1f}" for x, y in zip(px, ys, strict=True))
        out.append(f'<path d="M{path}" stroke-width="1.6" fill="none" stroke-dasharray="{dash}"/>')
        y = ys[-1] + 4 + 14 * sum(abs(ys[-1] - v) < 12 for v in last)
        last.append(ys[-1])
        mark = f'<path d="M{x1 + 6} {y - 4}h12" stroke-width="1.6" stroke-dasharray="{dash}"/>'
        out.append(f'{mark}<text x="{x1 + 22}" y="{y}">{name}</text>')
    return (
        f'<svg viewBox="0 0 {w} {h}" style="display:block;width:100%;max-width:{w}px;margin:0 auto" '
        f'fill="{pal["ink"]}" stroke="{pal["ink"]}" stroke-width="0" font-size="11" '
        f'font-family="IBM Plex Mono, monospace">{"".join(out)}</svg>'
    )


if __name__ == "__main__":
    app.run()
