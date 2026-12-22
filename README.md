# 🌱 Ki

A drawing made of cells that **heals when you cut it**. Tear the heart in two
and each half grows back what it lost: two hearts. Tear those, and every piece
becomes a whole heart again. Nobody is in charge. Each of its 1,900 cells
follows the same short rule and sees only the eight cells around it.

This is a **neural cellular automaton**: a grid of cells whose rule was not
written by hand but learned. A reactive [marimo](https://marimo.io/) notebook
opens on a living heart to cut with the mouse or a finger, then takes the
method apart one idea at a time, in plain words, with things to touch.

$$
\mathbf s \;\leftarrow\; \mathbf s + m\, f_\theta(\mathbf s,\ \partial_x \mathbf s,\ \partial_y \mathbf s)
$$

<p align="center">
  <img src="docs/figures/cut.gif" width="82%" alt="an engraved heart is cut in two and each half grows whole again, the new cells in gold">
</p>

<p align="center">
  <a href="https://monex00.github.io/ki/"><b>Open the notebook in your browser</b></a>
  &nbsp;·&nbsp; nothing to install; the first visit takes a few seconds to wake up
</p>

*Ki* (木) is Japanese for tree: something that grows from a seed, and grows
back.

## Run it

```bash
uv run marimo edit ki.py
```

Draw a line across a figure to cut it. There are two, the heart and *The Great
Wave* by Hokusai, each with its own learned rule. App mode, without the code
showing:

```bash
uv run marimo run ki.py
```

Static page that runs entirely in the browser, no server:

```bash
uv run marimo export html-wasm ki.py -o site --mode run --no-sandbox
```

That is what `.github/workflows/pages.yml` does on every push, and what GitHub
Pages serves.

## The idea, in short

The notebook goes through this slowly.

### 1. A picture made of cells

<p align="center">
  <img src="docs/figures/cells.png" width="92%" alt="the heart, closer, and closer still: the engraving is a mosaic of small squares">
</p>

From far away it is an engraving. Up close it is cut into small squares, each
showing its own scrap of the lines. Those squares are the cells.

### 2. One small rule

A cell is 24 numbers, $\mathbf s$. At every step it looks at its own numbers
and at how they change across its neighbours, left to right and top to bottom,
and passes those 72 values through a small network, the same for every cell:

$$
f_\theta(\mathbf z) = \mathrm{relu}(\mathbf z\, W_1 + \mathbf b)\, W_2
$$

The answer is added to the cell's numbers. A coin toss, $m$, decides whether a
cell moves in this step at all, so there is no common clock. A cell with
nobody alive around it is emptied. That is everything: 18,624 numbers, in
three tables.

### 3. Where am I?

The cells do not learn the drawing. Each learns **where it is** in the body:
two of its 24 numbers are its own $x$ and $y$. The ink is then read off a fine
engraving at the place the cell believes it has.

This is why the lines ripple while the tissue grows. New cells are still wrong
about their place; as they settle it with their neighbours, the ripples calm
down into the engraving. It is also why the same cells can carry any other
drawing, and why the picture is much finer than the grid.

### 4. How it learned

Let the cells live for 64 to 96 steps, measure how wrong the result is, nudge
every number of the three tables so that it would have been a little less
wrong, 5,000 times:

$$
L = (a - a^\ast)^2 + 2\,|\mathbf p - \mathbf p^\ast|^2 + 4\,|\nabla(\mathbf p - \mathbf p^\ast)|^2
$$

alive where they should be, in the right place, agreeing with their
neighbours. The cells often start from an earlier result instead of a seed, so
they learn to stay; some of those results are first cut or pierced, so they
learn that a hole is a place to grow.

<p align="center">
  <img src="docs/figures/training.png" width="92%" alt="what one cell grows into after 100, 250, 500, 1000, 1500 and 5000 corrections; at 1000 nothing">
</p>

What a single cell grows into after 100, 250, 500, 1,000, 1,500 and 5,000
corrections. The gap is real: soon after the first wounds the rule loses its
way, and at 1,000 most seeds die. It gets over it.

## Differences from the paper

The grid, what a cell sees, the small network, the coin toss and the training
on damaged results are those of *Growing Neural Cellular Automata* (below).
What changes:

- a cell learns its **place**, not its colour, so the picture is as fine as
  the drawing and not as coarse as the grid;
- the loss asks **neighbours to agree**: an error that two neighbours do not
  share breaks the lines, one that everybody shares does not show;
- 24 numbers a cell and 192 hidden units, instead of 16 and 128;
- a small extra term keeps single cells alive through their first twelve
  steps, or early in the training most die and teach nothing.

## Train it

```bash
uv run --group train python learn.py heart              # about 10 minutes on a good GPU
uv run --group train python learn.py heart --steps 50   # just to see it move
```

The three tables end up in `out/heart/rule.npz`. The Wave took two passes, the
second with wounds from the first correction:

```bash
uv run --group train python learn.py wave --steps 3500 --batch 8
uv run --group train python learn.py wave --steps 3500 --lr 6e-4 --seed 1 --start out/wave/rule.npz
```

On Windows the default PyTorch has no GPU support; pick a CUDA build from
[pytorch.org](https://pytorch.org/get-started/locally/).

## Files

| file | what it does |
| --- | --- |
| `ki.py` | the marimo notebook: the rule (`step`), the drawing (`draw`), the explanation |
| `notebook.css` | the notebook's ink-on-paper theme |
| `ki_classic.py` | the same notebook without `notebook.css`, written by `tools/classic.py` |
| `public/living.js` | the living figures: the same rule in JavaScript, on worker threads, drawn with WebGL |
| `public/*.npz`, `*.png` | the two learned rules, a grown body each, and the two drawings |
| `learn.py` | the training, in PyTorch |
| `figures.py` | the pictures in this README, drawn by the notebook's own rule |
| `tools/cover.py` | something to look at while Python starts in the browser |
| `tests/` | the claims, checked |

The rule exists three times, because each place needs its own: numpy in the
notebook, to read; JavaScript in the page, because numpy in the browser is too
slow for a figure that moves; PyTorch, to learn. The tests hold them to the
same numbers.

The published page is the ink-on-paper notebook; the plain version is next to
it under [`/classic/`](https://monex00.github.io/ki/classic/).

## Verified

```bash
uv run pytest                 # needs node for the JavaScript
uv run --group train pytest   # with the training too
```

| check | expected |
| --- | --- |
| JavaScript against numpy, from a seed and from half a figure | the same numbers |
| PyTorch against numpy, on wounded figures | the same numbers |
| half a figure | grows whole, every cell near its place |
| a change far away | reaches a cell only through its neighbours, one step at a time |
| the same seed, the same tosses | the same figure |

Scraps cut at random places, 64 for each size: from 60 cells up, every one of
them grew into a whole figure again, heart and Wave. A single cell taken at
random managed it 24 times in the heart and 60 in the Wave.

## Credits

The method: A. Mordvintsev, E. Randazzo, E. Niklasson, M. Levin,
[*Growing Neural Cellular Automata*](https://distill.pub/2020/growing-ca/),
Distill, 2020.

The heart was modelled and engraved for this project. *Under the Wave off
Kanagawa* is by Katsushika Hokusai, about 1831, redrawn here in one pigment
from the impression in the
[Art Institute of Chicago](https://commons.wikimedia.org/wiki/File:1952.343_-_Under_the_Wave_off_Kanagawa_(Kanagawa_oki_nami.jpg),
1952.343 (CC0).

## License

Code: MIT, see [LICENSE](LICENSE).
