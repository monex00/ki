"""The pictures of the README, drawn by the notebook's own rule and pen.

    uv run python figures.py      # docs/figures/*, half a minute
"""

from pathlib import Path

import numpy as np
from PIL import Image

from ki import (
    ALIVE,
    GOLD,
    PAPER,
    View,
    draw,
    fields,
    load_art,
    load_figure,
    load_training,
    rgb,
    step,
)

OUT = Path(__file__).parent / "docs/figures"
SIZE = (364, 580)  # the animation, pixels down, across
SCALE = 5.4  # pixels per cell
TILT = np.radians(14)  # the cut
APART = 25.0  # how far each half moves, cells
HOLD, HEAL, END, EVERY = 14, 210, 22, 3  # frames whole; steps to heal; frames at the end; steps a frame
MS = 60  # a frame


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def cut(name="heart"):
    """One heart, cut in two, each half growing whole again."""
    fig, art = load_figure(name), load_art(name)
    H, W = fig.grid
    r, q = np.mgrid[0:H, 0:W] + 0.5
    side = (q - W / 2) * np.cos(TILT) + (r - H / 2) * np.sin(TILT)
    halves = [np.where((side * way > 0)[..., None], fig.grown, 0) for way in (-1, 1)]
    born = [np.where(h[..., ALIVE] > 0.5, -1e4, np.inf) for h in halves]
    rngs = [np.random.default_rng(k) for k in (11, 12)]

    def show(bodies, borns, t, apart):
        out = None
        for s, b, way in zip(bodies, borns, (-1, 1), strict=False):
            view = View(SIZE, SCALE, (H / 2, W / 2 - way * apart))
            one = draw(fig, fields(s, b, t), art, PAPER, view)
            out = one if out is None else np.minimum(out, one)  # ink over paper
        return out

    frames = [show([fig.grown], [np.full((H, W), -1e4)], 0, 0)] * HOLD
    parting = 10
    frames += [show(halves, born, 0, APART * ease(k / parting)) for k in range(1, parting + 1)]
    for t in range(1, HEAL + 1):
        for i in (0, 1):
            halves[i] = step(halves[i], fig.w, rngs[i])
            on = halves[i][..., ALIVE] > 0.5
            born[i] = np.where(on, np.where(np.isinf(born[i]), t, born[i]), np.inf)
        if t % EVERY == 0:
            frames.append(show(halves, born, t, APART))
    frames += [frames[-1]] * END
    pal = palette(fig.ink)
    ims = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    ims[0].save(OUT / "cut.gif", save_all=True, append_images=ims[1:], duration=MS, loop=0, optimize=True)


def palette(ink, tones=12, heats=5):
    """The colours of a drawing, paper to ink and paper to gold: one palette
    for all the frames, or the paper flickers."""
    paper, ink, gold = rgb(PAPER["bg"]), rgb(ink), rgb(GOLD)
    warm = [ink + (gold - ink) * h for h in np.linspace(0, 1, heats)]
    c = [paper + (w - paper) * t for w in warm for t in np.linspace(0, 1, tones)]
    im = Image.new("P", (1, 1))
    im.putpalette(np.round(np.array(c) * 255).astype(np.uint8).ravel().tolist())
    return im


def closer():
    """The heart, from the whole to its cells."""
    fig, art = load_figure("heart"), load_art("heart")
    f = fields(fig.grown)
    row = [draw(fig, f, art, PAPER, View.closer(fig, t, 560)) for t in (0, 0.35, 0.8)]
    save("cells.png", join(row))


def training():
    """What one cell grows into, at six moments of the training."""
    fig, art = load_figure("heart"), load_art("heart")
    steps, states = load_training()
    keep = [list(steps).index(n) for n in (100, 250, 500, 1000, 1500, 5000)]
    save("training.png", join([draw(fig, fields(states[i]), art, PAPER, View.whole(fig, 320)) for i in keep]))


def join(row, gap=16):
    pad = np.full((row[0].shape[0], gap, 3), row[0][0, 0], np.uint8)
    return np.concatenate([x for im in row for x in (im, pad)][:-1], 1)


def save(name, a):
    Image.fromarray(a).quantize(64, dither=Image.Dither.NONE).save(OUT / name, optimize=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cut()
    closer()
    training()
