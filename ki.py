# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo", "numpy", "scipy", "matplotlib", "pillow"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="Ki",
    css_file="notebook.css",
)

with app.setup:
    # Everything defined here and in @app.function / @app.class_definition cells
    # is importable:  from ki import Arch, step, make_target, halftone, ...
    # render.py, train.py and the tests import from this file. It is the single
    # source of truth for inference (the numpy NCA), the targets, the damage
    # and the drawing. Training (torch) lives in train.py and is tested against
    # the numpy model here.
    import itertools
    import json
    import math
    import tomllib
    from dataclasses import asdict, dataclass, fields, replace
    from pathlib import Path

    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

    ROOT = Path(__file__).parent
    PIECES = ROOT / "pieces.toml"
    TARGETS = ROOT / "targets"
    FONTS = ROOT / "fonts"
    OUT = ROOT / "out"

    # Two palettes, strictly MONOCHROME. Tone comes from the density of the
    # dots, never from a colormap. One accent only when it means something
    # (the gold of a wound's memory), set per piece.
    PAPER = {"bg": "#f4f0e8", "ink": "#383b3e", "accent": "#c39a3e"}
    NIGHT = {"bg": "#1d252b", "ink": "#fbfcfc", "accent": "#d8ae4f"}
    # pop: one dot for each cell, its colour from its ink (see cell_dots)
    POP = {
        "bg": "#121212",
        "ink": "#f6ecdc",  # texts
        "light": "#f6ecdc",
        "mid": "#e5252d",
        "dark": "#7d1016",
        "accent": "#ffc21a",
    }
    PALETTES = {"paper": PAPER, "night": NIGHT, "pop": POP}
    SIGNATURE = "monex00, 2026"

    # The state of a cell: channel 0 is ink (the tone it shows), channel 1 says
    # it is alive, then the signal channels (Arch.signal of them), then hidden
    # channels only the rule reads.
    INK, ALIVE = 0, 1
    # with Signal "memory" (Arch.signal >= 2): the memory of a wound, drawn in
    # the accent colour, and the trigger a cut switches on at its edge
    MEMORY, TRIGGER = 2, 3

    # The 3x3 filters every cell sees its neighbourhood through. Applied as
    # cross-correlation (torch's conv2d), rows are y going down.
    SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32) / 8
    SOBEL_Y = SOBEL_X.T.copy()
    LAPLACIAN = np.array([[1, 2, 1], [2, -12, 2], [1, 2, 1]], np.float32) / 16


@app.class_definition
@dataclass(frozen=True)
class Arch:
    """The rule: what a cell sees and how big its little network is."""

    channels: int = 16  # numbers per cell: ink, alive, signal, hidden
    signal: int = 0  # signal channels, right after ink and alive (the wound signal)
    hidden: int = 128  # width of the hidden layer
    perception: str = "sobel"  # "sobel": value, d/dx, d/dy. "isotropic": value, laplacian, |grad|
    fire_rate: float = 0.5  # chance that a cell updates at a given step
    alive_threshold: float = 0.1  # alive if a 3x3 neighbour's alive channel is above this
    grad_eps: float = 1e-3  # |grad| = sqrt(gx^2 + gy^2 + eps), smooth at zero
    seed_ink: float = 0.0  # the seed's ink. At 1 most seeds died: no gradient, never relearnt

    @property
    def inputs(self):
        return 3 * self.channels


@app.class_definition
@dataclass(frozen=True)
class Target:
    """How a drawing becomes what the cells should grow."""

    size: int = 64  # grid side, cells
    margin: float = 0.15  # empty border around the form, fraction of the side
    supersample: int = 8  # drawn this many times larger, then averaged down
    alive_from_ink: float = 0.05  # image targets without alpha: alive where ink > this


@app.class_definition
@dataclass(frozen=True)
class Damage:
    """Wounds. During training a random one; in a render the piece's script."""

    kinds: tuple = ("disc", "line", "half")  # what training draws from; half: a 50% cut
    radius: tuple = (0.05, 0.2)  # disc radius, fraction of the side (as the original)
    width: tuple = (0.04, 0.1)  # a line cut's width, fraction of the side
    spread: float = 0.25  # wound centres within this distance of the middle, fraction
    wiggle: float = 0.0  # line and half cuts by hand: how far they stray, fraction of the side


@app.class_definition
@dataclass(frozen=True)
class Signal:
    """What a cut does besides removing cells. "none": plain regrowth.
    "memory" (Kintsugi): the cut switches on a trigger channel in the living
    cells at its edge; the rule learns to regrow the form and to leave the
    memory channel at 1 where the wound was, for good."""

    kind: str = "none"  # "none" or "memory"
    reach: int = 2  # the trigger: living cells within this many cells of the wound
    band: float = 1.0  # the memory's target: the wound, softened by this many cells
    weight: float = 1.0  # weight of the memory in the loss, against ink and alive
    seam: float = 0.0  # >0: only the wound's cells this close (cells) to what is left remember it


@app.class_definition
@dataclass(frozen=True)
class Script:
    """What happens in a render: grow, cut once, regrow."""

    grow: int = 160  # steps from the seed before the cut
    cut: str = "half"  # "half", "disc" or "line"
    angle: float = 0.0  # degrees; "half" removes the side the angle points to
    radius: float = 0.25  # disc cut, fraction of the side
    width: float = 0.1  # line cut, fraction of the side
    regrow: int = 160  # steps after the cut
    seed: int = 0  # the random updates of the cells, and the hand of the cut
    wiggle: float = 0.0  # a cut by hand: how far it strays from straight, fraction of the side


@app.class_definition
@dataclass(frozen=True)
class Look:
    """Halftone: a cell's ink becomes dots, tone from their size."""

    pitch: float = 9.0  # distance between dots, px at 1080 wide
    angle: float = 45.0  # screen angle, degrees
    dot_max: float = 0.72  # radius of a full-ink dot, in pitches (>0.707: solid)
    gamma: float = 1.0  # ink ** gamma before the dot size
    min_ink: float = 0.02  # lighter than this: no dot
    fill: float = 0.86  # the grid covers this share of the short side
    signature_size: float = 0.016  # signature type size, fraction of the height
    signature_alpha: float = 0.65
    signature_margin: float = 0.03  # from the bottom right corner, fraction of the width
    label_size: float = 0.05  # contact-sheet labels, fraction of a tile
    label_band: float = 0.1  # the strip above each tile that holds its label
    wobble: float = 0.0  # dots drift around their place by this much, in pitches (0: still)
    wobble_hz: float = 0.4  # how fast, on average; every dot has its own pace and phase
    wobble_period: float = 0.0  # seconds after which every dot is back (0: no period)
    accent_edge: tuple = (0.35, 0.6)  # memory -> accent: none below, full above (a crisp seam)
    cell_dot: float = 0.43  # radius of a full dot when the screen is the cells (View.cells = 1)
    cell_wobble: float = 0.35  # how much of the wobble is left on that screen
    relief: float = 1.3  # the gold seam as a raised line lit from the upper left: how strongly
    relief_blur: float = 0.9  # how round the raised line is, cells
    glint: float = 0.55  # a band of light passing over the gold: how bright
    glint_width: float = 0.07  # and how wide, fraction of the side


@app.class_definition
@dataclass(frozen=True)
class Dots:
    """Pop art made of the cells: one dot for each living cell, in a POP
    palette. Light, half shade, shade: three flat colours, as a comic prints;
    a cell that remembers a wound is gold. Radii in cells, 0.5: they touch."""

    light_to: float = 0.33  # ink up to here: a light dot
    mid_to: float = 0.75  # up to here: half shade; above: shade
    alive: float = 0.5  # a cell is drawn when its alive channel is above this
    gold: float = 0.5  # and is gold when its memory is above this
    light: float = 0.49
    mid: tuple = (0.47, 0.31)  # half shade: from its lighter end to its darker one
    dark: tuple = (0.25, 0.19)
    accent: float = 0.5


@app.class_definition
@dataclass(frozen=True)
class View:
    """The camera on a halftone. The default is the whole grid, centred."""

    zoom: float = 1.0
    focus: tuple = None  # the point (x, y), in cells, the camera holds; None: the middle
    at: tuple = (0.5, 0.5)  # where that point shows, fraction of the image
    cells: float = 0.0  # 0: the turned halftone screen. 1: one dot for each cell
    near: float = 1.0  # with cells = 1: size of the 8 dots around the focus
    far: float = 1.0  # and of all the others
    window: tuple = None  # (top, bottom, soft), fraction of the height: dots shrink outside


@app.function
def resolve(cls, overrides=None, **knobs):
    """A dataclass from its defaults, then a dict of overrides (pieces.toml),
    then knobs (sliders, command line). Lists become tuples."""
    over = {**(overrides or {}), **knobs}
    unknown = set(over) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown fields {sorted(unknown)}")
    over = {k: tuple(v) if isinstance(v, list) else v for k, v in over.items()}
    return replace(cls(), **over)


@app.function
def load_pieces(path=PIECES):
    """pieces.toml -> {slug: entry}."""
    with open(path, "rb") as f:
        return {p["slug"]: p for p in tomllib.load(f)["piece"]}


@app.function
def piece_signal(entry):
    """A piece's Signal: its `signal` kind and [piece.signal_opts] table."""
    return resolve(Signal, entry.get("signal_opts"), kind=entry.get("signal", "none"))


@app.function
def piece_params(entry):
    """(Arch, Target, Damage, Script, Look) of a piece: defaults, then its
    [piece.arch], [piece.target], ... tables. The grid side is `grid`."""
    tgt = {**entry.get("target_opts", {})}
    if "grid" in entry:
        tgt["size"] = entry["grid"]
    return (
        resolve(Arch, entry.get("arch")),
        resolve(Target, tgt),
        resolve(Damage, entry.get("damage")),
        resolve(Script, entry.get("script")),
        resolve(Look, entry.get("look")),
    )


# --- targets --------------------------------------------------------------


@app.function
def blank_canvas(t):
    n = t.size * t.supersample
    return Image.new("L", (n, n), 0), n


@app.function
def coverage_at_grid(img, t):
    """Supersampled drawing (0..255) -> coverage at grid size (0..1)."""
    return np.asarray(img.resize((t.size, t.size), Image.Resampling.BOX), np.float32) / 255


@app.function
def drawing_box(t):
    """(centre, half side) of the drawing area in supersampled px."""
    n = t.size * t.supersample
    return n / 2, n / 2 * (1 - 2 * t.margin)


@app.function
def draw_disc(t):
    img, _ = blank_canvas(t)
    c, r = drawing_box(t)
    ImageDraw.Draw(img).ellipse([c - r, c - r, c + r, c + r], fill=255)
    a = coverage_at_grid(img, t)
    return a, a


@app.function
def draw_snowflake(t):
    """Six arms, two pairs of side branches each, a small hexagon at the heart."""
    img, _ = blank_canvas(t)
    d = ImageDraw.Draw(img)
    c, R = drawing_box(t)
    w = max(1, round(R * 0.09))
    for k in range(6):
        a = math.radians(90 + 60 * k)
        ux, uy = math.cos(a), -math.sin(a)
        d.line([c, c, c + R * ux, c + R * uy], fill=255, width=w)
        for at, length in ((0.38, 0.36), (0.66, 0.26)):
            px, py = c + at * R * ux, c + at * R * uy
            for side in (-1, 1):
                b = a + side * math.radians(60)
                d.line(
                    [px, py, px + length * R * math.cos(b), py - length * R * math.sin(b)],
                    fill=255,
                    width=w,
                )
    hexagon = [
        (
            c + 0.2 * R * math.cos(math.radians(30 + 60 * k)),
            c + 0.2 * R * math.sin(math.radians(30 + 60 * k)),
        )
        for k in range(6)
    ]
    d.polygon(hexagon, fill=255)
    a = coverage_at_grid(img, t)
    return a, a


@app.function
def star_points(cx, cy, r_out, r_in, n=5, rot=90):
    pts = []
    for k in range(2 * n):
        r = r_out if k % 2 == 0 else r_in
        a = math.radians(rot + 180 * k / n)
        pts.append((cx + r * math.cos(a), cy - r * math.sin(a)))
    return pts


@app.function
def draw_star(t):
    img, _ = blank_canvas(t)
    c, R = drawing_box(t)
    ImageDraw.Draw(img).polygon(star_points(c, c * 1.04, R, R * 0.42), fill=255)
    a = coverage_at_grid(img, t)
    return a, a


@app.function
def draw_fir(t):
    """Three tiers, a trunk, a star on top. The tiers a shade lighter than the
    trunk and the star, so the tone has something to say."""
    alive, _ = blank_canvas(t)
    ink, _ = blank_canvas(t)
    da, di = ImageDraw.Draw(alive), ImageDraw.Draw(ink)
    c, R = drawing_box(t)
    top, bottom = c - R, c + R
    star_r = 0.16 * R
    trunk_h, trunk_w = 0.16 * R, 0.12 * R
    body_top, body_bottom = top + 1.7 * star_r, bottom - trunk_h
    tiers = 3
    span = (body_bottom - body_top) / tiers
    for k in range(tiers):
        y0 = body_top + k * span - (0.35 * span if k else 0)
        y1 = body_top + (k + 1) * span
        half = (0.42 + 0.22 * k) * R
        tri = [(c, y0), (c - half, y1), (c + half, y1)]
        da.polygon(tri, fill=255)
        di.polygon(tri, fill=round(255 * 0.8))
    trunk = [c - trunk_w, body_bottom, c + trunk_w, bottom]
    star = star_points(c, top + star_r, star_r, star_r * 0.45)
    for d in (da, di):
        d.rectangle(trunk, fill=255)
        d.polygon(star, fill=255)
    return coverage_at_grid(ink, t), coverage_at_grid(alive, t)


@app.function
def draw_bowl(t):
    """A tea bowl seen from the side, a little from above, lit from the upper
    left: the outside lighter on the left with a soft glint, darker round to
    the right; inside, the wall facing the light is the lighter one; the lip
    catches the light on the left; a foot ring underneath."""
    n = t.size * t.supersample
    c, R = drawing_box(t)
    rx, ry = 0.98 * R, 0.24 * R  # the rim
    rim_y = c - 0.42 * R
    depth = 0.92 * R  # rim to the bottom of the body
    lip = 0.06 * R

    def mask(draw):
        img = Image.new("L", (n, n), 0)
        draw(ImageDraw.Draw(img))
        return np.asarray(img, np.float32) / 255

    body = mask(lambda d: d.polygon(
        [(c + rx * math.cos(a), rim_y + depth * math.sin(a)) for a in np.linspace(0, math.pi, 96)],
        fill=255))  # fmt: skip
    foot_w, foot_h = 0.34 * R, 0.13 * R
    foot = mask(lambda d: d.rectangle(
        [c - foot_w, rim_y + depth - 0.04 * R, c + foot_w, rim_y + depth + foot_h], fill=255))  # fmt: skip
    rim = mask(lambda d: d.ellipse([c - rx, rim_y - ry, c + rx, rim_y + ry], fill=255))
    inner = mask(lambda d: d.ellipse(
        [c - rx + lip, rim_y - ry + 0.6 * lip, c + rx - lip, rim_y + ry - 0.4 * lip], fill=255))  # fmt: skip
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    xn = (xx - c) / rx  # -1 at the left of the rim, 1 at the right
    yn = np.clip((yy - rim_y) / depth, 0, 1)  # 0 at the rim, 1 at the bottom
    lit = (xn + 1) / 2  # 0 facing the light, 1 away from it

    def glint(x0, w):
        return np.exp(-(((xn - x0) / w) ** 2))

    outside = np.clip(0.5 + 0.38 * lit + 0.08 * yn - 0.22 * glint(-0.5, 0.16), 0.2, 0.95)
    foot_ink = np.clip(0.72 + 0.22 * lit, 0, 0.95)
    lip_ink = np.clip(0.93 - 0.3 * glint(-0.45, 0.2), 0.5, 0.95)
    inside = np.clip(0.1 + 0.3 * (1 - lit), 0.08, 0.42)
    ink = np.maximum(body, foot) * np.where(foot > body, foot_ink, outside)
    ink = np.where(rim > 0, lip_ink, ink)
    ink = np.where(inner > 0, inside, ink)
    alive = np.maximum.reduce([body, foot, rim])

    def grid(a):
        img = Image.fromarray(np.round(255 * np.clip(a, 0, 1)).astype(np.uint8), "L")
        return coverage_at_grid(img, t)

    return grid(ink * alive), grid(alive)


@app.function
def draw_text(word, t):
    """A word in Instrument Serif, as large as the box allows."""
    font_path = FONTS / "InstrumentSerif-Regular.ttf"
    c, R = drawing_box(t)
    size = 400
    font = ImageFont.truetype(str(font_path), size)
    x0, y0, x1, y1 = font.getbbox(word)
    scale = 2 * R / max(x1 - x0, y1 - y0)
    font = ImageFont.truetype(str(font_path), max(1, int(size * scale)))
    x0, y0, x1, y1 = font.getbbox(word)
    img, _ = blank_canvas(t)
    ImageDraw.Draw(img).text((c - (x0 + x1) / 2, c - (y0 + y1) / 2), word, font=font, fill=255)
    a = coverage_at_grid(img, t)
    return a, a


@app.function
def load_image_target(name, t):
    """A grayscale (or RGBA) image in targets/: dark is ink, alpha (if any) alive."""
    img = Image.open(TARGETS / name)
    side = round(t.size * (1 - 2 * t.margin))
    rgba = img.convert("RGBA")
    rgba.thumbnail((side, side), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (t.size, t.size), (255, 255, 255, 0))
    canvas.paste(rgba, ((t.size - rgba.width) // 2, (t.size - rgba.height) // 2))
    a = np.asarray(canvas, np.float32) / 255
    ink = (1 - a[..., :3].mean(-1)) * a[..., 3]
    has_alpha = img.mode in ("RGBA", "LA") or "transparency" in img.info
    alive = a[..., 3] if has_alpha else (ink > t.alive_from_ink).astype(np.float32)
    return ink.astype(np.float32), alive.astype(np.float32)


@app.function
def make_target(name, t=None):
    """name -> (ink, alive), both (size, size) in 0..1.

    "disc", "snowflake", "fir", "star": drawn here. "text:WORD": a word.
    "image:file.png": a file in targets/."""
    t = t or Target()
    drawn = {
        "disc": draw_disc,
        "snowflake": draw_snowflake,
        "fir": draw_fir,
        "star": draw_star,
        "bowl": draw_bowl,
    }
    if name in drawn:
        return drawn[name](t)
    if name.startswith("text:"):
        return draw_text(name[5:], t)
    if name.startswith("image:"):
        return load_image_target(name[6:], t)
    raise ValueError(f"unknown target {name!r}: drawn {sorted(drawn)}, text:WORD or image:file")


# --- the rule (numpy) ---------------------------------------------------------


@app.function
def correlate3(s, k):
    """3x3 cross-correlation of every channel of s (..., H, W, C) with k, zero
    padded: what torch's conv2d(padding=1, groups=C) computes."""
    h, w = s.shape[-3], s.shape[-2]
    p = np.pad(s, [(0, 0)] * (s.ndim - 3) + [(1, 1), (1, 1), (0, 0)])
    out = np.zeros_like(s)
    for i in range(3):
        for j in range(3):
            if k[i, j]:
                out += k[i, j] * p[..., i : i + h, j : j + w, :]
    return out


@app.function
def maxpool3(a):
    """3x3 max of a (..., H, W), stride 1, -inf padding (torch's max_pool2d)."""
    h, w = a.shape[-2], a.shape[-1]
    p = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(1, 1), (1, 1)], constant_values=-np.inf)
    out = p[..., 0:h, 0:w]
    for i in range(3):
        for j in range(3):
            out = np.maximum(out, p[..., i : i + h, j : j + w])
    return out


@app.function
def perceive(s, arch):
    """What a cell sees: (..., H, W, C) -> (..., H, W, 3C), in three blocks of C."""
    if arch.perception == "sobel":
        return np.concatenate([s, correlate3(s, SOBEL_X), correlate3(s, SOBEL_Y)], -1)
    if arch.perception == "isotropic":
        gx, gy = correlate3(s, SOBEL_X), correlate3(s, SOBEL_Y)
        norm = np.sqrt(gx * gx + gy * gy + np.float32(arch.grad_eps))
        return np.concatenate([s, correlate3(s, LAPLACIAN), norm], -1)
    raise ValueError(f"unknown perception {arch.perception!r}")


@app.function
def alive_mask(s, arch):
    """A cell lives if it or a neighbour has alive channel above the threshold."""
    return maxpool3(s[..., ALIVE]) > arch.alive_threshold


@app.function
def step(s, w, arch, rng=None, mask=None):
    """One step of the rule on every cell at once.

    s: (..., H, W, C) float32. w: {"w1": (3C, hidden), "b1": (hidden,),
    "w2": (hidden, C)}. Cells update where `mask` is true; without a mask,
    each cell fires with probability arch.fire_rate, drawn from `rng`."""
    pre = alive_mask(s, arch)
    h = np.maximum(perceive(s, arch) @ w["w1"] + w["b1"], 0)
    ds = h @ w["w2"]
    if mask is None:
        mask = rng.random(s.shape[:-1]) < arch.fire_rate
    s = s + ds * mask[..., None].astype(np.float32)
    life = pre & alive_mask(s, arch)
    return s * life[..., None].astype(np.float32)


@app.function
def seed_state(size, arch, at=None):
    """An empty grid with one living cell (middle by default): every channel
    at 1 but ink, at arch.seed_ink."""
    s = np.zeros((size, size, arch.channels), np.float32)
    y, x = at or (size // 2, size // 2)
    s[y, x, :] = 1.0
    s[y, x, INK] = arch.seed_ink
    return s


@app.function
def random_weights(arch, rng, scale=0.1):
    """Weights with every layer non-zero (tests): unlike a fresh model, whose
    last layer is zero and does nothing."""
    return {
        "w1": (rng.standard_normal((arch.inputs, arch.hidden)) * scale).astype(np.float32),
        "b1": (rng.standard_normal(arch.hidden) * scale).astype(np.float32),
        "w2": (rng.standard_normal((arch.hidden, arch.channels)) * scale).astype(np.float32),
    }


@app.function
def init_weights(arch, rng):
    """A fresh rule: first layer as torch's Linear default (uniform in
    +-1/sqrt(fan in)), last layer zero, so at first nothing changes."""
    b = 1 / math.sqrt(arch.inputs)
    return {
        "w1": rng.uniform(-b, b, (arch.inputs, arch.hidden)).astype(np.float32),
        "b1": rng.uniform(-b, b, arch.hidden).astype(np.float32),
        "w2": np.zeros((arch.hidden, arch.channels), np.float32),
    }


@app.function
def save_weights(path, w, arch, **meta):
    """Weights + the Arch that reads them (+ any json-able meta) in one .npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **{k: np.asarray(v, np.float32) for k, v in w.items()},
        arch=json.dumps(asdict(arch)),
        meta=json.dumps(meta),
    )


@app.function
def load_weights(path):
    """.npz -> (weights, Arch, meta)."""
    with np.load(path) as z:
        w = {k: z[k].astype(np.float32) for k in ("w1", "b1", "w2")}
        arch = resolve(Arch, json.loads(str(z["arch"])))
        meta = json.loads(str(z["meta"]))
    return w, arch, meta


# --- damage -------------------------------------------------------------------


@app.function
def wound(
    size,
    kind,
    rng=None,
    damage=None,
    *,
    center=None,
    angle=None,
    radius=None,
    width=None,
    wiggle=0.0,
    hand=0,
):
    """Boolean (size, size) mask of the cells a cut removes.

    kind "disc": a round hole. "line": a straight cut of some width. "half":
    the half-plane the angle points to (through the centre by default).
    "crack": a line with one or two thinner branches off it, as a cracked
    bowl has (their places and turns picked by `hand`).
    "fracture": a broken line with kinks and thin branches, as brittle things
    break, all its turns picked by `hand`. Unset geometry is
    drawn from `rng` within `damage`'s ranges. With `wiggle`, line, crack and
    half cuts follow hand_offset (seed `hand`), as if drawn by hand."""
    d = damage or Damage()
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    if center is None:
        if kind == "half":
            center = (0.5, 0.5)
        else:
            center = 0.5 + rng.uniform(-d.spread, d.spread, 2)
    cx, cy = center[0] * size, center[1] * size
    if kind == "disc":
        r = (radius if radius is not None else rng.uniform(*d.radius)) * size
        return (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
    a = math.radians(angle if angle is not None else rng.uniform(0, 360))
    along, _ = cut_path(size, center, a, wiggle, hand)
    if kind == "half":
        return along > 0
    if kind == "fracture":
        wdt = (width if width is not None else rng.uniform(*d.width)) * size
        return fracture(size, (cx, cy), a, wdt, hand)
    if kind not in ("line", "crack"):
        raise ValueError(f"unknown damage {kind!r}")
    wdt = (width if width is not None else rng.uniform(*d.width)) * size
    m = np.abs(along) < wdt / 2
    if kind == "crack":
        m |= crack_branches(size, (cx, cy), a, wdt, wiggle, hand, xx, yy)
    return m


@app.function
def fracture(size, centre, a, wdt, hand, branches=3):
    """A crack through `centre` (cells) along the angle `a`, straight pieces
    with a kink between them, `wdt` cells wide, right across the grid, and
    branches of the same width that leave it at its kinks and soon stop."""
    r = np.random.default_rng(hand)
    along = np.array([math.sin(a), math.cos(a)])  # x, y down

    def walk(p, d, piece, count, turn):
        pts, heading = [np.asarray(p, float)], math.atan2(d[1], d[0])
        for _ in range(count):
            b, length = heading + r.uniform(-turn, turn), piece * size * r.uniform(0.5, 1.5)
            pts.append(pts[-1] + length * np.array([math.cos(b), math.sin(b)]))
        return pts

    main = walk(centre, -along, 0.07, 14, 0.65)[::-1][:-1] + walk(centre, along, 0.07, 14, 0.65)
    paths = [main]
    for _ in range(branches):
        k = len(main) // 2 + int(r.integers(-5, 6))
        turn, way = r.uniform(0.6, 1.1) * r.choice([-1, 1]), r.choice([-1, 1])
        c, s = math.cos(turn), math.sin(turn)
        d = way * np.array([c * along[0] - s * along[1], s * along[0] + c * along[1]])
        paths.append(walk(main[k], d, 0.045, int(r.integers(2, 5)), 0.5))
    yy, xx = np.mgrid[0:size, 0:size] + 0.5
    m = np.zeros((size, size), bool)
    for pts in paths:
        for p, q in itertools.pairwise(pts):
            v = q - p
            t = np.clip(((xx - p[0]) * v[0] + (yy - p[1]) * v[1]) / (v @ v), 0, 1)
            m |= np.hypot(xx - p[0] - t * v[0], yy - p[1] - t * v[1]) < wdt / 2
    return m


@app.function
def cut_path(size, center, a, wiggle=0.0, hand=0):
    """(along, tangent) of every cell, in cells: the signed distance from a
    cut's path, straight or by hand, positive on the side the angle `a`
    (radians, y up on screen) points to, and the place along it."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    x, y = xx - center[0] * size, yy - center[1] * size
    along = x * math.cos(a) - y * math.sin(a)
    tangent = x * math.sin(a) + y * math.cos(a)
    if wiggle:
        along = along - hand_offset(tangent / size, wiggle, hand) * size
    return along, tangent


@app.function
def pull_apart(grid, along, a, gap):
    """A grid drawn with its two sides of a cut moved `gap` cells away from
    each other (drawing only: the cells do not move)."""
    if gap <= 0:
        return grid
    yy, xx = np.mgrid[0 : grid.shape[0], 0 : grid.shape[1]].astype(np.float32)
    side = np.where(along > 0, 1.0, -1.0) * gap
    out = map_coordinates(
        grid.astype(np.float32), [yy + side * math.sin(a), xx - side * math.cos(a)], order=1
    )
    return out * (np.abs(along) > gap)


@app.function
def crack_branches(size, centre, a, wdt, wiggle, hand, xx, yy):
    """The branches of a crack: one or two, each leaving the main crack at
    a point picked by `hand`, turning 25-50 degrees off it, 15-30% of the
    side long, thinner than the main crack and tapering to nothing."""
    r = np.random.default_rng(hand + 1)
    normal = np.array([math.cos(a), -math.sin(a)])  # x, y down
    along = np.array([math.sin(a), math.cos(a)])
    m = np.zeros(xx.shape, bool)
    for k in range(int(r.integers(1, 3))):
        t0 = r.uniform(-0.3, 0.3)  # where it leaves the main crack, fraction of the side
        off = float(hand_offset(t0, wiggle, hand)) if wiggle else 0.0
        start = np.array(centre) + (t0 * along + off * normal) * size
        turn = math.radians(r.uniform(25, 50)) * r.choice([-1, 1])
        sign = r.choice([-1, 1])  # which way along the main crack it heads
        b = sign * (along * math.cos(turn) + normal * math.sin(turn))
        perp = np.array([-b[1], b[0]])
        length = r.uniform(0.15, 0.3) * size
        rx, ry = xx - start[0], yy - start[1]
        u = rx * b[0] + ry * b[1]  # along the branch, cells
        v = rx * perp[0] + ry * perp[1]
        if wiggle:
            v = v - hand_offset(u / size, 0.7 * wiggle, hand + 2 + k) * size
        half_w = 0.6 * wdt / 2 * np.clip(1 - u / length, 0, 1)
        m |= (u >= 0) & (u <= length) & (np.abs(v) < np.maximum(half_w, 0.35))
    return m


@app.function
def hand_offset(t, wiggle, hand):
    """How far a cut drawn by hand strays from straight, at `t` along it.
    Both in fractions of the side, t from the cut's middle. A slight tilt
    and three slow waves, smaller as they get faster; `hand` picks them."""
    r = np.random.default_rng(hand)
    k = np.arange(1, 4)
    freq = k * r.uniform(0.8, 1.4, 3)  # cycles per side
    phase = r.uniform(0, 2 * np.pi, 3)
    t = np.asarray(t, dtype=np.float64)[..., None]
    waves = (wiggle / k * np.sin(2 * np.pi * freq * t + phase)).sum(-1)
    return waves + wiggle * r.uniform(-1, 1) * t[..., 0]


@app.function
def cut(s, mask, arch=None, signal=None):
    """Every channel of the cells under the mask set to zero. With a "memory"
    signal, the living cells within signal.reach of the wound get their
    trigger channel switched on: they are told they were cut."""
    s = s * (~mask)[..., None].astype(np.float32)
    if signal is None or signal.kind == "none":
        return s
    near = mask.astype(np.float32)
    for _ in range(signal.reach):
        near = maxpool3(near)
    edge = (near > 0) & ~mask & (s[..., ALIVE] > arch.alive_threshold)
    s[..., TRIGGER] = np.maximum(s[..., TRIGGER], edge)
    return s


@app.function
def memory_target(before, mask, alive, signal):
    """Where the memory channel should end up after a cut: what it had to
    remember already, and now the wound too (softened by signal.band), only
    where the form is. With signal.seam a large wound (half the form) does
    not turn all gold: only a seam along the edge of what is left."""
    if signal.seam > 0:
        left = (alive > 0.5) & ~mask
        if left.any():
            mask = mask & (distance_transform_edt(~left) <= signal.seam)
    soft = gaussian_filter(mask.astype(np.float32), signal.band)
    if soft.max() > 0:
        soft = soft / soft.max()
    return np.maximum(before, np.clip(soft, 0, 1) * alive).astype(np.float32)


@app.function
def random_wound(size, rng, damage=None):
    """One training wound: a kind drawn from damage.kinds, then its geometry
    (by hand if damage.wiggle)."""
    d = damage or Damage()
    kind = d.kinds[rng.integers(len(d.kinds))]
    if kind in ("crack", "fracture") or (d.wiggle and kind in ("line", "half")):
        return wound(size, kind, rng, d, wiggle=d.wiggle, hand=int(rng.integers(2**31)))
    return wound(size, kind, rng, d)


# --- running a piece ------------------------------------------------------------


@app.function
def run_cuts(w, arch, size, grow, cuts, rest, signal=None, seed=0, channel=(INK, MEMORY)):
    """Grow from the seed for `grow` steps, then one cut after the other:
    `cuts` is a list of wound() keywords, `rest` the steps run after each.
    -> [growth, after cut 1, after cut 2, ...], each (steps + 1, size, size,
    len(channel)); the first state after a cut is the one right after it."""
    rng = np.random.default_rng(seed)
    s = seed_state(size, arch)

    def run(s, n):
        kept = [s[..., list(channel)]]
        for _ in range(n):
            s = step(s, w, arch, rng)
            kept.append(s[..., list(channel)])
        return s, np.stack(kept)

    s, frames = run(s, grow)
    out = [frames]
    for c, n in zip(cuts, rest, strict=True):
        s, frames = run(cut(s, wound(size, **c), arch, signal), n)
        out.append(frames)
    return out


@app.function
def run_script(w, arch, size, script, keep=None, channel=None, signal=None):
    """Grow from the seed, cut once, regrow. -> {step: state} for the steps in
    `keep` (all if None); the cut happens after step script.grow and the state
    right after the cut is kept as step grow + 0.5. With `channel` (one or a
    tuple), only those channels of each kept state (a long run in little
    memory). The cut goes through `signal` (see cut)."""
    rng = np.random.default_rng(script.seed)
    s = seed_state(size, arch)
    frames = {}
    total = script.grow + script.regrow

    def want(t):
        return keep is None or t in keep

    def kept(s):
        if channel is None:
            return s
        return (
            s[..., list(channel)].copy() if isinstance(channel, tuple) else s[..., channel].copy()
        )

    if want(0):
        frames[0] = kept(s)
    for t in range(1, total + 1):
        s = step(s, w, arch, rng)
        if want(t):
            frames[t] = kept(s)
        if t == script.grow:
            m = wound(
                size,
                script.cut,
                center=(0.5, 0.5),
                angle=script.angle,
                radius=script.radius,
                width=script.width,
                wiggle=script.wiggle,
                hand=script.seed,
            )
            s = cut(s, m, arch, signal)
            if want(t + 0.5):
                frames[t + 0.5] = kept(s)
    return frames


@app.function
def target_error(s, ink, alive):
    """Mean squared error of ink and alive against the target (the training loss)."""
    return float(((s[..., INK] - ink) ** 2 + (s[..., ALIVE] - alive) ** 2).mean() / 2)


@app.function
def memory_error(s, memory):
    """Mean squared error of the memory channel against where it should be."""
    return float(((s[..., MEMORY] - memory) ** 2).mean())


# --- drawing ---------------------------------------------------------------------


@app.function
def hex_rgb(hexcolor):
    h = hexcolor.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], np.float32)


@app.function
def halftone_coverage(ink, width, height, look=None, time=0.0):
    """Ink grid (h, w) -> ink coverage (height, width) in 0..1, as dots."""
    return halftone_dots(ink, width, height, look, time)[0]


@app.function
def halftone_dots(ink, width, height, look=None, time=0.0, fields=(), view=None):
    """Ink grid (h, w) -> (coverage (height, width) in 0..1, as dots, and the
    grids in `fields` read at every pixel).

    The grid is centred and scaled to cover look.fill of the short side; ink
    is read bicubically at the centre of every dot of a screen turned by
    look.angle, and a dot's radius grows as sqrt(ink), so its area follows
    the tone. Cells never show: the screen does not know the grid. With
    look.wobble every dot drifts a little around its place as `time` (s)
    goes on, each at its own pace: the drawing never stands still.

    A View moves the camera. As view.cells goes to 1 the screen turns
    straight and its pitch becomes the cells': one dot for each cell, with
    that cell's own ink, and one value of each field for each dot."""
    look, view = look or Look(), view or View()
    gh, gw = ink.shape
    z, c = view.zoom, view.cells
    scale = look.fill * min(width, height) / max(gh, gw)  # px per cell, before the zoom
    fx, fy = view.focus or (gw / 2, gh / 2)
    pitch = (look.pitch * width / 1080) ** (1 - c) * scale**c
    dot_max = look.dot_max + (look.cell_dot - look.dot_max) * c
    a = math.radians(look.angle) * (1 - c)
    ca, sa = math.cos(a), math.sin(a)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32) + 0.5
    xc, yc = (xx - view.at[0] * width) / z, (yy - view.at[1] * height) / z
    # screen coordinates, in pitches; every pixel looks at its four nearest dots
    u, v = (ca * xc + sa * yc) / pitch, (-sa * xc + ca * yc) / pitch
    # (32 bits all along: a frame is mostly memory traffic)
    u, v = u.astype(np.float32), v.astype(np.float32)
    fu, fv = np.floor(u), np.floor(v)
    u0, v0 = int(fu.min()), int(fv.min())
    lu, lv = np.mgrid[u0 : int(fu.max()) + 2, v0 : int(fv.max()) + 2]
    # every dot's centre in grid cells: its tone and radius
    gx = fx + (ca * lu - sa * lv) * pitch / scale - 0.5
    gy = fy + (sa * lu + ca * lv) * pitch / scale - 0.5

    def at_dots(grid, order):
        f = map_coordinates(
            grid.astype(np.float32), [gy.ravel(), gx.ravel()], order=order, prefilter=False
        )
        return f.reshape(lu.shape)

    # cubic B-spline without prefilter: smooth, and never overshoots, so empty
    # ground stays empty (the interpolating spline rings over the whole image)
    tone = at_dots(ink, 3)
    if c > 0:
        tone = (1 - c) * tone + c * at_dots(ink, 0)
    tone = np.clip(tone, 0, 1)
    tone = np.where(tone < look.min_ink, 0, tone) ** look.gamma
    # +0.5 px: a full dot reaches past the corners by the antialiasing ramp
    radius = (dot_max * pitch * z + 0.5) * np.sqrt(tone)
    if view.near != 1 or view.far != 1:
        ring = np.maximum(np.abs(lu), np.abs(lv))
        radius = radius * np.where(ring == 0, 1.0, np.where(ring == 1, view.near, view.far))
    if view.window is not None:
        top, bottom, soft = view.window
        y = view.at[1] + (sa * lu + ca * lv) * pitch * z / height
        radius = radius * np.clip(np.minimum(y - top, bottom - y) / soft, 0, 1)
    calm = 1 - c * (1 - look.cell_wobble)
    off_u, off_v = ((calm * o).astype(np.float32) for o in dot_wobble(lu, lv, look, time))
    radius = radius.astype(np.float32)
    du0, dv0 = u - fu, v - fv  # place inside the screen's square, 0..1
    iu, iv = (fu - u0).astype(np.int32), (fv - v0).astype(np.int32)
    px = np.float32(pitch * z)
    cov = np.zeros((height, width), np.float32)
    best = np.zeros((2, height, width), np.int32) if fields and c > 0 else None
    for i in (0, 1):
        for j in (0, 1):
            ku, kv = iu + i, iv + j
            du = (du0 - np.float32(i) - off_u[ku, kv]) * px
            dv = (dv0 - np.float32(j) - off_v[ku, kv]) * px
            r = radius[ku, kv]
            # one pixel of antialiasing, faded in for dots smaller than a pixel
            k = np.clip(r - np.sqrt(du * du + dv * dv) + 0.5, 0, 1) * np.clip(2 * r, 0, 1)
            if best is not None:
                nearer = k > cov
                best[0][nearer], best[1][nearer] = ku[nearer], kv[nearer]
            np.maximum(cov, k, out=cov)
    if not fields:
        return cov, []
    px, py = fx + xc / scale - 0.5, fy + yc / scale - 0.5
    out = []
    for grid in fields:
        f = map_coordinates(grid.astype(np.float32), [py.ravel(), px.ravel()], order=1)
        f = f.reshape(height, width)
        if best is not None:  # one value for the whole dot
            f = (1 - c) * f + c * at_dots(grid, 0)[best[0], best[1]]
        out.append(np.clip(f, 0, 1))
    return cov, out


@app.function
def gold_relief(memory, look=None, sweep=None):
    """The light on a gold seam, 0 (dark) to 1 (bright), per cell: the memory
    as a raised line lit from the upper left. `sweep` (0..1, optional): where
    a band of light is on its way across the grid."""
    look = look or Look()
    gy, gx = np.gradient(gaussian_filter(memory.astype(np.float32), look.relief_blur))
    light = 0.5 + look.relief * (gx + gy) / math.sqrt(2)
    if sweep is not None:
        h, w = memory.shape
        yy, xx = np.mgrid[0:h, 0:w]
        d = (xx / w + yy / h) / 2 - sweep
        light = light + look.glint * np.exp(-((d / look.glint_width) ** 2))
    return np.clip(light, 0, 1).astype(np.float32)


@app.function
def edge_step(f, look=None):
    """Memory -> how much accent: a smoothstep between look.accent_edge, so a
    seam has an edge and not a glow."""
    lo, hi = (look or Look()).accent_edge
    u = np.clip((f - lo) / (hi - lo), 0, 1)
    return u * u * (3 - 2 * u)


@app.function
def dot_wobble(lu, lv, look, time):
    """Offsets (in pitches) of the dots at screen places (lu, lv) at `time`:
    two slow sines each, a pace and phases of its own from a hash of its
    place, so the same dot always moves the same way. With a period, every
    pace is a whole number of cycles in it, so the motion loops."""
    if look.wobble <= 0:
        return np.zeros(lu.shape), np.zeros(lu.shape)

    def h(k):  # a fixed pseudo-random number in [0, 1) per place
        x = np.sin(lu * (12.9898 + k) + lv * (78.233 + 3 * k)) * 43758.5453
        return x - np.floor(x)

    out = []
    for k in (1, 2):
        hz = look.wobble_hz * (0.6 + 0.8 * h(k))
        if look.wobble_period > 0:
            hz = np.maximum(1, np.round(hz * look.wobble_period)) / look.wobble_period
        out.append(look.wobble * np.sin(2 * np.pi * (hz * time + h(k + 2))))
    return out[0], out[1]


@app.function
def paint(coverage, palette, accent=None, light=None):
    """Coverage -> RGB image, ink on the palette's ground. `accent` (0..1 per
    pixel, optional): how far each dot's colour goes to the palette's accent.
    `light` (0..1 per pixel, optional): the accent from its shade to its
    shine, 0.5 being the plain accent (see gold_relief)."""
    bg, fg = hex_rgb(palette["bg"]), hex_rgb(palette["ink"])
    if accent is not None:
        gold = hex_rgb(palette["accent"])
        if light is not None:
            k = 2 * np.asarray(light)[..., None] - 1  # -1 shade, 0 plain, 1 shine
            gold = gold * (1 - 0.4 * np.clip(-k, 0, 1))
            gold = gold + (255 - gold) * 0.7 * np.clip(k, 0, 1)
        fg = fg + (gold - fg) * np.asarray(accent)[..., None]
    rgb = bg + (fg - bg) * coverage[..., None]
    return Image.fromarray(np.round(rgb).astype(np.uint8), "RGB")


@app.function
def accent_of(memory, width, height, look=None):
    """How much each pixel's dot takes the accent colour: the memory grid at
    every pixel, through a smoothstep between look.accent_edge, so a seam
    has an edge and not a glow."""
    return edge_step(grid_field(memory, width, height, look), look)


@app.function
def grid_field(a, width, height, look=None):
    """A grid value (h, w) read at every pixel, placed as halftone_coverage
    places the grid, smoothly (bilinear), clipped to 0..1."""
    look = look or Look()
    gh, gw = a.shape
    scale = look.fill * min(width, height) / max(gh, gw)
    ox, oy = (width - gw * scale) / 2, (height - gh * scale) / 2
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32) + 0.5
    gx, gy = (xx - ox) / scale - 0.5, (yy - oy) / scale - 0.5
    f = map_coordinates(a.astype(np.float32), [gy.ravel(), gx.ravel()], order=1, cval=0.0)
    return np.clip(f.reshape(height, width), 0, 1)


@app.function
def mono_font(px, weight="Regular"):
    return ImageFont.truetype(str(FONTS / f"IBMPlexMono-{weight}.ttf"), max(1, round(px)))


@app.function
def sign(img, palette, look=None, text=SIGNATURE):
    """The signature, small, bottom right, at look.signature_alpha."""
    if not text:
        return img
    look = look or Look()
    w, h = img.size
    font = mono_font(look.signature_size * h)
    bg, fg = hex_rgb(palette["bg"]), hex_rgb(palette["ink"])
    col = tuple(int(c) for c in np.round(bg + (fg - bg) * look.signature_alpha))
    d = ImageDraw.Draw(img)
    m = look.signature_margin * w
    d.text((w - m, h - m), text, font=font, fill=col, anchor="rs")
    return img


@app.function
def halftone(ink, width, height, palette=PAPER, look=None, signature=SIGNATURE, memory=None):
    """Ink grid -> a finished PIL image: dots, ground, signature. With a
    `memory` grid, the dots where it is on turn to the accent colour."""
    look = look or Look()
    gold = None if memory is None else accent_of(memory, width, height, look)
    img = paint(halftone_coverage(ink, width, height, look), palette, gold)
    return sign(img, palette, look, signature)


@app.function
def cell_dots(ink, alive, memory, width, height, palette, dots=None, fill=0.86, view=None):
    """The cells themselves as a picture, (height, width, 3) in 0..255: one
    dot for each living cell, nothing else. Its ink picks size and colour,
    its memory turns it to the accent (see Dots). `view` moves the camera;
    its near / far size the 8 cells around the focus / all the others, its
    window shrinks the dots outside a band of the height."""
    dots, view = dots or Dots(), view or View()
    h, w = ink.shape
    t = np.clip(ink, 0, 1)
    mid = (t - dots.light_to) / (dots.mid_to - dots.light_to)
    deep = (t - dots.mid_to) / (1 - dots.mid_to)
    kind = np.where(t <= dots.light_to, 0, np.where(t <= dots.mid_to, 1, 2))
    r = np.choose(
        kind,
        [
            np.full(t.shape, dots.light),
            dots.mid[0] + (dots.mid[1] - dots.mid[0]) * mid,
            dots.dark[0] + (dots.dark[1] - dots.dark[0]) * deep,
        ],
    )
    if memory is not None:
        gold = memory > dots.gold
        kind, r = np.where(gold, 3, kind), np.where(gold, dots.accent, r)
    r = np.where(alive > dots.alive, r, 0.0)
    cols = np.stack([hex_rgb(palette[k]) for k in ("light", "mid", "dark", "accent")])
    px = fill * min(width, height) / max(h, w) * view.zoom  # a cell's side
    fx, fy = view.focus or (w / 2, h / 2)
    rows, columns = np.mgrid[0:h, 0:w]
    if view.near != 1 or view.far != 1:
        ring = np.maximum(np.abs(rows - math.floor(fy)), np.abs(columns - math.floor(fx)))
        r = r * np.where(ring == 0, 1.0, np.where(ring == 1, view.near, view.far))
    if view.window is not None:
        top, bottom, soft = view.window
        y = view.at[1] + (rows + 0.5 - fy) * px / height
        r = r * np.clip(np.minimum(y - top, bottom - y) / soft, 0, 1)
    x = (np.arange(width) + 0.5 - view.at[0] * width) / px + fx
    y = (np.arange(height) + 0.5 - view.at[1] * height) / px + fy
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    seen = ((i >= 0) & (i < h))[:, None] & ((j >= 0) & (j < w))[None, :]
    at = np.ix_(np.clip(i, 0, h - 1), np.clip(j, 0, w - 1))
    dist = np.hypot((y - i - 0.5)[:, None], (x - j - 0.5)[None, :])
    cov = np.clip((r[at] - dist) * px + 0.5, 0, 1) * (r[at] > 0) * seen
    bg = hex_rgb(palette["bg"])
    return bg + (cols[kind[at]] - bg) * cov[..., None]


@app.function
def cells_sheet(states, labels, tile, cols, palette, dots=None, look=None, signature=SIGNATURE):
    """contact_sheet for cell_dots: `states` are (ink, alive, memory)."""
    look = look or Look()
    sheet = Image.new("RGB", (cols * tile, math.ceil(len(states) / cols) * tile), palette["bg"])
    font, band = mono_font(look.label_size * tile), round(look.label_band * tile)
    draw = ImageDraw.Draw(sheet)
    for k, ((ink, alive, mem), label) in enumerate(zip(states, labels, strict=True)):
        x, y = (k % cols) * tile, (k // cols) * tile
        art = cell_dots(ink, alive, mem, tile, tile - band, palette, dots, fill=1.0)
        sheet.paste(Image.fromarray(np.round(art).astype(np.uint8)), (x, y + band))
        draw.text(
            (x + tile / 2, y + band * 0.75), label, font=font, fill=palette["ink"], anchor="ms"
        )
    return sign(sheet, palette, look, signature)


@app.function
def contact_sheet(
    inks, labels, tile, cols, palette=PAPER, look=None, signature=SIGNATURE, memories=None
):
    """A grid of halftone tiles, each labelled in mono top left. Each tile is a
    small still: the dot pitch scales with the tile, as the detail does.
    `memories` (optional, one per tile): drawn in the accent colour."""
    look = look or Look()
    rows = math.ceil(len(inks) / cols)
    sheet = Image.new("RGB", (cols * tile, rows * tile), palette["bg"])
    font = mono_font(look.label_size * tile)
    bg, fg = hex_rgb(palette["bg"]), hex_rgb(palette["ink"])
    col = tuple(int(c) for c in np.round(bg + (fg - bg) * look.signature_alpha))
    band = round(look.label_band * tile)  # the label's strip on top, art below it
    memories = memories or [None] * len(inks)
    for k, (ink, label, mem) in enumerate(zip(inks, labels, memories, strict=True)):
        x, y = (k % cols) * tile, (k // cols) * tile
        gold = None if mem is None else accent_of(mem, tile, tile - band, look)
        art = paint(halftone_coverage(ink, tile, tile - band, look), palette, gold)
        sheet.paste(art, (x, y + band))
        ImageDraw.Draw(sheet).text(
            (x + tile / 2, y + band * 0.75), label, font=font, fill=col, anchor="ms"
        )
    return sign(sheet, palette, look, signature)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Ki

    A form grows from a single cell and repairs itself when it is cut. Every
    cell of the grid runs the same tiny rule and sees only its neighbours.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Targets

    What the cells should grow: how much ink each cell shows, and which cells
    are alive. Drawn here, larger than the grid and averaged down, so an edge
    can be half a cell.
    """)
    return


@app.cell
def _(mo):
    target_name = mo.ui.dropdown(
        ["disc", "snowflake", "fir", "star", "text:SILENT"], value="snowflake", label="target"
    )
    target_size = mo.ui.slider(24, 128, step=8, value=64, label="grid", show_value=True)
    mo.hstack([target_name, target_size], justify="start")
    return target_name, target_size


@app.cell
def _(mo, target_name, target_size):
    _ink, _alive = make_target(target_name.value, Target(size=target_size.value))
    mo.hstack(
        [
            halftone(_ink, 360, 360, PAPER, signature=None),
            halftone(_alive, 360, 360, PAPER, signature=None),
        ],
        justify="start",
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## The rule

    Each cell looks at its 3x3 neighbourhood through three filters: its own
    value, how it changes left to right, how it changes top to bottom. A small
    network turns those $3C$ numbers into a change of its $C$ numbers, and
    only about half the cells, at random, apply it at each step:

    $$
    s \leftarrow s + m \odot f_\theta\big(s,\ K_x * s,\ K_y * s\big),
    \qquad m \sim \mathrm{Bernoulli}(0.5)
    $$

    A cell is alive while it or a neighbour has its alive channel above 0.1;
    the others are emptied.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Damage

    A wound empties every channel of the cells it covers. Training wounds the
    best states of each batch with a random disc or line, so the rule learns
    that a hole is a place to grow again; a render cuts once, as its script
    says. A half-plane cut takes away half the form.
    """)
    return


@app.cell
def _(mo):
    _ink, _ = make_target("snowflake", Target(size=64))
    _s = np.zeros((64, 64, 2), np.float32)
    _s[..., INK] = _ink
    _cuts = {
        "disc": wound(64, "disc", center=(0.6, 0.4), radius=0.2),
        "line": wound(64, "line", center=(0.5, 0.5), angle=60, width=0.1),
        "half": wound(64, "half", angle=0),
    }
    mo.hstack(
        [
            mo.vstack(
                [mo.md(f"`{_k}`"), halftone(cut(_s, _m)[..., INK], 240, 240, PAPER, signature=None)]
            )
            for _k, _m in _cuts.items()
        ],
        justify="start",
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## The wound signal

    A cut can switch on a channel at the wound's edge: the same rule then
    regrows something else, remembers the wound, or grows more.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Drawing

    A cell's ink becomes a dot: tone from density, never from colour. The
    dots sit on their own screen, turned 45 degrees, and read the ink between
    the cells smoothly, so the grid never shows. A dot's area follows the ink:

    $$ r = r_{\max} \sqrt{\text{ink}} $$
    """)
    return


@app.cell
def _(mo):
    look_pitch = mo.ui.slider(
        4, 24, step=1, value=9, label="dot pitch (px at 1080)", show_value=True
    )
    look_night = mo.ui.switch(label="night")
    mo.hstack([look_pitch, look_night], justify="start")
    return look_night, look_pitch


@app.cell
def _(look_night, look_pitch):
    halftone(
        make_target("fir", Target(size=64))[0],
        540,
        540,
        NIGHT if look_night.value else PAPER,
        Look(pitch=look_pitch.value),
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Play

    A trained rule from `out/runs/`. Grow it, cut it, watch it come back.
    """)
    return


@app.cell
def _(mo):
    _runs = sorted(p.parent.name for p in (OUT / "runs").glob("*/weights.npz"))
    run_pick = mo.ui.dropdown(_runs, value=_runs[0] if _runs else None, label="run")
    cut_kind = mo.ui.dropdown(["half", "disc", "line"], value="half", label="cut")
    cut_angle = mo.ui.slider(0, 345, step=15, value=0, label="angle", show_value=True)
    mo.hstack([run_pick, cut_kind, cut_angle], justify="start")
    return cut_angle, cut_kind, run_pick


@app.cell
def _(cut_angle, cut_kind, mo, run_pick):
    mo.stop(run_pick.value is None, mo.md("No trained run yet: `train.py`."))
    play_w, play_arch, play_meta = load_weights(OUT / "runs" / run_pick.value / "weights.npz")
    play_script = Script(cut=cut_kind.value, angle=cut_angle.value)
    play_frames = run_script(play_w, play_arch, play_meta["target"]["size"], play_script)
    play_steps = sorted(play_frames)
    return play_frames, play_steps


@app.cell
def _(mo, play_steps):
    play_t = mo.ui.slider(
        0, len(play_steps) - 1, value=len(play_steps) - 1, label="step", show_value=True
    )
    play_t
    return (play_t,)


@app.cell
def _(mo, play_frames, play_steps, play_t):
    _t = play_steps[play_t.value]
    mo.vstack([mo.md(f"`t = {_t:g}`"), halftone(play_frames[_t][..., INK], 540, 540, PAPER)])
    return


if __name__ == "__main__":
    app.run()
