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
    import json
    import math
    import tomllib
    from dataclasses import asdict, dataclass, fields, replace
    from pathlib import Path

    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from scipy.ndimage import map_coordinates

    ROOT = Path(__file__).parent
    PIECES = ROOT / "pieces.toml"
    TARGETS = ROOT / "targets"
    FONTS = ROOT / "fonts"
    OUT = ROOT / "out"

    # Two palettes, strictly MONOCHROME. Tone comes from the density of the
    # dots, never from a colormap. One accent only when it means something
    # (the gold of a wound's memory), set per piece.
    PAPER = {"bg": "#f4f0e8", "ink": "#383b3e"}
    NIGHT = {"bg": "#1d252b", "ink": "#fbfcfc"}
    PALETTES = {"paper": PAPER, "night": NIGHT}
    SIGNATURE = "monex00, 2026"

    # The state of a cell: channel 0 is ink (the tone it shows), channel 1 says
    # it is alive, then the signal channels (Arch.signal of them), then hidden
    # channels only the rule reads.
    INK, ALIVE = 0, 1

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
    seed: int = 0  # the random updates of the cells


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
    drawn = {"disc": draw_disc, "snowflake": draw_snowflake, "fir": draw_fir, "star": draw_star}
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
def wound(size, kind, rng=None, damage=None, *, center=None, angle=None, radius=None, width=None):
    """Boolean (size, size) mask of the cells a cut removes.

    kind "disc": a round hole. "line": a straight cut of some width. "half":
    the half-plane the angle points to (through the centre by default).
    Unset geometry is drawn from `rng` within `damage`'s ranges."""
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
    # signed distance along the direction the angle points to (y up on screen)
    along = (xx - cx) * math.cos(a) - (yy - cy) * math.sin(a)
    if kind == "half":
        return along > 0
    if kind == "line":
        wdt = (width if width is not None else rng.uniform(*d.width)) * size
        return np.abs(along) < wdt / 2
    raise ValueError(f"unknown damage {kind!r}")


@app.function
def cut(s, mask):
    """Every channel of the cells under the mask set to zero."""
    return s * (~mask)[..., None].astype(np.float32)


@app.function
def random_wound(size, rng, damage=None):
    """One training wound: a kind drawn from damage.kinds, then its geometry."""
    d = damage or Damage()
    return wound(size, d.kinds[rng.integers(len(d.kinds))], rng, d)


# --- running a piece ------------------------------------------------------------


@app.function
def run_script(w, arch, size, script, keep=None):
    """Grow from the seed, cut once, regrow. -> {step: state} for the steps in
    `keep` (all if None); the cut happens after step script.grow and the state
    right after the cut is kept as step grow + 0.5."""
    rng = np.random.default_rng(script.seed)
    s = seed_state(size, arch)
    frames = {}
    total = script.grow + script.regrow

    def want(t):
        return keep is None or t in keep

    if want(0):
        frames[0] = s
    for t in range(1, total + 1):
        s = step(s, w, arch, rng)
        if want(t):
            frames[t] = s
        if t == script.grow:
            m = wound(
                size,
                script.cut,
                center=(0.5, 0.5),
                angle=script.angle,
                radius=script.radius,
                width=script.width,
            )
            s = cut(s, m)
            if want(t + 0.5):
                frames[t + 0.5] = s
    return frames


@app.function
def target_error(s, ink, alive):
    """Mean squared error of ink and alive against the target (the training loss)."""
    return float(((s[..., INK] - ink) ** 2 + (s[..., ALIVE] - alive) ** 2).mean() / 2)


# --- drawing ---------------------------------------------------------------------


@app.function
def hex_rgb(hexcolor):
    h = hexcolor.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], np.float32)


@app.function
def halftone_coverage(ink, width, height, look=None):
    """Ink grid (h, w) -> ink coverage (height, width) in 0..1, as dots.

    The grid is centred and scaled to cover look.fill of the short side; ink
    is read bicubically at the centre of every dot of a screen turned by
    look.angle, and a dot's radius grows as sqrt(ink), so its area follows
    the tone. Cells never show: the screen does not know the grid."""
    look = look or Look()
    gh, gw = ink.shape
    pitch = look.pitch * width / 1080
    scale = look.fill * min(width, height) / max(gh, gw)  # px per cell
    ox, oy = (width - gw * scale) / 2, (height - gh * scale) / 2
    a = math.radians(look.angle)
    ca, sa = math.cos(a), math.sin(a)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32) + 0.5
    xc, yc = xx - width / 2, yy - height / 2
    # screen coordinates, in pitches; the nearest dot is the rounded one
    u, v = (ca * xc + sa * yc) / pitch, (-sa * xc + ca * yc) / pitch
    iu, iv = np.round(u), np.round(v)
    du, dv = (u - iu) * pitch, (v - iv) * pitch
    dist = np.sqrt(du * du + dv * dv)
    # the dot's centre in image px, then in grid cells
    dx, dy = (ca * iu - sa * iv) * pitch + width / 2, (sa * iu + ca * iv) * pitch + height / 2
    gx, gy = (dx - ox) / scale - 0.5, (dy - oy) / scale - 0.5
    # cubic B-spline without prefilter: smooth, and never overshoots, so empty
    # ground stays empty (the interpolating spline rings over the whole image)
    tone = map_coordinates(
        ink.astype(np.float32), [gy.ravel(), gx.ravel()], order=3, prefilter=False, cval=0.0
    )
    tone = np.clip(tone.reshape(height, width), 0, 1)
    tone = np.where(tone < look.min_ink, 0, tone) ** look.gamma
    # +0.5 px: a full dot reaches past the corners by the antialiasing ramp
    r = (look.dot_max * pitch + 0.5) * np.sqrt(tone)
    # one pixel of antialiasing, faded in for dots smaller than a pixel
    return np.clip(r - dist + 0.5, 0, 1) * np.clip(2 * r, 0, 1)


@app.function
def paint(coverage, palette):
    """Coverage -> RGB image, ink on the palette's ground."""
    bg, fg = hex_rgb(palette["bg"]), hex_rgb(palette["ink"])
    rgb = bg + (fg - bg) * coverage[..., None]
    return Image.fromarray(np.round(rgb).astype(np.uint8), "RGB")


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
def halftone(ink, width, height, palette=PAPER, look=None, signature=SIGNATURE):
    """Ink grid -> a finished PIL image: dots, ground, signature."""
    look = look or Look()
    img = paint(halftone_coverage(ink, width, height, look), palette)
    return sign(img, palette, look, signature)


@app.function
def contact_sheet(inks, labels, tile, cols, palette=PAPER, look=None, signature=SIGNATURE):
    """A grid of halftone tiles, each labelled in mono top left. Each tile is a
    small still: the dot pitch scales with the tile, as the detail does."""
    look = look or Look()
    rows = math.ceil(len(inks) / cols)
    sheet = Image.new("RGB", (cols * tile, rows * tile), palette["bg"])
    font = mono_font(look.label_size * tile)
    bg, fg = hex_rgb(palette["bg"]), hex_rgb(palette["ink"])
    col = tuple(int(c) for c in np.round(bg + (fg - bg) * look.signature_alpha))
    band = round(look.label_band * tile)  # the label's strip on top, art below it
    for k, (ink, label) in enumerate(zip(inks, labels, strict=True)):
        x, y = (k % cols) * tile, (k // cols) * tile
        sheet.paste(paint(halftone_coverage(ink, tile, tile - band, look), palette), (x, y + band))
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
