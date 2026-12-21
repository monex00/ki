"""Stills, contact sheets and reels. Everything about the model and the look
comes from ki.py; frames are drawn from the numpy rule on the weights a
training run exported.

    uv run python render.py <piece> --format still --draft   # the grown form, 1080
    uv run python render.py <piece> --format sheet --draft   # grow, cut, regrow, 3x3
    uv run python render.py <reel> --format reel --draft     # a [[reel]] of pieces.toml

Every output gets a .json next to it with the resolved params and the
numbers (error against the target per step, cells alive).
"""

import argparse
import json
import math
import subprocess
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import partial

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from ki import (
    ALIVE,
    FONTS,
    INK,
    MEMORY,
    OUT,
    PALETTES,
    PIECES,
    SIGNATURE,
    Dots,
    Look,
    View,
    cell_dots,
    cells_sheet,
    contact_sheet,
    cut_path,
    edge_step,
    gold_relief,
    halftone,
    halftone_coverage,
    halftone_dots,
    hand_offset,
    hex_rgb,
    load_pieces,
    load_weights,
    make_target,
    mono_font,
    paint,
    piece_params,
    piece_signal,
    pull_apart,
    resolve,
    run_cuts,
    run_script,
    sign,
    target_error,
    wound,
)

FORMATS = ("still", "sheet", "reel")
SIZES = {"still": 2160, "still-draft": 1080, "sheet": 2160, "sheet-draft": 1080}


def sheet_steps(script):
    """Nine moments: the seed, four of growth, the cut, three of regrowth."""
    g, r = script.grow, script.regrow
    grow = [0, g // 8, g // 4, g // 2, g]
    return grow + [g + 0.5, g + max(1, r // 8), g + r // 3, g + r]


def label(t, script):
    if t == script.grow + 0.5:
        return f"cut ({script.cut})"
    return f"t = {t:g}" if t <= script.grow else f"t = {script.grow} + {t - script.grow:g}"


# ---------------------------------------------------------------- the reel


@dataclass(frozen=True)
class Frame:
    """What every 9:16 reel shares: the size, the texts around the picture
    inside the part of the screen Instagram leaves free (a line above, the
    rule under it, a credit line), the dots' motion, the encoding. Times in
    seconds, sizes in fractions."""

    width: int = 2160
    height: int = 3840
    fps: int = 30
    # the frame
    title_at: float = 0.155  # title baseline, fraction of the height from the top
    formula_at: float = 0.80  # the rule's baseline
    credit_at: float = 0.87  # credit baseline
    gap: float = 0.03  # between the texts and the picture, fraction of the height
    picture: float = 0.86  # the grid's side, fraction of the width (the band caps it)
    title_size: float = 0.041  # Instrument Serif italic, fraction of the width
    formula_size: float = 0.034
    credit_size: float = 0.0185  # IBM Plex Mono
    credit_alpha: float = 0.65
    credit: str = "one rule in every cell, from one seed"
    wobble: float = 0.12  # the dots drift around their place, in pitches: never still
    wobble_hz: float = 0.4
    # encoding (reel playbook)
    crf: int = 14
    preset: str = "slow"


@dataclass(frozen=True)
class Reel(Frame):
    """Acts (one piece each: seed, grow, cut, regrow) joined by a circle that
    opens on the next act, and closes back on the first, so the reel loops.
    The form is drawn smaller, as in unbroken-line's reels."""

    # an act
    seed_hold: float = 0.6  # the seed alone, after the circle
    grow: float = 4.0
    grown_hold: float = 0.6
    sweep: float = 0.5  # the cutting line crosses the form
    regrow: float = 3.5
    regrown_hold: float = 1.0
    circle: float = 1.1  # between two acts
    ease: float = 2.0  # NCA step = n * u**ease: slow at first, when the form changes most
    seed_sigma: float = 0.8  # the drawn seed, in cells (the seed's ink is 0: it is drawn)
    seed_fade: float = 1.2  # seconds into the growth until the drawn seed is gone
    line_width: float = 0.005  # the cutting line, fraction of the width
    line_over: float = 0.04  # the line runs past the grid, fraction of its side
    line_taper: float = 0.35  # the stroke's width at its ends, fraction of its middle
    drift: float = 0.8  # the cut half moves away and fades, while the rest regrows
    drift_by: float = 0.12  # how far it moves, fraction of the grid's side


def ease_inout(u):
    """Symmetric ease, close to cubic-bezier(0.45, 0, 0.55, 1)."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (6 * u - 15) + 10)


def reel_beats(reel):
    """The beats of one act, in order, with their lengths."""
    return [
        ("seed", reel.seed_hold),
        ("grow", reel.grow),
        ("grown", reel.grown_hold),
        ("sweep", reel.sweep),
        ("regrow", reel.regrow),
        ("regrown", reel.regrown_hold),
    ]


def reel_timeline(reel, n_acts):
    """[(kind, act, start, length)]: every act, then a circle to the next act
    (the last one closes back on the first act)."""
    out, t = [], 0.0
    act_len = sum(d for _, d in reel_beats(reel))
    for i in range(n_acts):
        out.append(("act", i, t, act_len))
        t += act_len
        out.append(("open" if i + 1 < n_acts else "close", i, t, reel.circle))
        t += reel.circle
    return out


def reel_frames(reel, n_acts):
    return round(reel_timeline(reel, n_acts)[-1][2] * reel.fps + reel.circle * reel.fps)


def frame_box(reel):
    """The picture band (top, height) in px, and the grid's side in px."""
    W, H = reel.width, reel.height
    top = round((reel.title_at + reel.gap) * H)
    bottom = round((reel.formula_at - reel.gap) * H - reel.formula_size * W)
    band = bottom - top
    side = min(reel.picture * W, band)
    return top, band, side


def serif_font(px, italic=True):
    name = "InstrumentSerif-Italic.ttf" if italic else "InstrumentSerif-Regular.ttf"
    return ImageFont.truetype(str(FONTS / name), max(1, round(px)))


def formula_segments(px):
    """s <- s + m . f(s, dx s, dy s): Instrument Serif italic, with the arrow
    and the partial sign from IBM Plex Mono (the serif has neither)."""
    it, sub = serif_font(px), serif_font(0.62 * px)
    arrow, partial = mono_font(1.15 * px), mono_font(0.9 * px)
    low = 0.22 * px
    return [
        ("s ", it, 0), ("\u2190", arrow, 0), (" s + m \u00b7 f(s, ", it, 0),
        ("\u2202", partial, 0), ("x", sub, low), ("s, ", it, 0),
        ("\u2202", partial, 0), ("y", sub, low), ("s)", it, 0),
    ]  # fmt: skip


def text_layer(reel, title, palette):
    """The act's frame without the form: ground, title, rule, credit."""
    W, H = reel.width, reel.height
    img = Image.new("RGB", (W, H), palette["bg"])
    d = ImageDraw.Draw(img)
    ink = palette["ink"]
    d.text((W / 2, reel.title_at * H), title, font=serif_font(reel.title_size * W),
           fill=ink, anchor="ms", align="center")  # fmt: skip
    segs = formula_segments(reel.formula_size * W)
    x = (W - sum(f.getlength(t) for t, f, _ in segs)) / 2
    for t, f, dy in segs:
        d.text((x, reel.formula_at * H + dy), t, font=f, fill=ink, anchor="ls")
        x += f.getlength(t)
    bg, fg = hex_rgb(palette["bg"]), hex_rgb(palette["ink"])
    col = tuple(int(c) for c in np.round(bg + (fg - bg) * reel.credit_alpha))
    d.text((W / 2, reel.credit_at * H), f"{reel.credit}  \u00b7  {SIGNATURE}",
           font=mono_font(reel.credit_size * W), fill=col, anchor="ms")  # fmt: skip
    return np.asarray(img).copy()


class Act:
    """One piece in the reel: its inks along the script, drawn in the band.
    The dots never stand still: every frame is drawn at its time in the reel,
    and the dots' wobble loops over `period` seconds, the reel's length."""

    def __init__(self, reel, w, arch, size, script, palette, title, look, period):
        self.reel, self.script, self.palette, self.size = reel, script, palette, size
        top, band, side = frame_box(reel)
        self.top, self.band, self.side = top, band, side
        self.look = replace(
            look,
            fill=side / min(reel.width, band),
            wobble=reel.wobble,
            wobble_hz=reel.wobble_hz,
            wobble_period=period,
        )
        frames = run_script(w, arch, size, script, channel=INK)
        g, r = script.grow, script.regrow
        self.pre = np.stack([frames[t] for t in range(g + 1)])
        self.post = np.stack([frames[g + 0.5]] + [frames[g + k] for k in range(1, r + 1)])
        removed = wound(size, script.cut, center=(0.5, 0.5), angle=script.angle,
                        radius=script.radius, width=script.width,
                        wiggle=script.wiggle, hand=script.seed)  # fmt: skip
        self.removed = self.pre[g] * removed  # the ink the cut takes away
        yy, xx = np.mgrid[0:size, 0:size]
        c = size // 2
        self.seed_ink = np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2 * reel.seed_sigma**2))
        self.ground = text_layer(reel, title, palette)
        a = math.radians(script.angle)
        normal = np.array([math.cos(a), -math.sin(a)])  # x, y down: where the cut half goes
        along = np.array([math.sin(a), math.cos(a)])  # the cutting line
        self.normal = normal
        x, y = np.mgrid[0:band, 0 : reel.width].astype(np.float32)[::-1] + 0.5
        x, y = x - reel.width / 2, y - band / 2  # from the grid's centre
        self.at = x * along[0] + y * along[1]  # px along the cut
        self.off = x * normal[0] + y * normal[1]  # px across it

    def coverage(self, ink, t):
        return halftone_coverage(ink, self.reel.width, self.band, self.look, time=t)

    def ink_at(self, inks, x):
        """Ink at a fractional step: the two nearest steps, blended."""
        i = min(int(x), len(inks) - 1)
        j = min(i + 1, len(inks) - 1)
        f = x - int(x)
        return (1 - f) * inks[i] + f * inks[j]

    def line(self, progress, thick):
        """The cutting line on the path of the cut (by hand when the script
        says so), drawn from one end up to `progress`, thinner at its ends
        like a stroke, at `thick` of its width (it goes by thinning, never
        see-through), as coverage."""
        if progress <= 0 or thick <= 0:
            return 0.0
        reel, sc, side = self.reel, self.script, self.side
        half = side / 2 * (1 + reel.line_over)
        path = hand_offset(self.at / side, sc.wiggle, sc.seed) * side
        eps = 1e-3
        slope = (
            hand_offset(self.at / side + eps, sc.wiggle, sc.seed)
            - hand_offset(self.at / side - eps, sc.wiggle, sc.seed)
        ) / (2 * eps)
        dist = np.abs(self.off - path) / np.sqrt(1 + slope * slope)
        q = (self.at + half) / (2 * half)  # 0 at the start of the stroke, 1 at its end
        tip = 2 * half * progress  # how far the stroke has come, px
        inside = np.clip(np.minimum(self.at + half, tip - (self.at + half)) + 0.5, 0, 1)
        taper = np.sqrt(np.clip(np.sin(np.pi * np.clip(q, 0, 1)), 0, 1))
        hw = reel.line_width * reel.width / 2 * (reel.line_taper + (1 - reel.line_taper) * taper)
        hw = thick * hw
        # thinner than a pixel: the antialiasing ramp fades it in, as the dots
        return inside * np.clip(hw - dist + 0.5, 0, 1) * np.clip(2 * hw, 0, 1)

    def drifted(self, u, t):
        """The cut half, moved away along the normal; it fades as its dots
        shrink (solid ink, never see-through)."""
        if u >= 1:
            return 0.0
        off = self.reel.drift_by * self.side * u * u
        cov = self.coverage(self.removed * (1 - float(ease_inout(u))), t)
        return ndimage.shift(cov, (off * self.normal[1], off * self.normal[0]), order=1)

    def frame(self, beat, tb, t):
        """The act's frame, `tb` seconds into `beat`, `t` seconds into the reel."""
        reel, g, r = self.reel, self.script.grow, self.script.regrow
        dur = dict(reel_beats(reel))
        u = tb / dur[beat] if dur[beat] else 1.0
        cov, line = 0.0, 0.0
        if beat == "seed":
            ink = np.maximum(self.pre[0], self.seed_ink)
        elif beat == "grow":
            fade = max(0.0, 1 - tb / reel.seed_fade)
            ink = np.maximum(self.ink_at(self.pre, g * u**reel.ease), fade * self.seed_ink)
        elif beat in ("grown", "sweep"):
            ink = self.pre[g]
            if beat == "sweep":
                line = self.line(float(ease_inout(u)), 1.0)
        else:
            x = r * u**reel.ease if beat == "regrow" else r
            ink = self.ink_at(self.post, x)
            if beat == "regrow" and tb < reel.drift:
                d = tb / reel.drift
                cov = self.drifted(d, t)
                line = self.line(1.0, 1 - float(ease_inout(d)))
        cov = np.maximum(self.coverage(ink, t), cov)
        if np.any(line):
            # the line is ink on the ground and a slit of ground across the form
            cov = cov * (1 - line) + (1 - self.coverage(self.pre[g], t)) * line
        out = self.ground.copy()
        bg, fg = hex_rgb(self.palette["bg"]), hex_rgb(self.palette["ink"])
        band = bg + (fg - bg) * np.asarray(cov)[..., None]
        out[self.top : self.top + self.band] = np.round(band).astype(np.uint8)
        return out

    def first(self, t):
        return self.frame("seed", 0.0, t)

    def last(self, t):
        return self.frame("regrown", self.reel.regrown_hold, t)


def circle_mix(reel, outer, inner, radius, center):
    """`inner` inside a circle, `outer` around it, with a 1 px soft edge."""
    yy, xx = np.ogrid[0 : reel.height, 0 : reel.width]
    d = np.sqrt((xx + 0.5 - center[0]) ** 2 + (yy + 0.5 - center[1]) ** 2)
    m = np.clip(radius - d + 0.5, 0, 1)[..., None]
    return np.round(outer * (1 - m) + inner * m).astype(np.uint8)


def reel_frame(reel, acts, timeline, k):
    """Frame k of the reel. The frame after the last is the first."""
    n = reel_frames(reel, len(acts))
    t = k / reel.fps
    if k >= n:
        return acts[0].first(t)
    for kind, i, start, length in timeline:
        if t < start + length or (kind, i) == timeline[-1][:2]:
            break
    tb = t - start
    if kind == "act":
        for beat, dur in reel_beats(reel):
            if tb < dur or beat == "regrown":
                return acts[i].frame(beat, min(tb, dur), t)
            tb -= dur
    top, band, _ = frame_box(reel)
    center = (reel.width / 2, top + band / 2)
    far = math.hypot(
        max(center[0], reel.width - center[0]), max(center[1], reel.height - center[1])
    )
    u = float(ease_inout(tb / length))
    last, nxt = acts[i].last(t), acts[(i + 1) % len(acts)].first(t)
    if kind == "open":  # the next act opens from the middle
        return circle_mix(reel, last, nxt, u * far, center)
    return circle_mix(reel, nxt, last, (1 - u) * far, center)  # closes on the first act


def reel_stem(slug, reel, draft, take=None):
    """Where a reel goes, without the suffix."""
    out_dir = OUT / "reel"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / (f"{slug}_draft_{reel.width}" if draft else f"{slug}_{reel.width}")
    # every draft its own file
    return stem if take is None else stem.with_name(f"{stem.name}_v{take}")


def key_frames(images, path, columns=6):
    """Small frames side by side, in order, as one picture."""
    w, h = images[0].size
    sheet = Image.new("RGB", (columns * w, -(-len(images) // columns) * h), "#808080")
    for j, img in enumerate(images):
        sheet.paste(img, ((j % columns) * w, (j // columns) * h))
    sheet.save(path)


def encode(reel, frames, stem, marks):
    """Frames (uint8 arrays, in order) piped to ffmpeg -> stem.mp4, and the
    frames in `marks` as a sheet next to it."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{reel.width}x{reel.height}",
        "-r", str(reel.fps), "-i", "-",
        "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(reel.crf), "-preset", reel.preset,
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", str(stem.with_suffix(".mp4")),
    ]  # fmt: skip
    shots = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for k, f in enumerate(frames):
            ff.stdin.write(f.tobytes())
            if k in marks:
                shots.append(Image.fromarray(f).reduce(4))
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("ffmpeg failed")
    key_frames(shots, f"{stem}_frames.png")


def write_report(slug, reel, stem, n, marks, **more):
    report = {
        "reel": slug,
        "params": asdict(reel),
        **more,
        "frames": n,
        "seconds": n / reel.fps,
        "sheet_frames": sorted(marks),
        "video": str(stem.with_suffix(".mp4")),
    }
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(stem.with_suffix(".mp4"), f"{n} frames, {n / reel.fps:.1f} s")
    return report


def render_reel(slug, entry, pieces, draft, take=None):
    """Every frame of a reel, piped to ffmpeg; params and a sheet of key frames
    next to the mp4."""
    reel = resolve(Reel, entry.get("reel"))
    if draft:
        reel = replace(reel, width=reel.width // 2, height=reel.height // 2)
    acts, used = [], []
    period = reel_frames(reel, len(entry["pieces"])) / reel.fps
    for piece, run in zip(entry["pieces"], entry["runs"], strict=True):
        p = pieces[piece]
        _, _, _, script, look = piece_params(p)
        w, arch, meta = load_weights(OUT / "runs" / run / "weights.npz")
        palette = PALETTES[p.get("palette", "paper")]
        size = meta["target"]["size"]
        acts.append(Act(reel, w, arch, size, script, palette, p["title"], look, period))
        used.append(
            {"piece": piece, "run": run, "script": asdict(script), "palette": p.get("palette")}
        )
    timeline = reel_timeline(reel, len(acts))
    n = reel_frames(reel, len(acts))
    stem = reel_stem(slug, reel, draft, take)
    marks = sheet_times(reel, timeline)
    encode(reel, (reel_frame(reel, acts, timeline, k) for k in range(n)), stem, marks)
    return write_report(slug, reel, stem, n, marks, acts=used)


def sheet_times(reel, timeline):
    """Frames worth a look: the first, every beat's start and middle, the
    circles' middles, the last."""
    ks = {0}
    for kind, _, start, length in timeline:
        if kind == "act":
            t = start
            for _, dur in reel_beats(reel):
                ks |= {round(t * reel.fps), round((t + dur / 2) * reel.fps)}
                t += dur
        else:
            ks |= {round((start + length / 2) * reel.fps)}
    n = reel_frames(reel, sum(k == "act" for k, *_ in timeline))
    ks.add(n - 1)
    return {k for k in ks if 0 <= k < n}


# --------------------------------------------------------------- the story


@dataclass(frozen=True)
class Story(Frame):
    """A reel that tells one piece that remembers its wounds: the whole form,
    cracked and healed a few times, the gold adding up; then the camera goes
    down to the cells, to one cell and its neighbours, to one cell alone; and
    from one cell the form grows again, up to the first frame, so it loops."""

    title_at: float = 0.175
    title_size: float = 0.082
    credit_size: float = 0.021
    grid: float = 1.14  # the grid's side, fraction of the width (the form has margins)
    center: float = 0.47  # the grid's centre, fraction of the height
    window: tuple = (0.27, 0.745, 0.02)  # the dots live here (top, bottom, soft), clear of texts
    captions: dict = field(default_factory=dict)  # beat -> the line above, from that beat on
    # the cells' life
    cuts: tuple = ()  # wound() keywords, one table each
    seed: int = 0
    grow_steps: int = 300
    heal_steps: int = 100
    live_hz: float = 30.0  # steps per second while the camera looks at the cells
    # a crack: it runs across the form, the sides move apart, stay, and close on the healing
    crack: tuple = (0.35, 0.25, 0.25)  # one length per cut, as the next three
    apart: tuple = (0.25, 0.2, 0.2)
    broken: tuple = (0.45, 0.15, 0.15)
    heal: tuple = (2.2, 1.4, 1.4)
    gap: float = 1.4  # how far each side moves, cells
    close: float = 0.45
    front: float = 2.0  # how soft the running end of a crack is, cells
    # the camera
    hold: float = 0.8
    zoom: float = 2.5
    cells: float = 0.3  # a screen full of cells
    thin: float = 0.5  # all go but one cell and its neighbours
    neighbours: float = 1.4
    alone: float = 0.4  # the neighbours go
    one: float = 0.5  # one cell: the seed
    grow: float = 3.8
    out: float = 1.3  # the camera comes back while the form grows
    end: float = 0.5
    shutter: float = 0.5  # while the camera moves, frames are exposed for this part of their time
    exposures: int = 6  # and are the mean of this many drawings (the dots would strobe)
    cell: float = 0.2  # a cell's side when the camera is closest, fraction of the width
    ease: float = 2.0  # step = n * u**ease: slow at first, when most happens
    grow_ease: float = 2.6  # the same for the growth: the camera is back before it fills up
    glint: float = 1.0  # a light passes over the gold when a crack has healed: how long
    begin: str = ""  # the beat the reel opens on ("grow": the seed); it loops, so the order stays
    # a "half" cut: a line runs along its edge (crack), the half moves away and
    # crumbles (apart), the rest waits (broken); the half's cells are drawn
    drift_by: float = 10.0  # how far the half moves, cells
    seam_width: float = 1.5  # the running line: the half's cells this close to the edge


def story_beats(story):
    """[(beat, start, length)], in order."""
    parts = []
    for i in range(len(story.cuts)):
        for name in ("crack", "apart", "broken", "heal"):
            parts.append((f"{name}{i + 1}", getattr(story, name)[i]))
    for name in ("hold", "zoom", "cells", "thin", "neighbours", "alone", "one", "grow", "end"):
        parts.append((name, getattr(story, name)))
    out, t = [], 0.0
    for name, d in parts:
        out.append((name, t, d))
        t += d
    return out


def story_frames(story):
    _, start, length = story_beats(story)[-1]
    return round((start + length) * story.fps)


def story_begin(story):
    """Seconds into the beats where the reel's first frame is: the beat's
    start, on a whole frame."""
    if not story.begin:
        return 0.0
    start = next(start for name, start, _ in story_beats(story) if name == story.begin)
    return round(start * story.fps) / story.fps


def seam_cell(ink, gold, full):
    """The cell (x, y) the camera goes to: on the seam (`gold`), with both
    gold and the form (`full`, all around it) among its neighbours, the
    nearest to the middle of the grid."""
    share = ndimage.uniform_filter(gold.astype(np.float32), 3)
    full = ndimage.minimum_filter(full.astype(np.float32), 3) > 0.5
    ok = gold & full & (share > 0.4) & (share < 0.8)
    ok = ok if ok.any() else gold if gold.any() else ink >= ink.max()
    y, x = np.nonzero(ok)
    c = (np.array(ink.shape) - 1) / 2
    k = np.argmin((y - c[0]) ** 2 + (x - c[1]) ** 2)
    return int(x[k]), int(y[k])


class Tale:
    """A Story on a piece's weights: its states, then any frame of it. A
    state is (ink, alive, memory). With a POP palette the cells themselves are
    drawn (cell_dots, `dots`), otherwise the halftone with a raised seam."""

    def __init__(self, story, w, arch, size, signal, palette, look, dots=None):
        self.story, self.palette, self.size = story, palette, size
        self.pop, self.dots, self.seed_ink = "mid" in palette, dots or Dots(), arch.seed_ink
        self.beats = story_beats(story)
        self.frames = story_frames(story)
        self.begin = story_begin(story)
        at = {name: start for name, start, _ in self.beats}
        self.looking = at["hold"]  # from here the cells live on their own clock
        live = math.ceil((at["one"] + story.one - at["hold"]) * story.live_hz) + 1
        rest = [story.heal_steps] * len(story.cuts)
        rest[-1] += live
        self.cuts = [dict(c) for c in story.cuts]
        kept = (INK, ALIVE, MEMORY)
        runs = run_cuts(w, arch, size, story.grow_steps, self.cuts, rest, signal, story.seed, kept)
        self.growth, self.healing = runs[0], runs[1:]
        # only the band the dots live in is drawn
        self.band = tuple(round(v * story.height) for v in story.window[:2])
        self.look = replace(
            look,
            fill=story.grid * story.width / min(story.width, self.band[1] - self.band[0]),
            wobble=story.wobble,
            wobble_hz=story.wobble_hz,
            wobble_period=self.frames / story.fps,
        )
        self.look_in = look
        self.paths = self.cut_paths()
        ink, alive, mem = np.moveaxis(self.healing[-1][story.heal_steps], -1, 0)
        if self.pop:
            self.cell = seam_cell(ink, mem > self.dots.gold, alive > self.dots.alive)
        else:
            self.cell = seam_cell(ink, edge_step(mem, look) > 0.5, ink > 0.6)
        self.texts = {
            c: text_layer(story, c, palette) for c in {"", *story.captions.values()}
        }  # fmt: skip

    def cut_paths(self):
        """Each cut: (angle, along, run, wound, where it starts and ends on the
        grown form, along `run`)."""
        paths, n = [], self.size
        ink, alive, _ = np.moveaxis(self.growth[-1], -1, 0)
        form = alive > self.dots.alive if self.pop else ink > self.look_in.min_ink
        for c in self.cuts:
            a = math.radians(c["angle"])
            along, run = cut_path(n, c["center"], a, c.get("wiggle", 0.0), c.get("hand", 0))
            run = run if math.cos(a) >= 0 else -run  # a crack runs downwards
            gone = wound(n, **c)
            on = run[gone & form]
            paths.append((a, along, run, gone, on.min(), on.max()))
        return paths

    def beat_at(self, t):
        for name, start, length in self.beats:
            if t < start + length - 1e-9:
                break
        return name, max(t - start, 0.0), length  # a frame on a beat's start: rounding

    def caption(self, t):
        line = ""
        for name, start, _ in self.beats:
            if start <= t + 1e-9:
                line = self.story.captions.get(name, line)
        return line

    @staticmethod
    def between(states, x):
        """The state at a fractional step: the two nearest, blended."""
        i = min(int(x), len(states) - 1)
        j = min(i + 1, len(states) - 1)
        return (1 - (x - int(x))) * states[i] + (x - int(x)) * states[j]

    def grown(self):
        ink, alive, _ = np.moveaxis(self.growth[-1], -1, 0)
        return ink, alive, np.zeros_like(ink)

    def cracked(self, i, done, gap):
        """Before cut i heals: the crack run up to `done` (0..1), the sides
        `gap` cells from their place."""
        a, along, run, gone, first, last = self.paths[i]
        if i == 0:
            state = self.grown()
        else:
            state = np.moveaxis(self.healing[i - 1][self.story.heal_steps], -1, 0)
        soft = self.story.front
        tip = first - soft + (last - first + 2 * soft) * done
        left = 1 - gone * np.clip((tip - run) / soft + 0.5, 0, 1)
        return [pull_apart(g * left, along, a, gap) for g in state]

    def halved(self, i, what, u):
        """Before half cut i heals: the line along its edge running (crack,
        up to u), the half moving away and crumbling (apart, u), gone (broken)."""
        story = self.story
        a, along, run, gone, first, last = self.paths[i]
        state = (
            self.grown() if i == 0 else np.moveaxis(self.healing[i - 1][story.heal_steps], -1, 0)
        )
        if what == "crack":
            line = gone & (along < story.seam_width)
            tip = first - story.front + (last - first + 2 * story.front) * u
            left = 1 - line * np.clip((tip - run) / story.front + 0.5, 0, 1)
            return [g * left for g in state]
        kept = [g * ~gone for g in state]
        if what == "broken" or u >= 1:
            return kept
        d = story.drift_by * float(ease_inout(u))
        crumble = np.random.default_rng(i).random(gone.shape) >= u * u  # one by one, late
        moved = [
            ndimage.shift(g * gone * crumble, (-d * math.sin(a), d * math.cos(a)), order=0)
            for g in state
        ]
        return [k + m for k, m in zip(kept, moved, strict=True)]

    def state(self, name, tb, length, t):
        """(ink, alive, memory) to draw."""
        story = self.story
        u = tb / length if length else 1.0
        if name[-1].isdigit():
            i, what = int(name[-1]) - 1, name[:-1]
            if what != "heal" and self.cuts[i]["kind"] == "half":
                return self.halved(i, what, ease_out(u) if what == "apart" else u)
            if what == "crack":
                return self.cracked(i, u, 0.0)
            if what in ("apart", "broken"):
                return self.cracked(i, 1.0, story.gap * (ease_out(u) if what == "apart" else 1))
            a, along = self.paths[i][:2]
            x = story.heal_steps * u**story.ease
            gap = story.gap * (1 - float(ease_inout(tb / story.close)))
            return [
                pull_apart(g, along, a, gap)
                for g in np.moveaxis(self.between(self.healing[i], x), -1, 0)
            ]
        if name in ("grow", "end"):
            x = story.grow_steps * (u**story.grow_ease if name == "grow" else 1.0)
            ink, alive, _ = np.moveaxis(self.between(self.growth, x), -1, 0)
            if not self.pop:  # the seed has no ink: it is drawn, until its neighbours have some
                c = self.size // 2
                ink[c, c] = max(ink[c, c], 1 - x / story.heal_steps)
            return ink, alive, np.zeros_like(ink)
        x = story.heal_steps + (t - self.looking) * story.live_hz
        ink, alive, mem = np.moveaxis(self.between(self.healing[-1], x), -1, 0)
        if name == "one":  # any cell could be the seed: it becomes one, the gold leaves it
            e = float(ease_inout(u))
            seed = self.seed_ink if self.pop else 1.0
            ink, mem = ink + (seed - ink) * e, mem * (1 - e)
        return ink, alive, mem

    def view(self, name, tb, length):
        story, n = self.story, self.size
        top, bottom = self.band

        def in_band(y):  # fraction of the height -> fraction of the band
            return (y * story.height - top) / (bottom - top)

        y0, y1, soft = story.window
        soft = soft * story.height / (bottom - top)
        wide = View(at=(0.5, in_band(story.center)), window=(in_band(y0), in_band(y1), soft))
        near_zoom = story.cell * n / story.grid
        u = tb / length if length else 1.0
        middle = np.array([n / 2, n / 2])
        if name in ("zoom", "cells", "thin", "neighbours", "alone", "one"):
            to = np.array(self.cell) + 0.5
            e = float(ease_inout(u)) if name == "zoom" else 1.0
        elif name == "grow":
            to = np.array([n // 2, n // 2]) + 0.5
            e = 1 - float(ease_inout(tb / story.out))
        else:
            return wide
        z = near_zoom**e
        # the point we go to crosses the screen evenly, whatever the zoom
        focus = to - (to - middle) * (1 - e) / z
        size = 1 - float(ease_inout(u))
        near = {"alone": size, "one": 0.0, "grow": 1 - e}.get(name, 1.0)
        far = {"thin": size, "neighbours": 0.0, "alone": 0.0, "one": 0.0, "grow": 1 - e}
        return replace(
            wide, zoom=z, focus=tuple(focus), cells=e, near=near, far=far.get(name, 1.0)
        )  # fmt: skip

    def sweep(self, name, tb, length):
        """Where the light over the gold is, or None."""
        story = self.story
        since = None
        if name.startswith("heal"):
            since = tb - (length - story.glint)
        if since is None or since < 0:
            return None
        margin = 3 * self.look.glint_width
        return -margin + (1 + 2 * margin) * since / story.glint

    def picture(self, t):
        """The band the dots live in, `t` seconds into the reel."""
        name, tb, length = self.beat_at(t)
        ink, alive, mem = self.state(name, tb, length, t)
        W, H = self.story.width, self.band[1] - self.band[0]
        view = self.view(name, tb, length)
        if self.pop:
            fill = self.look.fill
            return cell_dots(ink, alive, mem, W, H, self.palette, self.dots, fill, view)
        light = gold_relief(mem, self.look, self.sweep(name, tb, length))
        cov, (m, light) = halftone_dots(ink, W, H, self.look, t, (mem, light), view)
        return np.asarray(paint(cov, self.palette, edge_step(m, self.look), light))

    def frame(self, k):
        """Frame k of the reel. The frame after the last is the first."""
        story = self.story
        t = ((k % self.frames) / story.fps + self.begin) % (self.frames / story.fps)
        name, tb, _ = self.beat_at(t)
        times = [t]
        if name == "zoom" or (name == "grow" and tb < story.out):
            n = story.exposures
            times = [t + story.shutter / story.fps * (j / n) for j in range(n)]
        drawn = np.mean([self.picture(x) for x in times], axis=0)
        out = self.texts[self.caption(t)].copy()
        out[self.band[0] : self.band[1]] = np.round(drawn).astype(np.uint8)
        return out


def ease_out(u):
    return 1 - (1 - np.clip(u, 0.0, 1.0)) ** 3


_tale = None  # each worker's own copy


def _take_tale(tale):
    global _tale
    _tale = tale


def _tale_frame(k, small=1):
    f = _tale.frame(k)
    return f if small == 1 else np.asarray(Image.fromarray(f).reduce(small))


def story_marks(story):
    """Frames worth a look: the first, every beat's middle, the last."""
    n, begin = story_frames(story), story_begin(story)
    times = [t + d / 2 for _, t, d in story_beats(story)]
    grow = next((t, d) for name, t, d in story_beats(story) if name == "grow")
    times += [grow[0] + f * grow[1] for f in (0.15, 0.3, 0.7)]
    ks = {0, n - 1} | {round((t - begin) * story.fps) % n for t in times}
    return {k for k in ks if 0 <= k < n}


def render_story(slug, entry, pieces, draft, take=None, workers=10, stills=False):
    """A [[reel]] with a `story`: as render_reel, its frames drawn by a few
    processes (any frame can be drawn alone). `stills`: only the key frames."""
    story = resolve(Story, entry["story"])
    if draft:
        story = replace(story, width=story.width // 2, height=story.height // 2)
    (piece,), (run,) = entry["pieces"], entry["runs"]
    p = pieces[piece]
    # the piece's look, then the reel's own
    look = resolve(Look, {**asdict(piece_params(p)[-1]), **entry.get("look", {})})
    w, arch, meta = load_weights(OUT / "runs" / run / "weights.npz")
    palette = PALETTES[p.get("palette", "paper")]
    dots = resolve(Dots, {**p.get("dots", {}), **entry.get("dots", {})})
    size = meta["target"]["size"]
    tale = Tale(story, w, arch, size, piece_signal(p), palette, look, dots)
    stem = reel_stem(slug, story, draft, take)
    marks = story_marks(story)
    with ProcessPoolExecutor(workers, initializer=_take_tale, initargs=(tale,)) as pool:
        if stills:
            shots = pool.map(partial(_tale_frame, small=4), sorted(marks))
            key_frames([Image.fromarray(f) for f in shots], f"{stem}_stills.png")
            print(f"{stem}_stills.png", sorted(marks))
            return None
        encode(story, pool.map(_tale_frame, range(tale.frames), chunksize=4), stem, marks)
    used = {"piece": piece, "run": run, "palette": p.get("palette"), "look": asdict(tale.look)}
    used["dots"] = asdict(dots)
    return write_report(slug, story, stem, tale.frames, marks, **used, cell=tale.cell)


def load_reels(path=PIECES):
    """pieces.toml's [[reel]] tables -> {slug: entry}."""
    with open(path, "rb") as f:
        return {r["slug"]: r for r in tomllib.load(f).get("reel", [])}


def main(argv=None):
    pieces, reels = load_pieces(), load_reels()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("piece", choices=sorted(pieces) + sorted(reels))
    ap.add_argument("--format", choices=FORMATS, default="sheet")
    ap.add_argument("--draft", action="store_true", help="draw at 1080, draft file name")
    ap.add_argument(
        "--palette", choices=sorted(PALETTES), default=None, help="default: the piece's"
    )
    ap.add_argument("--run", default=None, help="run folder in out/runs (default piece-cpu)")
    ap.add_argument("--seed", type=int, default=None, help="the cells' random updates")
    ap.add_argument(
        "--cut", choices=("half", "disc", "line"), default=None, help="default: the piece's"
    )
    ap.add_argument("--take", type=int, default=None, help="reel: a version number in the name")
    ap.add_argument("--stills", action="store_true", help="reel with a story: key frames only")
    args = ap.parse_args(argv)
    if (args.format == "reel") != (args.piece in reels):
        ap.error("--format reel takes a reel, the other formats a piece")
    if args.format == "reel":
        if "story" in reels[args.piece]:
            return render_story(
                args.piece, reels[args.piece], pieces, args.draft, args.take, stills=args.stills
            )
        return render_reel(args.piece, reels[args.piece], pieces, args.draft, args.take)

    entry = pieces[args.piece]
    _, tgt_cfg, _, script, look = piece_params(entry)
    if args.seed is not None:
        script = replace(script, seed=args.seed)
    if args.cut is not None:
        script = replace(script, cut=args.cut)
    run = args.run or f"{args.piece}-cpu"
    w, arch, meta = load_weights(OUT / "runs" / run / "weights.npz")
    size = meta["target"]["size"]
    ink_t, alive_t = make_target(entry["target"], resolve(type(tgt_cfg), meta["target"]))
    pal_name = args.palette or entry.get("palette", "paper")
    palette = PALETTES[pal_name]
    dots = resolve(Dots, entry.get("dots"))

    signal = piece_signal(entry)
    remembers = signal.kind == "memory"
    frames = run_script(w, arch, size, script, signal=signal)

    def memory(t):  # the gold, for pieces that remember their wounds
        return frames[t][..., MEMORY] if remembers else None

    def cells(t):
        return frames[t][..., INK], frames[t][..., ALIVE], memory(t)

    errors = {f"{t:g}": target_error(s, ink_t, alive_t) for t, s in frames.items()}
    alive = {f"{t:g}": int((s[..., ALIVE] > arch.alive_threshold).sum()) for t, s in frames.items()}

    px = SIZES[f"{args.format}-draft" if args.draft else args.format]
    tag = f"draft_{px}" if args.draft else f"{px}"
    out_dir = OUT / args.format
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{args.piece}_{run}_{script.cut}_s{script.seed}_{pal_name}_{tag}"
    if args.format == "still":
        # the grown form; a piece that remembers: after the cut, with its scar
        t = script.grow + script.regrow if remembers else script.grow
        if "mid" in palette:
            art = cell_dots(*cells(t), px, px, palette, dots)
            img = sign(Image.fromarray(np.round(art).astype(np.uint8)), palette, look, SIGNATURE)
        else:
            img = halftone(frames[t][..., INK], px, px, palette, look, memory=memory(t))
        shown = [t]
    else:
        shown = sheet_steps(script)
        tile = px // 3
        labels = [label(t, script) for t in shown]
        if "mid" in palette:
            img = cells_sheet([cells(t) for t in shown], labels, tile, 3, palette, dots, look)
        else:
            img = contact_sheet(
                [frames[t][..., INK] for t in shown],
                labels,
                tile,
                3,
                palette,
                look,
                memories=[memory(t) for t in shown],
            )
    img.save(stem.with_suffix(".png"))
    g = script.grow
    report = {
        "piece": args.piece,
        "run": run,
        "palette": pal_name,
        "arch": asdict(arch),
        "script": asdict(script),
        "look": asdict(look),
        "dots": asdict(dots),
        "train": meta.get("train"),
        "iters": meta.get("iters"),
        "shown": [f"{t:g}" for t in shown],
        "error_grown": errors[f"{g}"],
        "error_after_cut": errors[f"{g + 0.5:g}"],
        "error_regrown": errors[f"{g + script.regrow}"],
        "error": errors,
        "alive": alive,
    }
    report["image"] = str(stem.with_suffix(".png"))
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(stem.with_suffix(".png"))
    regrow = [
        errors[f"{g + k}"] for k in (1, 5, 10, 20, 40, 80, script.regrow) if k <= script.regrow
    ]
    print(
        f"error grown {report['error_grown']:.4f}  after cut {report['error_after_cut']:.4f}  "
        f"regrown {report['error_regrown']:.4f}  (regrow +1,+5,+10,+20,+40,+80,end: "
        + " ".join(f"{e:.4f}" for e in regrow)
        + f")  alive {alive[f'{g}']} -> {alive[f'{g + 0.5:g}']} -> {alive[f'{g + script.regrow}']}"
    )
    return report


if __name__ == "__main__":
    main()
