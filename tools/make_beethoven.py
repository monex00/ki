"""The Beethoven targets: his face, and a skull laid on it, on the same canvas,
so that one grid holds both (eyes on the orbits, chin on the chin).

Sources (public domain, see docs/REFERENCES.md), downloaded by hand:
- Antoon Derkinderen, Portret van Ludwig van Beethoven, lithograph, 1902,
  Rijksmuseum RP-P-1944-2790 (CC0): beethoven_derkinderen_1902.jpg
- Carl Ernest Bock, Handbuch der Anatomie des Menschen, Leipzig 1841, plate 1,
  fig. 1: skull_bock_1841.jpg

Writes targets/beethoven.png and targets/beethoven_skull.png (gray: ink,
alpha: where cells live).

    uv run python tools/make_beethoven.py <folder with the two sources>
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

TARGETS = Path(__file__).resolve().parent.parent / "targets"
N = 800  # the canvas, px
# the portrait: the square around the head, in the 680 px wide preview
HEAD = (120, 170, 620, 670)
PREVIEW = 680
CHIN_CUT = 700  # below this row (canvas px) the bust ends: collar and coat go
FRAME_CUT = 740  # right of this column: the print's frame line
# the skull, fig. 1 of the plate, and its size on the grid used to read it
SKULL = (95, 5, 280, 235)
LABEL = 14  # rows of the skull crop above this hold the "Fig. 1" label: paper
SKULL_GRID = (740, 920)
# landmarks: eyes and chin, face (canvas px) <- skull (skull grid px)
FACE_PTS = [(232, 400), (405, 400), (330, 680)]
SKULL_PTS = [(240, 390), (480, 385), (365, 840)]
SMOOTH = 4.0  # px: the hatching becomes tone
INK_RANGE = {"face": (0.0, 0.66), "skull": (-0.06, 0.82)}  # darkness -> ink: skin and bone light
GAMMA = {"face": 1.6, "skull": 1.0}  # ink ** gamma: above 1, more light dots
ALIVE = {"face": 0.12, "skull": 0.05}  # smoothed darkness above this: the form


def darkness(rgb, paper):
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    p = float(np.array(paper, np.float32) @ np.array([0.299, 0.587, 0.114], np.float32))
    return np.clip((p - lum) / p, 0, 1)


def form(dark, threshold, sigma):
    """The largest blob darker than the paper, holes filled."""
    m = ndimage.gaussian_filter(dark, sigma) > threshold
    m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=3))
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return lab == 1 + int(np.argmax(sizes))


def tone(dark, kind):
    lo, hi = INK_RANGE[kind]
    return np.clip((ndimage.gaussian_filter(dark, SMOOTH) - lo) / (hi - lo), 0, 1) ** GAMMA[kind]


def affine(src, dst):
    """The 2x3 map taking the three src points onto the three dst points."""
    a = np.array([[x, y, 1] for x, y in src], np.float64)
    return np.linalg.solve(a, np.array(dst, np.float64)).T


def save(ink, alive, name):
    rgba = np.zeros((N, N, 4), np.uint8)
    rgba[..., :3] = np.round(255 * (1 - ink * alive))[..., None]
    rgba[..., 3] = np.round(255 * alive)
    Image.fromarray(rgba, "RGBA").save(TARGETS / name)
    print(TARGETS / name, f"alive {alive.mean():.3f}")


def main(folder):
    folder = Path(folder)
    b = Image.open(folder / "beethoven_derkinderen_1902.jpg").convert("RGB")
    f = b.width / PREVIEW
    head = b.crop(tuple(round(v * f) for v in HEAD)).resize((N, N), Image.Resampling.LANCZOS)
    head = np.asarray(head, np.float32)
    paper = head[20:60, 20:60].reshape(-1, 3).mean(0)
    dark = darkness(head, paper)
    alive = form(dark, ALIVE["face"], 6.0)
    alive[CHIN_CUT:] = False
    alive[:, FRAME_CUT:] = False
    save(
        tone(dark, "face"), ndimage.gaussian_filter(alive.astype(np.float32), 1.0), "beethoven.png"
    )

    k = Image.open(folder / "skull_bock_1841.jpg").convert("RGB")
    plate = np.asarray(k).copy()
    plate[: SKULL[1] + LABEL, SKULL[0] : SKULL[2]] = plate[:3, :40].reshape(-1, 3).mean(0)
    k = Image.fromarray(plate).crop(SKULL)
    k = k.resize(SKULL_GRID, Image.Resampling.LANCZOS)
    m = affine(FACE_PTS, SKULL_PTS)  # canvas px -> skull px, what PIL wants
    warped = k.transform((N, N), Image.Transform.AFFINE, m.ravel(), Image.Resampling.BICUBIC,
                         fillcolor=tuple(int(v) for v in np.asarray(k)[5:15, 5:30].reshape(-1, 3).mean(0)))  # fmt: skip
    warped = np.asarray(warped, np.float32)
    paper = warped[5:40, 5:40].reshape(-1, 3).mean(0)
    dark = darkness(warped, paper)
    alive = form(dark, ALIVE["skull"], 6.0)
    save(tone(dark, "skull"), ndimage.gaussian_filter(alive.astype(np.float32), 1.0),
         "beethoven_skull.png")  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1])
