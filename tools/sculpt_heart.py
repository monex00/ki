"""The heart target: an anatomical heart of our own, modelled as a signed
distance field, lit from the upper left, with its main coronaries drawn on it.
Writes targets/heart.png (gray: ink, alpha: where cells live).

    uv run python tools/sculpt_heart.py
"""

import itertools
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

TARGETS = Path(__file__).resolve().parent.parent / "targets"
N = 720  # drawn at this size
LINE = 6.0  # contours and thinnest coronaries, px: about one cell of a 128 grid

V = lambda *a: np.array(a, np.float32)


def ell(p, c, r):
    q = (p - V(*c)) / V(*r)
    k = np.sqrt((q * q).sum(-1)) + 1e-6
    return (k - 1) * min(r) * 1.0


def cone(p, a, b, ra, rb):
    a, b = V(*a), V(*b)
    v = b - a
    t = np.clip(((p - a) @ v) / (v @ v), 0, 1)
    return np.sqrt(((p - a - t[..., None] * v) ** 2).sum(-1)) - (ra + (rb - ra) * t)


def tube(p, pts, r):
    r = r if isinstance(r, (list, tuple)) else [r] * len(pts)
    P = [V(*x) for x in pts]
    # a smooth curve through the points
    out = None
    ts = np.linspace(0, len(P) - 1, 11 * (len(P) - 1) + 1)

    def at(t):
        i = min(int(t), len(P) - 2)
        f = t - i
        p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, len(P) - 1)]
        return 0.5 * (
            2 * p1
            + (p2 - p0) * f
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f
            + (3 * p1 - p0 - 3 * p2 + p3) * f**3
        )

    R = np.interp(ts, range(len(r)), r)
    C = [at(t) for t in ts]
    for a, b, ra, rb in zip(C[:-1], C[1:], R[:-1], R[1:]):
        d = cone(p, a, b, ra, rb)
        out = d if out is None else np.minimum(out, d)
    return out


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def rot(yaw, pitch, roll=0):
    cy, sy, cp, sp, cr, sr = (
        *(f(math.radians(a)) for a in (yaw, pitch, roll) for f in (math.cos, math.sin)),
    )
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    X = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Z = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return (Z @ X @ Y).astype(np.float32)


def cutend(d, p, b, u, r):
    u = V(*u)
    u = u / np.linalg.norm(u)
    q = p - V(*b)
    near = np.linalg.norm(q, axis=-1) < 2.2 * r
    d = smax(d, np.where(near, q @ u, -1.0), 0.012)
    return smax(d, -cone(p, V(*b) - 0.12 * u, V(*b) + 0.1 * u, r * 0.66, r * 0.70), 0.012)


def parts(p):
    """[(distance, axis the hatching runs across)]"""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    lv = tube(
        p,
        [
            (0.16, 0.26, -0.06),
            (0.25, 0.04, -0.03),
            (0.28, -0.26, 0.0),
            (0.27, -0.56, 0.03),
            (0.25, -0.80, 0.05),
        ],
        [0.34, 0.42, 0.38, 0.26, 0.13],
    )
    rv = tube(
        p,
        [
            (-0.16, 0.24, 0.08),
            (-0.17, 0.0, 0.12),
            (-0.06, -0.30, 0.14),
            (0.10, -0.58, 0.10),
            (0.20, -0.76, 0.06),
        ],
        [0.33, 0.40, 0.35, 0.22, 0.12],
    )
    body = smin(lv, rv, 0.10)
    lobes = 0.022 * np.sin(17 * y + 5 * x) * np.sin(13 * x - 9 * z) + 0.012 * np.sin(
        31 * y - 11 * x
    )
    ra = (
        smin(
            ell(p, (-0.49, 0.33, 0.06), (0.21, 0.33, 0.25)),
            ell(p, (-0.33, 0.50, 0.26), (0.17, 0.15, 0.13)),
            0.05,
        )
        + lobes
    )
    la = ell(p, (0.55, 0.36, 0.10), (0.17, 0.17, 0.17)) + 1.3 * lobes
    ao = tube(
        p,
        [
            (-0.06, 0.36, 0.18),
            (-0.12, 0.64, 0.18),
            (-0.02, 0.86, 0.10),
            (0.20, 0.90, -0.04),
            (0.38, 0.74, -0.18),
            (0.42, 0.48, -0.26),
        ],
        [0.19, 0.19, 0.185, 0.17, 0.15, 0.14],
    )
    br = []
    for a, b, r in (
        ((-0.10, 0.88, 0.10), (-0.24, 1.14, 0.16), 0.078),
        ((0.07, 0.96, 0.04), (0.09, 1.22, 0.10), 0.062),
        ((0.22, 0.92, -0.02), (0.36, 1.15, 0.04), 0.066),
    ):
        u = np.array(b) - np.array(a)
        br.append((cutend(cone(p, a, b, r, r * 0.95), p, b, u, r), u))
    pt = tube(
        p,
        [
            (0.05, 0.26, 0.38),
            (0.14, 0.50, 0.36),
            (0.30, 0.66, 0.22),
            (0.52, 0.74, 0.10),
            (0.74, 0.84, 0.06),
        ],
        [0.18, 0.17, 0.15, 0.125, 0.115],
    )
    pt = cutend(pt, p, (0.72, 0.83, 0.07), (0.9, 0.42, 0.25), 0.115)
    pb = cutend(
        cone(p, (0.44, 0.70, 0.10), (0.78, 0.62, 0.10), 0.10, 0.085),
        p,
        (0.77, 0.62, 0.10),
        (1, -0.2, 0.25),
        0.085,
    )
    sv = cutend(
        tube(p, [(-0.46, 0.46, 0.0), (-0.47, 0.70, 0.0), (-0.44, 0.92, 0.04)], [0.14, 0.125, 0.13]),
        p,
        (-0.44, 0.91, 0.04),
        (0.1, 1, 0.25),
        0.13,
    )
    pv = cutend(
        cone(p, (0.5, 0.3, -0.1), (0.84, 0.26, -0.02), 0.085, 0.08),
        p,
        (0.83, 0.26, -0.02),
        (1, -0.1, 0.3),
        0.08,
    )
    iv = smax(cone(p, (-0.46, -0.0, -0.1), (-0.44, -0.45, -0.1), 0.13, 0.12), -(y + 0.42), 0.012)
    up = np.array([0.12, 1, 0.0])
    return [
        (body, np.array([0.30, 0.95, 0.25])),
        (ra, np.array([0.8, 0.5, 0.1])),
        (la, np.array([0.6, -0.6, 0.3])),
        (ao, None),
        (pt, np.array([0.55, 0.80, -0.2])),
        (pb, np.array([1, -0.2, 0.2])),
        (sv, up),
        (pv, np.array([1, -0.1, 0.2])),
        (iv, up),
    ] + br


def field(p):
    return np.minimum.reduce([d for d, _ in parts(p)])


CEN, HALF, R = V(0.08, 0.14, 0), 1.16, rot(-4, 12)


def band(a):
    n, r0, r1 = a
    yy, xx = np.mgrid[r0:r1, 0:n]
    x = ((xx + 0.5) / n * 2 - 1) * HALF
    y = -((yy + 0.5) / n * 2 - 1) * HALF
    o = np.stack([x, y, np.full_like(x, 1.5)], -1).astype(np.float32).reshape(-1, 3)
    F = lambda q: field(q @ R + CEN)
    dz = V(0, 0, -1)
    t = np.zeros(len(o), np.float32)
    live = np.arange(len(o))
    for _ in range(60):
        d = F(o[live] + t[live, None] * dz)
        t[live] += 0.8 * d
        live = live[(d > 0.001) & (t[live] < 2.8)]
        if not len(live):
            break
    hit = t < 2.8
    Q = (o + t[:, None] * dz)[hit]
    e = 0.005
    N = np.stack([F(Q + e * V(*k)) - F(Q - e * V(*k)) for k in np.eye(3)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9
    occ = sum(
        np.clip(h - F(Q + h * N), 0, 1) / h * w
        for h, w in ((0.05, 0.3), (0.12, 0.35), (0.25, 0.35))
    )
    L = V(-0.5, 0.62, 0.60)
    L /= np.linalg.norm(L)
    sh = np.ones(len(Q), np.float32)
    s = np.full(len(Q), 0.03, np.float32)
    for _ in range(12):
        h = F(Q + N * 0.01 + s[:, None] * L)
        sh = np.minimum(sh, np.clip(6 * h / s, 0, 1))
        s += np.clip(h, 0.03, 0.15)
    obj = Q @ R + CEN
    P = parts(obj)
    D = np.stack([d for d, _ in P])
    pid = D.argmin(0)
    ph = np.zeros(len(Q), np.float32)
    for i, (_, ax) in enumerate(P):
        m = pid == i
        if ax is None:  # the arch: rings around its bend
            c = np.arctan2(obj[m, 1] - 0.52, obj[m, 0] - 0.14) * 0.34
            ph[m] = c
        else:
            ph[m] = obj[m] @ (ax / np.linalg.norm(ax))
    out = np.zeros((len(o), 6), np.float32)
    lum = np.clip(
        0.18
        + 0.72 * np.clip(N @ L, 0, 1) * (0.35 + 0.65 * sh)
        + 0.22 * np.clip(N[:, 2], 0, 1) ** 2,
        0,
        1,
    ) * np.clip(1 - 0.9 * occ, 0.12, 1)
    out[hit] = np.stack([lum, ph, pid + 1.0, Q[:, 2], N[:, 2], np.ones(len(Q))], -1)
    return out.reshape(r1 - r0, n, 6)


def geometry(n=N, workers=8):
    """Per pixel: light, hatching place, part, depth, facing, hit."""
    b = np.linspace(0, n, 25).astype(int)
    jobs = [(n, i, j) for i, j in itertools.pairwise(b)]
    with ProcessPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(band, jobs)))


CORONARIES = [  # (points, width at the start, width at the end), px of the 720 drawing
    ([(366, 396), (384, 440), (394, 500), (410, 560), (436, 640)], 15, 7),
    ([(388, 462), (425, 478), (462, 474), (500, 500)], 9, 6),
    ([(398, 520), (352, 540), (312, 538), (268, 566)], 9, 6),
    ([(318, 539), (296, 512), (290, 486)], 7, 6),
    ([(418, 585), (456, 600), (478, 632)], 7, 6),
    ([(222, 388), (206, 440), (214, 492), (204, 530)], 10, 6),
    ([(208, 452), (240, 470), (258, 500)], 7, 6),
]


def coronaries(n=N):
    im = Image.new("L", (n, n))
    d = ImageDraw.Draw(im)
    for pts, w0, w1 in CORONARIES:
        p = np.array(pts, float)
        t = np.linspace(0, len(p) - 1, 240)
        k = np.arange(len(p))
        for u, x, y in zip(
            t / t[-1], np.interp(t, k, p[:, 0]), np.interp(t, k, p[:, 1]), strict=True
        ):
            r = (w0 + (w1 - w0) * u) / 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return np.asarray(im, np.float32) / 255


def heart():
    """(ink, alive), N x N."""
    g = geometry()
    hit, part, depth = g[..., 5], g[..., 2], g[..., 3] * g[..., 5]
    t = np.clip((gaussian_filter(g[..., 0], 1) - 0.16) / 0.62, 0, 1)
    ink = 1 - t * t * (3 - 2 * t)  # open whites, closed blacks
    ink = np.clip(ink + np.clip(0.55 - g[..., 4], 0, 1), 0, 1)
    edge = np.zeros_like(part)  # where a part ends or stands before another
    for ax in (0, 1):
        edge = np.maximum(edge, np.abs(np.roll(part, 1, ax) - part) > 0)
        edge = np.maximum(edge, np.abs(np.roll(depth, 1, ax) - depth) > 0.05)
    line = np.clip(gaussian_filter(edge, LINE / 2.5) * LINE, 0, 1) * 0.9
    ink = np.maximum.reduce([gaussian_filter(ink, 1.5), line, coronaries() * (part == 1)])
    return ink * hit, hit


if __name__ == "__main__":
    ink, alive = heart()
    y, x = np.nonzero(alive > 0.5)
    m = (slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1))
    gray = Image.fromarray(np.uint8(255 * (1 - ink[m])))
    TARGETS.mkdir(exist_ok=True)
    Image.merge("LA", (gray, Image.fromarray(np.uint8(255 * alive[m])))).save(TARGETS / "heart.png")
    print(TARGETS / "heart.png", gray.size)
