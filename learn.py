"""How the rule was learned: grow, measure, correct, a few thousand times.

    uv run --group train python learn.py heart              # about 10 minutes on a good GPU
    uv run --group train python learn.py heart --steps 50   # just to see it move

The result, out/<name>/rule.npz, holds the three tables the notebook reads (w1,
b1, w2). The figure's body, where cells should be alive, comes from
public/<name>.npz. NCA is the torch twin of `step` in ki.py; the tests hold
the two together.
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ki import ALIVE, SOBEL_X, SOBEL_Y, X, Y, load_figure, seed_state

ROOT = Path(__file__).parent


@dataclass(frozen=True)
class Train:
    steps: int = 5000  # corrections
    batch: int = 12  # figures grown at once
    pool: int = 512  # earlier results to start from
    live: tuple = (64, 97)  # steps the cells live before being measured
    lr: float = 1e-3
    drops: tuple = (0.6, 0.85)  # when the learning rate falls, by...
    drop: float = 0.3
    wounded: int = 3  # figures cut in each batch, the best ones...
    wounds_from: float = 0.15  # ...after this part of the training
    channels: int = 24
    hidden: int = 192
    place: float = 2.0  # weight of being in the right place
    agree: float = 4.0  # weight of agreeing with the neighbours
    first: int = 12  # steps a seed must survive
    bound: float = 2.0  # numbers past this are pulled back
    explode: float = 10.0  # a result this wrong is thrown away
    say: int = 250  # corrections between two lines of the log
    seed: int = 0


class NCA(nn.Module):
    """The rule in torch. States are (B, H, W, C)."""

    def __init__(self, w, threshold=0.1):
        super().__init__()
        self.threshold, c = threshold, w["w2"].shape[1]
        for k in ("w1", "b1", "w2"):
            setattr(self, k, nn.Parameter(torch.from_numpy(w[k].copy())))
        for name, k in (("kx", SOBEL_X), ("ky", SOBEL_Y)):
            self.register_buffer(name, torch.from_numpy(k).reshape(1, 1, 3, 3).repeat(c, 1, 1, 1))

    def alive(self, s):
        a = F.max_pool2d(s[..., ALIVE].unsqueeze(1), 3, stride=1, padding=1)[:, 0]
        return a > self.threshold

    def update(self, s, toss):
        x = s.permute(0, 3, 1, 2)
        gx, gy = (F.conv2d(x, k, padding=1, groups=x.shape[1]) for k in (self.kx, self.ky))
        z = torch.cat([x, gx, gy], 1).permute(0, 2, 3, 1)
        return s + (torch.relu(z @ self.w1 + self.b1) @ self.w2) * toss.unsqueeze(-1).to(s.dtype)

    def forward(self, s, toss):
        before = self.alive(s)
        s = self.update(s, toss)
        return s * (before & self.alive(s)).unsqueeze(-1).to(s.dtype)

    def rule(self):
        return {k: getattr(self, k).detach().cpu().numpy() for k in ("w1", "b1", "w2")}


def first_rule(cfg, rng):
    """Random first table, empty last one: at the start nothing changes."""
    b = (3 * cfg.channels) ** -0.5
    return {
        "w1": rng.uniform(-b, b, (3 * cfg.channels, cfg.hidden)).astype(np.float32),
        "b1": rng.uniform(-b, b, cfg.hidden).astype(np.float32),
        "w2": np.zeros((cfg.hidden, cfg.channels), np.float32),
    }


def wounds(n, gen, dev, body):
    """(n, H, W): the cells a wound leaves. Halves at any angle (4 in 10), small
    pieces (4 in 10), figures with a hole (2 in 10)."""
    H, W = body.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=dev) - H / 2, torch.arange(W, device=dev) - W / 2, indexing="ij")
    r = torch.rand(n, 6, generator=gen, device=dev)
    inside = torch.nonzero(body > 0.5).float()
    at = inside[(r[:, 0] * len(inside)).long()] - torch.tensor([H / 2, W / 2], device=dev)
    ang = r[:, 1] * 2 * np.pi
    dx, dy = xx[None] - at[:, 1, None, None], yy[None] - at[:, 0, None, None]
    c, s = torch.cos(ang)[:, None, None], torch.sin(ang)[:, None, None]
    half = (xx[None] * c + yy[None] * s) < ((r[:, 2] - 0.5) * 14)[:, None, None]
    ragged = 6 + 6 * r[:, 3, None, None] + 2.0 * torch.sin(3 * torch.atan2(dy, dx) + ang[:, None, None])
    dist = torch.sqrt(dx**2 + dy**2)
    k = r[:, 5, None, None]
    return torch.where(k < 0.4, half, torch.where(k < 0.8, dist < ragged, dist > 4 + 9 * r[:, 4, None, None]))


def train(name, cfg, dev="cpu", out=None, start=None):
    """Learn to grow the figure `name`; the rule, as numpy tables. `start`: a
    rule to go on from, wounded from the first correction."""
    fig = load_figure(name)
    H, W = fig.grid
    rng, gen = np.random.default_rng(cfg.seed), torch.Generator(device=dev).manual_seed(cfg.seed)
    fresh = first_rule(cfg, rng)
    model = NCA(start or fresh).to(dev)
    body = torch.from_numpy(fig.body.astype(np.float32)).to(dev)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x0 = torch.from_numpy((xx + 0.5 - W / 2) / (H / 2)).to(dev)
    y0 = torch.from_numpy((yy + 0.5 - H / 2) / (H / 2)).to(dev)
    one = torch.from_numpy(seed_state(fig.grid, cfg.channels, fig.seed)[None]).to(dev)
    pool = one.repeat(cfg.pool, 1, 1, 1)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    drops = [int(cfg.steps * d) for d in cfg.drops]
    slow = torch.optim.lr_scheduler.MultiStepLR(opt, drops, cfg.drop)
    # the first steps of a seed only need the cells around it
    r0, q0 = (min(max(v - 18, 0), n - 36) for v, n in zip(fig.seed, (H, W), strict=True))
    area, wounds_from = body.sum(), 0 if start else int(cfg.steps * cfg.wounds_from)

    def toss(s):
        return torch.rand(s.shape[:3], generator=gen, device=dev) < fig.fire

    def errors(s):
        alive = ((s[..., ALIVE] - body) ** 2).mean((1, 2))
        dx, dy = s[..., X] - x0, s[..., Y] - y0
        place = ((dx**2 + dy**2) * body).sum((1, 2)) / area
        agree = 0
        for d in (dx, dy):
            agree = agree + (((d[:, 1:] - d[:, :-1]) ** 2) * body[1:] * body[:-1]).sum((1, 2)) / area
            agree = agree + (((d[:, :, 1:] - d[:, :, :-1]) ** 2) * body[:, 1:] * body[:, :-1]).sum((1, 2)) / area
        return alive, place, agree

    def wrong(s):
        alive, place, agree = errors(s)
        return alive + cfg.place * place + cfg.agree * agree

    t0 = time.time()
    for it in range(1, cfg.steps + 1):
        # start from earlier results; the worst becomes a seed, the best are cut
        idx = torch.from_numpy(rng.choice(cfg.pool, cfg.batch, replace=False)).to(dev)
        s = pool[idx].clone()
        with torch.no_grad():
            order = torch.argsort(wrong(s), descending=True)
        s[order[0]] = one[0]
        if it > wounds_from:
            k = order[-cfg.wounded :]
            s[k] = s[k] * wounds(cfg.wounded, gen, dev, body)[..., None].float()
        for _ in range(int(rng.integers(*cfg.live))):
            s = model(s, toss(s))
        e = wrong(s)
        # a few seeds, through their first steps: how far from being awake
        q, asleep = one.repeat(4, 1, 1, 1)[:, r0 : r0 + 36, q0 : q0 + 36], 0.0
        for _ in range(cfg.first):
            before = model.alive(q)
            q = model.update(q, toss(q))
            top = q[..., ALIVE].masked_fill(~before, 0.0).amax((1, 2))
            asleep = asleep + torch.relu(0.5 - top).mean() / cfg.first
            q = q * (before & model.alive(q)).unsqueeze(-1).float()
        over = (s - s.clamp(-cfg.bound, cfg.bound)).abs().mean()
        loss = e.mean() + asleep + over
        fine = torch.isfinite(e.detach()) & (e.detach() < cfg.explode)
        if bool(fine.all()):
            opt.zero_grad()
            loss.backward()
            size = [p.grad.norm() for p in model.parameters()]
            if all(torch.isfinite(v) for v in size):
                for p, v in zip(model.parameters(), size, strict=True):
                    p.grad /= v + 1e-8
                opt.step()
        slow.step()
        s = s.detach()
        s[~fine] = one[0]
        pool[idx] = s
        if it % cfg.say == 0 or it == cfg.steps:
            off = torch.sqrt(errors(s)[1].median()) * H / 2
            print(f"{it:6d} {time.time() - t0:5.0f}s  loss {loss.item():.5f}  {off:.2f} cells from their place", flush=True)
            if out:
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out / "rule.npz", **model.rule())
                (out / "train.json").write_text(json.dumps(asdict(cfg) | {"figure": name, "done": it}, indent=1))
    return model.rule()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=["heart", "wave"])
    ap.add_argument("--steps", type=int, default=Train.steps)
    ap.add_argument("--seed", type=int, default=Train.seed)
    ap.add_argument("--batch", type=int, default=Train.batch)
    ap.add_argument("--lr", type=float, default=Train.lr)
    ap.add_argument("--start", type=Path, help="a rule.npz to go on from")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = Train(steps=a.steps, seed=a.seed, batch=a.batch, lr=a.lr, say=min(Train.say, max(1, a.steps // 5)))
    start = None
    if a.start:
        with np.load(a.start) as z:
            start = {k: z[k] for k in ("w1", "b1", "w2")}
    train(a.name, cfg, a.device, ROOT / "out" / a.name, start)
