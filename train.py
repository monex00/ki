"""Training, in torch. The architecture and the targets come from ki.py; this
file holds only what needs autograd: the torch twin of the numpy rule (tested
for parity in tests/test_parity.py), the sample pool, damage during training,
the loop, and the .npz export the numpy model reads.

    uv run python train.py <piece> --profile cpu --steps 200   # smoke, CPU
    uv run python train.py <piece> --profile gpu               # molab

Growing NCA (Mordvintsev et al. 2020): grow from the seed for 64-96 random
steps, L2 on ink and alive against the target; a pool of states persists so
the form learns to stay; the best states of each batch are wounded so it
learns to regrow.
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ki import (
    ALIVE,
    INK,
    LAPLACIAN,
    OUT,
    SOBEL_X,
    SOBEL_Y,
    init_weights,
    load_pieces,
    make_target,
    piece_params,
    random_wound,
    resolve,
    save_weights,
    seed_state,
)


@dataclass(frozen=True)
class Train:
    """Every knob of a training run."""

    iters: int = 8000  # optimiser steps
    batch: int = 8  # states per optimiser step
    pool: int = 1024  # states kept between steps (persistence)
    steps: tuple = (64, 96)  # rule steps per optimiser step, uniform in [min, max]
    lr: float = 2e-3
    lr_decay_at: int = 2000  # lr times lr_gamma from this step on
    lr_gamma: float = 0.1
    damage_n: int = 3  # the best states of each batch get a wound
    damage_after: int = 500  # but only from this step on: first learn to grow
    check_seeds: int = 16  # at each save: how many of this many seeds grow (log)
    grad_eps: float = 1e-8  # per-layer gradient normalisation: g / (|g| + eps)
    log_every: int = 50
    save_every: int = 500
    threads: int = 8  # CPU threads (not all cores: long runs at 100% are unkind to the PC)
    device: str = "cpu"
    seed: int = 0


PROFILES = {
    # smoke runs on the laptop CPU: small pool, quick decay
    "cpu": {"iters": 3000, "device": "cpu"},
    # molab, RTX Pro 6000
    "gpu": {"iters": 8000, "pool": 1024, "device": "cuda"},
}


class NCA(nn.Module):
    """The torch twin of ki.step. State (B, H, W, C), channels last as in numpy."""

    def __init__(self, arch, weights):
        super().__init__()
        self.arch = arch
        self.w1 = nn.Parameter(torch.from_numpy(weights["w1"].copy()))
        self.b1 = nn.Parameter(torch.from_numpy(weights["b1"].copy()))
        self.w2 = nn.Parameter(torch.from_numpy(weights["w2"].copy()))
        c = arch.channels

        def bank(k):
            return torch.from_numpy(k).reshape(1, 1, 3, 3).repeat(c, 1, 1, 1)

        self.register_buffer("kx", bank(SOBEL_X))
        self.register_buffer("ky", bank(SOBEL_Y))
        self.register_buffer("kl", bank(LAPLACIAN))

    def correlate(self, x, k):
        """x (B, C, H, W) -> per-channel 3x3 cross-correlation, zero padded."""
        return F.conv2d(x, k, padding=1, groups=self.arch.channels)

    def perceive(self, s):
        x = s.permute(0, 3, 1, 2)
        gx, gy = self.correlate(x, self.kx), self.correlate(x, self.ky)
        if self.arch.perception == "sobel":
            y = torch.cat([x, gx, gy], 1)
        elif self.arch.perception == "isotropic":
            norm = torch.sqrt(gx * gx + gy * gy + self.arch.grad_eps)
            y = torch.cat([x, self.correlate(x, self.kl), norm], 1)
        else:
            raise ValueError(f"unknown perception {self.arch.perception!r}")
        return y.permute(0, 2, 3, 1)

    def alive(self, s):
        a = F.max_pool2d(s[..., ALIVE].unsqueeze(1), 3, stride=1, padding=1)[:, 0]
        return a > self.arch.alive_threshold

    def forward(self, s, mask):
        """One step. mask (B, H, W) bool: the cells that fire."""
        pre = self.alive(s)
        h = torch.relu(self.perceive(s) @ self.w1 + self.b1)
        s = s + (h @ self.w2) * mask.unsqueeze(-1).to(s.dtype)
        life = pre & self.alive(s)
        return s * life.unsqueeze(-1).to(s.dtype)

    def weights(self):
        return {k: getattr(self, k).detach().cpu().numpy() for k in ("w1", "b1", "w2")}


@torch.no_grad()
def seed_check(model, seed, cfg, gen, dev):
    """How many of cfg.check_seeds seeds, grown for the longest training
    run, end with more than a 3x3 patch alive (a seed that dies is the first
    thing to go wrong)."""
    s = torch.from_numpy(seed).to(dev).repeat(cfg.check_seeds, 1, 1, 1)
    for _ in range(cfg.steps[1]):
        s = model(s, torch.rand(s.shape[:3], generator=gen, device=dev) < model.arch.fire_rate)
    return int(((s[..., ALIVE] > model.arch.alive_threshold).sum((1, 2)) > 9).sum())


def train(slug, entry, cfg, run_dir, log=print):
    """Train one piece; write weights.npz, params.json and loss.csv to run_dir."""
    arch, tgt_cfg, damage, _, _ = piece_params(entry)
    ink, alive = make_target(entry["target"], tgt_cfg)
    size = tgt_cfg.size
    dev = torch.device(cfg.device)
    if dev.type == "cpu":
        torch.set_num_threads(cfg.threads)

    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)
    model = NCA(arch, init_weights(arch, rng)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [cfg.lr_decay_at], cfg.lr_gamma)
    target = torch.from_numpy(np.stack([ink, alive], -1)).to(dev)
    seed = seed_state(size, arch)
    pool = np.repeat(seed[None], cfg.pool, 0)

    run_dir.mkdir(parents=True, exist_ok=True)
    params = {
        "piece": slug,
        "entry": entry,
        "arch": asdict(arch),
        "target": asdict(tgt_cfg),
        "damage": asdict(damage),
        "train": asdict(cfg),
    }
    (run_dir / "params.json").write_text(json.dumps(params, indent=2))
    meta = {"piece": slug, "target": asdict(tgt_cfg), "train": asdict(cfg)}
    losses = []
    t0 = time.time()

    def per_sample(x):
        return ((x[..., [INK, ALIVE]] - target) ** 2).mean((1, 2, 3))

    for it in range(1, cfg.iters + 1):
        idx = rng.choice(cfg.pool, cfg.batch, replace=False)
        x = pool[idx].copy()
        with torch.no_grad():
            order = np.argsort(-per_sample(torch.from_numpy(x).to(dev)).cpu().numpy())
        x[order[0]] = seed  # the worst one starts over
        hurt = order[len(order) - cfg.damage_n :] if it > cfg.damage_after else []
        for k in hurt:  # the best ones get hurt
            x[k] *= ~random_wound(size, rng, damage)[..., None]
        s = torch.from_numpy(x).to(dev)
        n = int(rng.integers(cfg.steps[0], cfg.steps[1] + 1))
        for _ in range(n):
            mask = torch.rand(s.shape[:3], generator=gen, device=dev) < arch.fire_rate
            s = model(s, mask)
        loss = per_sample(s).mean()
        opt.zero_grad()
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p.grad /= p.grad.norm() + cfg.grad_eps
        opt.step()
        sched.step()
        pool[idx] = s.detach().cpu().numpy()
        losses.append(loss.item())
        if it % cfg.log_every == 0 or it == cfg.iters:
            recent = float(np.mean(losses[-cfg.log_every :]))
            log(f"{it:6d}  loss {recent:.5f}  {time.time() - t0:7.1f}s")
        if it % cfg.save_every == 0 or it == cfg.iters:
            log(
                f"        seeds that grow: {seed_check(model, seed, cfg, gen, dev)}/{cfg.check_seeds}"
            )
            save_weights(run_dir / "weights.npz", model.weights(), arch, **meta, iters=it)
            (run_dir / "loss.csv").write_text(
                "iter,loss\n" + "".join(f"{i + 1},{v:.6g}\n" for i, v in enumerate(losses))
            )
    return model.weights(), losses


def main(argv=None):
    pieces = load_pieces()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("piece", choices=sorted(pieces))
    ap.add_argument("--profile", choices=sorted(PROFILES), default="cpu")
    ap.add_argument("--steps", type=int, default=None, help="optimiser steps (overrides iters)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--name", default=None, help="run folder name (default piece-profile)")
    args = ap.parse_args(argv)
    knobs = {"iters": args.steps, "seed": args.seed}
    cfg = resolve(
        Train, PROFILES[args.profile], **{k: v for k, v in knobs.items() if v is not None}
    )
    cfg = replace(cfg, save_every=min(cfg.save_every, cfg.iters))
    run_dir = OUT / "runs" / (args.name or f"{args.piece}-{args.profile}")
    print(f"{args.piece} -> {run_dir}")
    train(args.piece, pieces[args.piece], cfg, run_dir)


if __name__ == "__main__":
    main()
