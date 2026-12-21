"""Training, in torch. The architecture and the targets come from ki.py; this
file holds only what needs autograd: the torch twin of the numpy rule (tested
for parity in tests/test_parity.py), the sample pool, damage during training,
the loop, and the .npz export the numpy model reads.

    uv run python train.py <piece> --profile cpu --steps 200   # smoke, CPU
    uv run python train.py <piece> --profile gpu               # molab

Growing NCA (Mordvintsev et al. 2020): grow from the seed for 64-96 random
steps, L2 on ink and alive against the target; a pool of states persists so
the form learns to stay; the best states of each batch are wounded so it
learns to regrow. With a "memory" signal (Kintsugi) every pooled state also
carries where its memory channel should be: the wounds it has had so far.
A memory piece with a `target_b` regrows as that where it remembers a wound
and as `target` elsewhere (a face whose cut half comes back as a skull).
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
    MEMORY,
    OUT,
    SOBEL_X,
    SOBEL_Y,
    Signal,
    cut,
    init_weights,
    load_pieces,
    make_target,
    memory_target,
    piece_params,
    piece_signal,
    random_wound,
    resolve,
    save_weights,
    seed_state,
    wound,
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
    eval_seeds: int = 8  # at the end: this many seeds grown, cut in half, watched
    eval_grow: int = 200  # steps from the seed before the 50% cut
    eval_after: int = 2000  # steps after it: regrowth, then does it stay?
    eval_every: int = 10  # error recorded every this many steps
    grad_eps: float = 1e-8  # per-layer gradient normalisation: g / (|g| + eps)
    seed_weight: float = 0.0  # weight of seed_loss: a seed must live through its first steps
    seed_steps: int = 16  # how many steps that is
    seed_batch: int = 8  # seeds it watches per optimiser step
    seed_alive: float = 0.5  # what its strongest cell must keep in the alive channel
    overflow: float = 0.0  # weight of the loss on channel values beyond +-state_max
    state_max: float = 1.0  # (keeps long-lived states bounded: big cuts let them explode)
    blown: float = 10.0  # a state with a higher loss has exploded: back to the seed, no update
    max_blown: int = 50  # this many skipped updates in a row: the run is lost, stop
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

    def update(self, s, mask):
        """The step before anything dies. mask (B, H, W) bool: the cells that fire."""
        h = torch.relu(self.perceive(s) @ self.w1 + self.b1)
        return s + (h @ self.w2) * mask.unsqueeze(-1).to(s.dtype)

    def forward(self, s, mask):
        """One step: update, then cells with no living neighbour, before or
        after, are emptied."""
        pre = self.alive(s)
        s = self.update(s, mask)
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


def seed_loss(model, cfg, gen, dev):
    """How far fresh seeds fall below cfg.seed_alive in their first steps.
    A dead seed is all zeros and gives no gradient, so once seeds die the main
    loss cannot bring them back and only the old states of the pool are
    trained. This looks at the alive channel before the dead are emptied, on a
    grid just large enough for the steps; it is zero while seeds are well."""
    size = 2 * cfg.seed_steps + 3
    s = torch.from_numpy(seed_state(size, model.arch)).to(dev).repeat(cfg.seed_batch, 1, 1, 1)
    total = 0.0
    for _ in range(cfg.seed_steps):
        pre = model.alive(s)
        mask = torch.rand(s.shape[:3], generator=gen, device=dev) < model.arch.fire_rate
        s = model.update(s, mask)
        strongest = s[..., ALIVE].masked_fill(~pre, 0.0).amax((1, 2))
        total = total + (F.relu(cfg.seed_alive - strongest) * pre.any(-1).any(-1)).mean()
        s = s * (pre & model.alive(s)).unsqueeze(-1).to(s.dtype)
    return total / cfg.seed_steps


def train_config(entry, profile="cpu", **knobs):
    """The Train of a run: defaults, the profile, the piece's [piece.train]
    table, then knobs (command line, notebook). None knobs are ignored."""
    over = {**PROFILES[profile], **entry.get("train", {})}
    cfg = resolve(Train, over, **{k: v for k, v in knobs.items() if v is not None})
    return replace(cfg, save_every=min(cfg.save_every, cfg.iters))


def train(slug, entry, cfg, run_dir, log=print):
    """Train one piece; write weights.npz, params.json, loss.csv and, at the
    end, eval.json and eval.png (regrowth after a 50% cut, long-run
    stability) to run_dir."""
    arch, tgt_cfg, damage, _, _ = piece_params(entry)
    signal = piece_signal(entry)
    remembers = signal.kind == "memory"
    if remembers and arch.signal < 2:
        raise ValueError("a memory signal needs arch.signal >= 2 (memory, trigger)")
    ink, alive = make_target(entry["target"], tgt_cfg)
    after = make_target(entry["target_b"], tgt_cfg) if remembers and "target_b" in entry else None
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
    target_b = None if after is None else torch.from_numpy(np.stack(after, -1)).to(dev)
    seed_np = seed_state(size, arch)
    seed = torch.from_numpy(seed_np).to(dev)
    pool = seed.repeat(cfg.pool, 1, 1, 1)  # on the device: no copies per step
    # where each pooled state's memory channel should be (zero: never cut)
    pool_mem = torch.zeros(cfg.pool, size, size, device=dev)

    run_dir.mkdir(parents=True, exist_ok=True)
    params = {
        "piece": slug,
        "entry": entry,
        "arch": asdict(arch),
        "target": asdict(tgt_cfg),
        "damage": asdict(damage),
        "signal": asdict(signal),
        "train": asdict(cfg),
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "torch": torch.__version__,
    }
    (run_dir / "params.json").write_text(json.dumps(params, indent=2))
    meta = {
        "piece": slug,
        "target": asdict(tgt_cfg),
        "signal": asdict(signal),
        "train": asdict(cfg),
    }
    losses, skipped = [], 0
    t0 = time.time()

    def per_sample(x, mem):
        want = wanted(target, target_b, mem)
        e = ((x[..., [INK, ALIVE]] - want) ** 2).mean((1, 2, 3))
        if remembers:
            d = (x[..., MEMORY] - mem) ** 2
            if target_b is not None:  # where the second form has no cells, nothing to remember
                d = d * (want[..., 1] > 0.5)
            e = e + signal.weight * d.mean((1, 2))
        return e

    for it in range(1, cfg.iters + 1):
        idx = torch.from_numpy(rng.choice(cfg.pool, cfg.batch, replace=False)).to(dev)
        x, mem = pool[idx].clone(), pool_mem[idx].clone()
        with torch.no_grad():
            order = torch.argsort(per_sample(x, mem), descending=True).cpu().numpy()
        x[order[0]], mem[order[0]] = seed, 0  # the worst one starts over
        hurt = order[len(order) - cfg.damage_n :] if it > cfg.damage_after else []
        for k in hurt:  # the best ones get hurt: the cut itself is ki.cut, in numpy
            m = random_wound(size, rng, damage)
            hurt_k = cut(x[k].cpu().numpy(), m, arch, signal)
            x[k] = torch.from_numpy(hurt_k).to(dev)
            if remembers:
                before = mem[k].cpu().numpy()
                mem[k] = torch.from_numpy(memory_target(before, m, alive, signal)).to(dev)
        s = x
        n = int(rng.integers(cfg.steps[0], cfg.steps[1] + 1))
        for _ in range(n):
            mask = torch.rand(s.shape[:3], generator=gen, device=dev) < arch.fire_rate
            s = model(s, mask)
        each = per_sample(s, mem)
        loss = each.mean()
        if cfg.seed_weight:
            loss = loss + cfg.seed_weight * seed_loss(model, cfg, gen, dev)
        if cfg.overflow:
            loss = loss + cfg.overflow * overflow_loss(s, cfg.state_max)
        fine = each.detach() < cfg.blown  # False for nan too
        update = bool(fine.all())
        if update:
            opt.zero_grad()
            loss.backward()
            with torch.no_grad():
                norms = [p.grad.norm() for p in model.parameters()]
                update = bool(torch.isfinite(torch.stack(norms)).all())
                if update:
                    for p, norm in zip(model.parameters(), norms, strict=True):
                        p.grad /= norm + cfg.grad_eps
                    opt.step()
        sched.step()
        s = s.detach()
        s[~fine], mem[~fine] = seed, 0
        pool[idx], pool_mem[idx] = s, mem
        skipped = 0 if update else skipped + 1
        if skipped >= cfg.max_blown:
            raise RuntimeError(f"step {it}: the states explode at every step, run stopped")
        losses.append(loss.item() if update else float("nan"))
        if it % cfg.log_every == 0 or it == cfg.iters:
            recent = np.array(losses[-cfg.log_every :])
            lost = int(np.isnan(recent).sum())
            mean = float(np.nanmean(recent)) if lost < len(recent) else float("nan")
            note = f"  ({lost} exploded, skipped)" if lost else ""
            log(f"{it:6d}  loss {mean:.5f}  {time.time() - t0:7.1f}s{note}")
        if it % cfg.save_every == 0 or it == cfg.iters:
            grown = seed_check(model, seed_np, cfg, gen, dev)
            top = float(pool.abs().amax())
            log(f"        seeds that grow: {grown}/{cfg.check_seeds}, states up to {top:.1f}")
            save_weights(run_dir / "weights.npz", model.weights(), arch, **meta, iters=it)
            (run_dir / "loss.csv").write_text(
                "iter,loss\n" + "".join(f"{i + 1},{v:.6g}\n" for i, v in enumerate(losses))
            )
            if grown == 0 and cfg.damage_after <= it < cfg.iters:
                raise RuntimeError(f"step {it}: no seed grows and the wounds start, run stopped")
    seconds = time.time() - t0
    log(f"trained in {seconds:.0f}s, {1000 * seconds / cfg.iters:.0f}s per 1k steps")
    report = evaluate(
        model, seed_np, ink, alive, cfg, np.random.default_rng(cfg.seed + 1), dev,
        damage=damage if remembers else None, signal=signal, after=after,
    )  # fmt: skip
    report["train_seconds"] = seconds
    (run_dir / "eval.json").write_text(json.dumps(report, indent=2))
    plot_eval(report, run_dir / "eval.png", title=slug)
    log(eval_summary(report))
    return model.weights(), losses


def overflow_loss(s, bound):
    """How far the channel values go beyond +-bound, on average: zero for a
    state that keeps within it. States that drift out after big cuts are the
    ones that later explode."""
    return (s - s.clamp(-bound, bound)).abs().mean()


def wanted(target, target_b, mem):
    """(B, H, W, 2) ink and alive each state should have: `target`, or with
    a second target, that where the memory `mem` (B, H, W) says it was cut."""
    if target_b is None:
        return target.expand(mem.shape[0], *target.shape)
    m = mem.clamp(0, 1).unsqueeze(-1)
    return target * (1 - m) + target_b * m


@torch.no_grad()
def evaluate(model, seed, ink, alive, cfg, rng, dev, damage=None, signal=None, after=None):
    """The measures of a run, on cfg.eval_seeds seeds at once: grow
    cfg.eval_grow steps, cut half the form (a half-plane through the middle at
    a random angle), then run cfg.eval_after more steps. Error against the
    target every cfg.eval_every steps: how fast it regrows, and whether it
    stays (or explodes, or fades) for long after. With `damage` (memory
    pieces), one wound of the training kind each instead, through `signal`,
    and the memory channel's error against the wound too. With `after` (ink,
    alive of a second target), the error after the cut is against the mix
    the memory asks for."""
    arch, n = model.arch, cfg.eval_seeds
    gen = torch.Generator(device=dev).manual_seed(int(rng.integers(2**31)))
    target = torch.from_numpy(np.stack([ink, alive], -1)).to(dev)
    size = seed.shape[0]

    target_b = None if after is None else torch.from_numpy(np.stack(after, -1)).to(dev)
    mem_t = None  # set at the cut

    def err(s):
        want = target if mem_t is None else wanted(target, target_b, mem_t)
        return ((s[..., [INK, ALIVE]] - want) ** 2).mean((1, 2, 3)).cpu().numpy()

    def alive_n(s):
        return (s[..., ALIVE] > arch.alive_threshold).sum((1, 2)).cpu().numpy()

    def run(s, steps):
        for _ in range(steps):
            s = model(s, torch.rand(s.shape[:3], generator=gen, device=dev) < arch.fire_rate)
        return s

    s = run(torch.from_numpy(seed).to(dev).repeat(n, 1, 1, 1), cfg.eval_grow)
    grown, grown_alive = err(s), alive_n(s)
    angles = rng.uniform(0, 360, n)
    if damage is None:
        cuts = np.stack([wound(size, "half", angle=a) for a in angles])
    else:
        cuts = np.stack([random_wound(size, rng, damage) for _ in range(n)])
    hurt = np.stack([cut(x, m, arch, signal) for x, m in zip(s.cpu().numpy(), cuts, strict=True)])
    s = torch.from_numpy(hurt).to(dev)
    mem_t = torch.from_numpy(
        np.stack([memory_target(np.zeros_like(alive), m, alive, signal or Signal()) for m in cuts])
    ).to(dev)

    def mem_err(s):
        return ((s[..., MEMORY] - mem_t) ** 2).mean((1, 2)).cpu().numpy()

    remembers = signal is not None and signal.kind == "memory"
    steps, curve, alive_curve = [0], [err(s)], [alive_n(s)]
    mem_curve = [mem_err(s)] if remembers else []
    for t in range(cfg.eval_every, cfg.eval_after + 1, cfg.eval_every):
        s = run(s, cfg.eval_every)
        steps.append(t)
        curve.append(err(s))
        alive_curve.append(alive_n(s))
        if remembers:
            mem_curve.append(mem_err(s))
    curve, alive_curve = np.stack(curve, 1), np.stack(alive_curve, 1)  # (seeds, times)
    extra = {}
    if remembers:
        extra = {"memory_median_error": np.median(np.stack(mem_curve, 1), 0).tolist()}
    return extra | {
        "seeds": n,
        "grow": cfg.eval_grow,
        "angles": angles.round(1).tolist(),
        "grown_error": grown.tolist(),
        "grown_alive": grown_alive.tolist(),
        "seeds_grown": int((grown_alive > 9).sum()),
        "after_cut": steps,
        "error": curve.tolist(),
        "alive": alive_curve.tolist(),
        "median_error": np.median(curve, 0).tolist(),
    }


def eval_summary(r):
    """One line of numbers for the log."""
    med = dict(zip(r["after_cut"], r["median_error"], strict=True))
    pick = [t for t in (0, 20, 50, 100, 200, 500, 1000, 2000) if t in med]
    line = (
        f"seeds grown {r['seeds_grown']}/{r['seeds']}, grown error median "
        f"{np.median(r['grown_error']):.4f}; after the cut, median error at "
        + ", ".join(f"+{t}: {med[t]:.4f}" for t in pick)
    )
    if "memory_median_error" in r:
        mem = dict(zip(r["after_cut"], r["memory_median_error"], strict=True))
        line += "; memory error at " + ", ".join(f"+{t}: {mem[t]:.4f}" for t in pick)
    return line


def plot_eval(r, path, title="", ceiling=0.5):
    """Error against the target after the 50% cut, every seed thin and the
    median thick, ink on paper."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    from ki import FONTS, PAPER

    for f in FONTS.glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "IBM Plex Mono", "font.size": 9})
    t = np.array(r["after_cut"])
    e = np.array(r["error"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=PAPER["bg"])
    for ax, xmax in zip(axes, (min(300, t[-1]), t[-1]), strict=True):
        ax.set_facecolor(PAPER["bg"])
        keep = t <= xmax
        for row in e:
            ax.plot(t[keep], row[keep], color=PAPER["ink"], lw=0.6, alpha=0.35)
        ax.plot(t[keep], np.median(e, 0)[keep], color=PAPER["ink"], lw=1.8)
        ax.set_xlabel("steps after the 50% cut")
        # an exploding run would flatten the rest: errors above `ceiling` are cut
        ax.set_ylim(0, min(max(0.05, float(np.nanmax(e)) * 1.05), ceiling))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(PAPER["ink"])
        ax.tick_params(colors=PAPER["ink"])
        ax.xaxis.label.set_color(PAPER["ink"])
    axes[0].set_ylabel("error vs target", color=PAPER["ink"])
    axes[0].set_title(f"{title}: regrowth", color=PAPER["ink"], loc="left")
    axes[1].set_title("and long after", color=PAPER["ink"], loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=PAPER["bg"])
    plt.close(fig)


def main(argv=None):
    pieces = load_pieces()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("piece", choices=sorted(pieces))
    ap.add_argument("--profile", choices=sorted(PROFILES), default="cpu")
    ap.add_argument("--steps", type=int, default=None, help="optimiser steps (overrides iters)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--name", default=None, help="run folder name (default piece-profile)")
    args = ap.parse_args(argv)
    entry = pieces[args.piece]
    cfg = train_config(entry, args.profile, iters=args.steps, seed=args.seed)
    run_dir = OUT / "runs" / (args.name or f"{args.piece}-{args.profile}")
    print(f"{args.piece} -> {run_dir}")
    train(args.piece, entry, cfg, run_dir, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
