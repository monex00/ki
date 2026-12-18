"""Stills and contact sheets (reels later). Everything about the model
and the look comes from ki.py; frames are drawn from the numpy rule on the
weights a training run exported.

    uv run python render.py <piece> --format still --draft   # the grown form, 1080
    uv run python render.py <piece> --format sheet --draft   # grow, cut, regrow, 3x3

Every output gets a .json next to it with the resolved params and the
numbers (error against the target per step, cells alive).
"""

import argparse
import json
from dataclasses import asdict, replace

from ki import (
    ALIVE,
    INK,
    OUT,
    PALETTES,
    contact_sheet,
    halftone,
    load_pieces,
    load_weights,
    make_target,
    piece_params,
    resolve,
    run_script,
    target_error,
)

FORMATS = ("still", "sheet")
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


def main(argv=None):
    pieces = load_pieces()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("piece", choices=sorted(pieces))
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
    args = ap.parse_args(argv)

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

    frames = run_script(w, arch, size, script)
    errors = {f"{t:g}": target_error(s, ink_t, alive_t) for t, s in frames.items()}
    alive = {f"{t:g}": int((s[..., ALIVE] > arch.alive_threshold).sum()) for t, s in frames.items()}

    px = SIZES[f"{args.format}-draft" if args.draft else args.format]
    tag = f"draft_{px}" if args.draft else f"{px}"
    out_dir = OUT / args.format
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{args.piece}_{run}_{script.cut}_s{script.seed}_{pal_name}_{tag}"
    if args.format == "still":
        img = halftone(frames[script.grow][..., INK], px, px, palette, look)
        shown = [script.grow]
    else:
        shown = sheet_steps(script)
        tile = px // 3
        img = contact_sheet(
            [frames[t][..., INK] for t in shown],
            [label(t, script) for t in shown],
            tile,
            3,
            palette,
            look,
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
