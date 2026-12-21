# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo", "numpy", "scipy", "pillow", "matplotlib", "torch"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Ki: train on the GPU")


@app.cell
def _():
    import io
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    import marimo as mo

    return Path, io, mo, subprocess, sys, zipfile


@app.cell
def _(mo):
    mo.md(r"""
    # Ki: train a form on the GPU

    Fetches the engine from [github.com/monex00/ki](https://github.com/monex00/ki),
    trains one piece, measures how it regrows after half of it is cut, and
    gives the weights back as a zip to download.
    """)
    return


@app.cell
def _(Path, mo, subprocess, sys):
    # The code: this notebook's own checkout if it sits in one (a local run),
    # otherwise a fresh clone of the public repo. Restart the kernel after a push
    # to pick up new code.
    REPO = "https://github.com/monex00/ki"
    _nb = mo.notebook_dir()
    _here = Path(_nb).resolve().parent if _nb is not None else None
    if _here is not None and (_here / "ki.py").exists():
        SRC = _here
    else:
        SRC = Path("ki-src").resolve()
        if (SRC / ".git").exists():
            subprocess.run(["git", "-C", str(SRC), "pull", "--ff-only", "-q"], check=True)
        else:
            if SRC.exists():  # a copy without its git (a moved session): set aside, not deleted
                SRC.rename(SRC.with_name(f"{SRC.name}-old-{len(list(SRC.parent.glob('*-old-*')))}"))
            subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, str(SRC)], check=True)
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    COMMIT = subprocess.run(
        ["git", "-C", str(SRC), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    return COMMIT, SRC


@app.cell
def _(COMMIT, SRC, mo):
    import torch

    import ki
    import render
    import train

    GPU = torch.cuda.is_available()
    _dev = torch.cuda.get_device_name(0) if GPU else "no GPU: CPU profile, keep it tiny"
    mo.md(f"code `{SRC}` at `{COMMIT}` · torch `{torch.__version__}` · {_dev}")
    return GPU, ki, render, train


@app.cell
def _(ki, mo):
    pieces = ki.load_pieces()
    piece = mo.ui.dropdown(sorted(pieces), value="snowflake", label="piece")
    iters = mo.ui.number(start=10, stop=50_000, step=10, value=200, label="optimiser steps")
    perception = mo.ui.dropdown(["sobel", "isotropic"], value="sobel", label="perception")
    seed = mo.ui.number(start=0, stop=999, value=0, label="seed")
    go = mo.ui.run_button(label="train")
    mo.vstack(
        [
            mo.hstack([piece, perception, iters, seed], justify="start"),
            mo.md("200 steps is a smoke test: it measures the time per 1k steps."),
            go,
        ]
    )
    return go, iters, perception, piece, pieces, seed


@app.cell
def _(COMMIT, GPU, go, iters, ki, mo, perception, piece, pieces, seed, train):
    mo.stop(not go.value, mo.md("Pick a piece and press **train**."))
    entry = dict(pieces[piece.value])
    entry["arch"] = {**entry.get("arch", {}), "perception": perception.value}
    cfg = train.train_config(
        entry, "gpu" if GPU else "cpu", iters=int(iters.value), seed=int(seed.value)
    )
    run_name = f"{piece.value}-{perception.value}-{cfg.iters}-s{cfg.seed}-{COMMIT}"
    run_dir = ki.OUT / "runs" / run_name
    print(run_name, flush=True)
    _ = train.train(piece.value, entry, cfg, run_dir, log=lambda m: print(m, flush=True))
    return run_dir, run_name


@app.cell
def _(mo, piece, render, run_dir, run_name):
    _sheet = render.main([piece.value, "--format", "sheet", "--draft", "--run", run_name])
    _eval = (run_dir / "eval.json").read_text()
    import json as _json

    _ev = _json.loads(_eval)
    mo.vstack(
        [
            mo.md(f"### {run_name}"),
            mo.md(
                f"trained in {_ev['train_seconds']:.0f} s · seeds grown "
                f"{_ev['seeds_grown']}/{_ev['seeds']}"
            ),
            mo.image(str(run_dir / "eval.png")),
            mo.image(_sheet["image"], width=720),
        ]
    )
    return


@app.cell
def _(io, mo, run_dir, run_name, zipfile):
    _buf = io.BytesIO()
    with zipfile.ZipFile(_buf, "w", zipfile.ZIP_DEFLATED) as _z:
        for _f in sorted(run_dir.iterdir()):
            _z.write(_f, f"{run_name}/{_f.name}")
    mo.download(
        data=_buf.getvalue(),
        filename=f"{run_name}.zip",
        label=f"download {run_name}.zip (unzip into out/runs/)",
    )
    return


if __name__ == "__main__":
    app.run()
