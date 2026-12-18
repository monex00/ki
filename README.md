# Ki

A form grows from a single cell and repairs itself when it is cut. Every cell
of the grid runs the same tiny learned rule and sees only its neighbours: a
Neural Cellular Automaton.

> Work in progress. The notebook, the pretrained forms and the write-up come
> later; for now this is the engine.

## Run

    uv sync
    uv run marimo edit ki.py
    uv run pytest
    uv run python train.py disc --profile cpu --steps 200   # a quick training
    uv run python render.py disc --format sheet --draft     # grow, cut, regrow

`ki.py` is a marimo notebook and the single source of the model in numpy;
`train.py` trains it in torch, and a test checks that both give the same
next state on the same weights.

## Credits

Growing Neural Cellular Automata, Mordvintsev, Randazzo, Niklasson, Levin,
Distill (2020), https://distill.pub/2020/growing-ca/

Fonts: Instrument Serif and IBM Plex Mono, SIL Open Font License 1.1
(`fonts/OFL-*.txt`).

## License

MIT (code). Fonts under their own licenses.
