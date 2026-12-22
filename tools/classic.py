"""ki_classic.py: the same notebook without its css, in marimo's own look.

    uv run python tools/classic.py
"""

from pathlib import Path

PAGE = Path(__file__).resolve().parents[1]


def classic():
    s = (PAGE / "ki.py").read_text(encoding="utf-8")
    line = '    css_file="notebook.css",\n'
    assert s.count(line) == 1
    return s.replace(line, "")


if __name__ == "__main__":
    (PAGE / "ki_classic.py").write_text(classic(), encoding="utf-8", newline="\n")
