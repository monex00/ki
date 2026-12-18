"""The notebook imports as a module and the pieces catalogue loads."""

from ki import NIGHT, PAPER, load_pieces

SIGNALS = {"none", "transform", "memory", "repeat", "prune"}


def test_pieces_load_with_required_fields():
    pieces = load_pieces()
    assert {"snowflake", "fir"} <= set(pieces)
    for slug, p in pieces.items():
        assert p["signal"] in SIGNALS, slug
        assert p["palette"] in {"paper", "night"}, slug
        assert (p["signal"] == "transform") == ("target_b" in p), slug


def test_palettes_are_two_tones_and_an_accent():
    # monochrome; the accent is only for a wound's memory (kintsugi gold)
    assert set(PAPER) == set(NIGHT) == {"bg", "ink", "accent"}
