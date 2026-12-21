"""The notebook imports as a module and the pieces catalogue loads."""

from ki import NIGHT, PALETTES, PAPER, POP, load_pieces

SIGNALS = {"none", "transform", "memory", "repeat", "prune"}


def test_pieces_load_with_required_fields():
    pieces = load_pieces()
    assert {"snowflake", "fir"} <= set(pieces)
    for slug, p in pieces.items():
        assert p["signal"] in SIGNALS, slug
        assert p["palette"] in set(PALETTES), slug
        # a transform needs the form it becomes; a memory may have one (where it was cut)
        if p["signal"] == "transform":
            assert "target_b" in p, slug
        elif "target_b" in p:
            assert p["signal"] == "memory", slug


def test_palettes_are_two_tones_and_an_accent():
    # monochrome; the accent is only for a wound's memory (kintsugi gold)
    assert set(PAPER) == set(NIGHT) == {"bg", "ink", "accent"}


def test_pop_names_a_colour_for_each_kind_of_dot():
    assert set(POP) == {"bg", "ink", "light", "mid", "dark", "accent"}
