import pytest

from engine.rendering.glyphs import Glyph, GlyphPalette, get_palette


@pytest.mark.parametrize("name", ["minimal", "standard", "dense", "extended"])
def test_builtin_palettes_are_available(name: str) -> None:
    palette = get_palette(name)
    assert palette.name == name
    assert palette.map_coverage(0.0) == palette.glyphs[0].character
    assert palette.map_coverage(1.0) == palette.glyphs[-1].character


def test_custom_palette_maps_nearest_coverage() -> None:
    palette = GlyphPalette("custom", (Glyph(" ", 0.0), Glyph("x", 0.5), Glyph("#", 1.0)))
    assert palette.map_coverage(0.6) == "x"


def test_palette_rejects_unsorted_or_duplicate_glyphs() -> None:
    with pytest.raises(ValueError):
        GlyphPalette("bad", (Glyph("x", 1.0), Glyph(".", 0.0)))
    with pytest.raises(ValueError):
        GlyphPalette("bad", (Glyph("x", 0.0), Glyph("x", 1.0)))
