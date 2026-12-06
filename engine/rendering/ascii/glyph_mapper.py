from engine.rendering.glyphs.palette import GlyphPalette


def map_glyph(coverage: float, palette: GlyphPalette) -> str:
    return palette.map_coverage(coverage)
