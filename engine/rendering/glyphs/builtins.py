from engine.rendering.glyphs.glyph import Glyph
from engine.rendering.glyphs.palette import GlyphPalette


def _palette(name: str, characters: str) -> GlyphPalette:
    """Build a simple normalized ramp, preserving unique printable glyphs."""
    characters = "".join(dict.fromkeys(characters))
    if len(characters) == 1:
        values = [0.0]
    else:
        values = [index / (len(characters) - 1) for index in range(len(characters))]
    return GlyphPalette(
        name,
        tuple(Glyph(char, value) for char, value in zip(characters, values, strict=True)),
    )


MINIMAL = _palette("minimal", " .#")
STANDARD = _palette("standard", " .:-=+*#%@")
DENSE = _palette("dense", " .'`^\",:;Il!i~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$@")
EXTENDED = _palette(
    "extended",
    ' .,:;irsXA253hMHGS#9B&@%$Wwqdbkhao*+=-~!?|\\/()[]{}<>^`"',
)
BUILTIN_PALETTES = {palette.name: palette for palette in (MINIMAL, STANDARD, DENSE, EXTENDED)}


def get_palette(name: str) -> GlyphPalette:
    try:
        return BUILTIN_PALETTES[name.lower()]
    except KeyError as error:
        raise ValueError(f"Unknown glyph palette: {name}") from error
