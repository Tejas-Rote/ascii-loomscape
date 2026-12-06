from __future__ import annotations

from dataclasses import dataclass

from engine.rendering.glyphs.glyph import Glyph


@dataclass(frozen=True, slots=True)
class GlyphPalette:
    name: str
    glyphs: tuple[Glyph, ...]

    def __post_init__(self) -> None:
        if not self.name or not self.glyphs:
            raise ValueError("A glyph palette needs a name and at least one glyph")
        if tuple(sorted(self.glyphs, key=lambda glyph: glyph.coverage)) != self.glyphs:
            raise ValueError("Glyphs must be ordered by ascending coverage")
        if len({glyph.character for glyph in self.glyphs}) != len(self.glyphs):
            raise ValueError("Glyph characters must be unique")

    def map_coverage(self, coverage: float) -> str:
        return min(self.glyphs, key=lambda glyph: abs(glyph.coverage - coverage)).character
