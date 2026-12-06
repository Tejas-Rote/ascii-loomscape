from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from engine.rendering.config import RGB


@dataclass(frozen=True, slots=True)
class CharacterCell:
    """Resolved output for one character-grid position."""

    character: str = " "
    foreground: RGB = (235, 235, 235)
    background: RGB | None = (0, 0, 0)
    brightness: float = 0.0
    opacity: float = 0.0
    depth: float | None = None

    def __post_init__(self) -> None:
        if len(self.character) != 1:
            raise ValueError("A character cell must contain exactly one character")
        if not isfinite(self.brightness) or not 0.0 <= self.brightness <= 1.0:
            raise ValueError("brightness must be between 0 and 1")
        if not isfinite(self.opacity) or not 0.0 <= self.opacity <= 1.0:
            raise ValueError("opacity must be between 0 and 1")
