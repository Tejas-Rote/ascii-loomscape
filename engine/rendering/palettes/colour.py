from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from engine.rendering.config import RGB


@dataclass(frozen=True, slots=True)
class RenderStyle:
    """Lightweight per-object rendering appearance."""

    colour: RGB = (235, 235, 235)
    opacity: float = 1.0
    brightness: float = 1.0

    def __post_init__(self) -> None:
        if len(self.colour) != 3 or any(not 0 <= value <= 255 for value in self.colour):
            raise ValueError("colour must be an RGB tuple in the range 0..255")
        if (
            not isfinite(self.opacity)
            or not isfinite(self.brightness)
            or not 0.0 <= self.opacity <= 1.0
            or not 0.0 <= self.brightness <= 1.0
        ):
            raise ValueError("opacity and brightness must be between 0 and 1")
