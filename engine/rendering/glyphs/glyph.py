from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Glyph:
    character: str
    coverage: float

    def __post_init__(self) -> None:
        if len(self.character) != 1:
            raise ValueError("Glyph character must contain exactly one character")
        if not isfinite(self.coverage) or not 0.0 <= self.coverage <= 1.0:
            raise ValueError("Glyph coverage must be between 0 and 1")
