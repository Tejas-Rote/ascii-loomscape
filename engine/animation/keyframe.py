from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Keyframe:
    """A property value recorded at a specific animation time."""

    time: float
    value: Any

    def __post_init__(self) -> None:
        if self.time < 0:
            raise ValueError("Keyframe time cannot be negative.")
