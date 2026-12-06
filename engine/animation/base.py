from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

from engine.animation.easing import EasingFunction, linear
from engine.animation.timeline import Timeline


@dataclass(frozen=True, slots=True)
class PropertyPath:
    """Identifies a property on an object using an attribute path."""

    path: str

    def __post_init__(self) -> None:
        segments = self.path.split(".")

        if not self.path or any(not segment for segment in segments):
            raise ValueError("Property path must contain valid attribute names.")

        if any(segment.startswith("_") for segment in segments):
            raise ValueError("Private attributes cannot be accessed.")

        if not all(segment.isidentifier() for segment in segments):
            raise ValueError("Property path contains an invalid attribute name.")

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(self.path.split("."))

    def resolve(self, target: Any) -> tuple[Any, str]:
        """Resolve the parent object and final attribute name."""
        current = target

        for segment in self.segments[:-1]:
            if not hasattr(current, segment):
                raise AttributeError(
                    f"Cannot resolve '{self.path}': attribute '{segment}' does not exist."
                )

            current = getattr(current, segment)

        final_attribute = self.segments[-1]

        if not hasattr(current, final_attribute):
            raise AttributeError(
                f"Cannot resolve '{self.path}': attribute '{final_attribute}' does not exist."
            )

        return current, final_attribute

    def get_value(self, target: Any) -> Any:
        """Read the value referenced by this property path."""
        parent, attribute = self.resolve(target)
        return getattr(parent, attribute)


@dataclass(frozen=True, slots=True)
class Animation:
    """Describes an animation applied to a target property."""

    target: Any
    property_path: PropertyPath
    timeline: Timeline
    start_time: float = 0.0
    easing: EasingFunction = linear

    def __post_init__(self) -> None:
        if not isfinite(self.start_time) or self.start_time < 0:
            raise ValueError("Animation start time must be finite and non-negative.")

        if len(self.timeline.keyframes) < 2:
            raise ValueError("An animation requires at least two keyframes.")

        if not callable(self.easing):
            raise TypeError("Animation easing must be callable.")

    @property
    def duration(self) -> float:
        """Return the duration covered by the timeline."""
        first_time = self.timeline.keyframes[0].time
        last_time = self.timeline.keyframes[-1].time

        return last_time - first_time

    @property
    def end_time(self) -> float:
        """Return the absolute scene time when the animation ends."""
        return self.start_time + self.duration

    def contains_time(self, time: float) -> bool:
        """Return whether the timestamp falls within this animation."""
        return self.start_time <= time <= self.end_time

    def progress(self, time: float) -> float:
        """Return normalized progress across the complete animation."""
        if time <= self.start_time:
            return 0.0

        if time >= self.end_time:
            return 1.0

        return (time - self.start_time) / self.duration
