from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.geometry.base import Geometry
from engine.geometry.primitives.point import Point


@dataclass(frozen=True, slots=True)
class CubicBezier(Geometry):
    """Cubic Bézier curve represented by four control points."""

    start: Point
    control1: Point
    control2: Point
    end: Point

    @property
    def geometry_type(self) -> str:
        return "cubic_bezier"

    def sample(self, segments: int = 32) -> tuple[Point, ...]:
        if segments < 1:
            raise ValueError("segments must be positive")
        p0, p1, p2, p3 = (
            point.coordinates for point in (self.start, self.control1, self.control2, self.end)
        )
        result: list[Point] = []
        for t in np.linspace(0.0, 1.0, segments + 1):
            u = 1.0 - t
            value = u**3 * p0 + 3 * u**2 * t * p1 + 3 * u * t**2 * p2 + t**3 * p3
            result.append(Point(float(value[0]), float(value[1]), float(value[2])))
        return tuple(result)

    @property
    def bounding_box(self):
        from engine.geometry.bounding_box import BoundingBox

        points = self.sample()
        return BoundingBox(
            Point(min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)),
            Point(max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)),
        )
