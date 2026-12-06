from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from engine.geometry.base import Geometry
from engine.geometry.primitives.point import Point

if TYPE_CHECKING:
    from engine.geometry.bounding_box import BoundingBox

Vector3 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Line(Geometry):
    """A finite line segment between two points in local geometry space."""

    start: Point
    end: Point

    @property
    def geometry_type(self) -> str:
        return "line"

    @property
    def vertices(self) -> tuple[Point, ...]:
        return (self.start, self.end)

    @property
    def bounding_box(self) -> BoundingBox:
        from engine.geometry.bounding_box import BoundingBox

        return BoundingBox(
            minimum=Point(
                min(self.start.x, self.end.x),
                min(self.start.y, self.end.y),
                min(self.start.z, self.end.z),
            ),
            maximum=Point(
                max(self.start.x, self.end.x),
                max(self.start.y, self.end.y),
                max(self.start.z, self.end.z),
            ),
        )

    @property
    def vector(self) -> Vector3:
        """Return the displacement vector from start to end."""
        return self.end.coordinates - self.start.coordinates

    @property
    def length(self) -> float:
        """Return the Euclidean length of the line segment."""
        return float(np.linalg.norm(self.vector))

    @property
    def direction(self) -> Vector3:
        """Return the normalized direction from start to end."""
        line_length = self.length

        if np.isclose(line_length, 0.0):
            raise ValueError("A zero-length line has no defined direction.")

        return self.vector / line_length

    @property
    def midpoint(self) -> Point:
        """Return the point halfway between the endpoints."""
        midpoint = (self.start.coordinates + self.end.coordinates) / 2.0

        return Point(
            x=float(midpoint[0]),
            y=float(midpoint[1]),
            z=float(midpoint[2]),
        )
