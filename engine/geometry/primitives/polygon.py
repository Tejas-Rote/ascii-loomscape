from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from engine.geometry.base import Geometry
from engine.geometry.primitives.point import Point

if TYPE_CHECKING:
    from engine.geometry.bounding_box import BoundingBox


@dataclass(frozen=True, slots=True)
class Polygon(Geometry):
    """A closed polygon defined by ordered vertices in the XY plane."""

    vertices: tuple[Point, ...]

    def __post_init__(self) -> None:
        if len(self.vertices) < 3:
            raise ValueError("A polygon must have at least three vertices.")

        if len(set(self.vertices)) != len(self.vertices):
            raise ValueError("A polygon cannot contain duplicate vertices.")

        depths = {vertex.z for vertex in self.vertices}

        if len(depths) != 1:
            raise ValueError("All polygon vertices must have the same Z-depth.")

        if np.isclose(self.area, 0.0):
            raise ValueError("A polygon must have non-zero area.")

    @property
    def geometry_type(self) -> str:
        return "polygon"

    @property
    def bounding_box(self) -> BoundingBox:
        from engine.geometry.bounding_box import BoundingBox

        return BoundingBox(
            minimum=Point(
                min(vertex.x for vertex in self.vertices),
                min(vertex.y for vertex in self.vertices),
                self.vertices[0].z,
            ),
            maximum=Point(
                max(vertex.x for vertex in self.vertices),
                max(vertex.y for vertex in self.vertices),
                self.vertices[0].z,
            ),
        )

    @property
    def area(self) -> float:
        """Return the polygon area using the shoelace formula."""
        x = np.array([vertex.x for vertex in self.vertices])
        y = np.array([vertex.y for vertex in self.vertices])

        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    @property
    def perimeter(self) -> float:
        """Return the total length of the polygon boundary."""
        total = 0.0

        for index, vertex in enumerate(self.vertices):
            next_vertex = self.vertices[(index + 1) % len(self.vertices)]
            total += float(np.linalg.norm(next_vertex.coordinates - vertex.coordinates))

        return total

    @property
    def centroid(self) -> Point:
        """Return the area-weighted centroid of the polygon."""
        x = np.array([vertex.x for vertex in self.vertices])
        y = np.array([vertex.y for vertex in self.vertices])

        cross = x * np.roll(y, -1) - np.roll(x, -1) * y

        centroid_x = np.sum((x + np.roll(x, -1)) * cross)
        centroid_y = np.sum((y + np.roll(y, -1)) * cross)

        factor = 1.0 / (3.0 * np.sum(cross))

        return Point(
            x=float(centroid_x * factor),
            y=float(centroid_y * factor),
            z=self.vertices[0].z,
        )
