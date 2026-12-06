from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from engine.geometry.primitives.point import Point

Vector3 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """An axis-aligned bounding box in local 3D geometry space."""

    minimum: Point
    maximum: Point

    def __post_init__(self) -> None:
        if (
            self.minimum.x > self.maximum.x
            or self.minimum.y > self.maximum.y
            or self.minimum.z > self.maximum.z
        ):
            raise ValueError("Bounding box minimum coordinates cannot exceed maximum coordinates.")

    @property
    def size(self) -> Vector3:
        """Return the dimensions of the bounding box."""
        return self.maximum.coordinates - self.minimum.coordinates

    @property
    def center(self) -> Point:
        """Return the center of the bounding box."""
        center = (self.minimum.coordinates + self.maximum.coordinates) / 2.0

        return Point(
            x=float(center[0]),
            y=float(center[1]),
            z=float(center[2]),
        )

    def contains(self, point: Point) -> bool:
        """Check whether a point lies inside or on the boundary."""
        return bool(
            self.minimum.x <= point.x <= self.maximum.x
            and self.minimum.y <= point.y <= self.maximum.y
            and self.minimum.z <= point.z <= self.maximum.z
        )

    def union(self, other: BoundingBox) -> BoundingBox:
        """Return the smallest bounding box containing both boxes."""
        return BoundingBox(
            minimum=Point(
                x=min(self.minimum.x, other.minimum.x),
                y=min(self.minimum.y, other.minimum.y),
                z=min(self.minimum.z, other.minimum.z),
            ),
            maximum=Point(
                x=max(self.maximum.x, other.maximum.x),
                y=max(self.maximum.y, other.maximum.y),
                z=max(self.maximum.z, other.maximum.z),
            ),
        )

    def intersects(self, other: BoundingBox) -> bool:
        """Check whether two bounding boxes overlap or touch."""
        return bool(
            self.minimum.x <= other.maximum.x
            and self.maximum.x >= other.minimum.x
            and self.minimum.y <= other.maximum.y
            and self.maximum.y >= other.minimum.y
            and self.minimum.z <= other.maximum.z
            and self.maximum.z >= other.minimum.z
        )
