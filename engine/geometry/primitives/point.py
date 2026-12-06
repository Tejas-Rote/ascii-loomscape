from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from engine.geometry.base import Geometry

if TYPE_CHECKING:
    from engine.geometry.bounding_box import BoundingBox

Vector3 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Point(Geometry):
    """A point in 3D local geometry space."""

    x: float
    y: float
    z: float = 0.0

    def __post_init__(self) -> None:
        coordinates = (self.x, self.y, self.z)

        if not all(np.isfinite(value) for value in coordinates):
            raise ValueError("Point coordinates must be finite.")

    @property
    def coordinates(self) -> Vector3:
        """Return the point as a NumPy vector."""
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @property
    def geometry_type(self) -> str:
        return "point"

    @property
    def vertices(self) -> tuple[Point, ...]:
        return (self,)

    @property
    def bounding_box(self) -> BoundingBox:
        from engine.geometry.bounding_box import BoundingBox

        return BoundingBox(minimum=self, maximum=self)
