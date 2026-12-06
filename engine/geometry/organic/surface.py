from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from engine.geometry.base import Geometry
from engine.geometry.primitives.point import Point

if TYPE_CHECKING:
    from engine.rendering.palettes.colour import RenderStyle


@dataclass(frozen=True, slots=True)
class SurfacePatch(Geometry):
    """Small polygonal patch for approximating curved 2.5D surfaces."""

    vertices: tuple[Point, ...]
    style: RenderStyle | None = None

    def __post_init__(self):
        if len(self.vertices) < 3 or len(set(self.vertices)) != len(self.vertices):
            raise ValueError("A surface patch needs at least three unique vertices.")
        if not np.all(np.isfinite([p.coordinates for p in self.vertices])):
            raise ValueError("Surface vertices must be finite.")
        area = sum(
            self.vertices[i].x * self.vertices[(i + 1) % len(self.vertices)].y
            - self.vertices[(i + 1) % len(self.vertices)].x * self.vertices[i].y
            for i in range(len(self.vertices))
        )
        if abs(area) <= 1e-12:
            raise ValueError("A surface patch must have non-zero projected area.")

    @property
    def geometry_type(self):
        return "surface_patch"

    @property
    def bounding_box(self):
        from engine.geometry.bounding_box import BoundingBox

        return BoundingBox(
            Point(
                min(p.x for p in self.vertices),
                min(p.y for p in self.vertices),
                min(p.z for p in self.vertices),
            ),
            Point(
                max(p.x for p in self.vertices),
                max(p.y for p in self.vertices),
                max(p.z for p in self.vertices),
            ),
        )
