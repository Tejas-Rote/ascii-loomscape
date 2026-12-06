from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np

from engine.geometry.organic.surface import SurfacePatch
from engine.geometry.primitives.point import Point
from engine.rendering.palettes.colour import RenderStyle


@dataclass(frozen=True, slots=True)
class PetalParameters:
    length: float = 3.2
    width: float = 1.8
    curvature: float = 0.3
    cup: float = 0.4
    fold: float = 0.1
    twist: float = 0.0
    orientation: float = 0.0
    depth: float = 0.0
    radial_position: float = 0.0
    segments_length: int = 7
    segments_width: int = 5

    def __post_init__(self):
        for key in ("length", "width"):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive.")
        for key in ("curvature", "cup", "fold", "twist", "orientation", "depth", "radial_position"):
            if not np.isfinite(getattr(self, key)):
                raise ValueError(f"{key} must be finite.")
        if self.segments_length < 2 or self.segments_width < 2:
            raise ValueError("Petal tessellation must be at least 2 by 2.")


def generate_petal(
    parameters: PetalParameters,
    *,
    bloom: float = 1.0,
    style: RenderStyle | None = None,
    variation: float = 0.0,
):
    if not np.isfinite(bloom) or not 0 <= bloom <= 1:
        raise ValueError("bloom must be in [0, 1].")
    if not np.isfinite(variation):
        raise ValueError("variation must be finite.")
    ca, sa = cos(parameters.orientation), sin(parameters.orientation)
    ct, st = cos(parameters.twist), sin(parameters.twist)

    def point(u, v):
        opening = 0.16 + 0.84 * bloom
        radial = parameters.radial_position + parameters.length * u * opening
        half = (
            parameters.width * (sin(pi * u) ** 0.72) * 0.5 * opening + 0.025 * parameters.width * u
        )
        lateral = (2 * v - 1) * half
        lateral = lateral * ct - parameters.curvature * u * st
        forward = parameters.curvature * u * u + parameters.fold * sin(pi * u) * (2 * v - 1)
        cup = parameters.cup * (2 * v - 1) ** 2 * sin(pi * u)
        wave = variation * sin(3 * pi * v + 2 * pi * u) * u
        x0 = radial
        y0 = lateral + parameters.curvature * u * u + wave
        return Point(
            x0 * ca - y0 * sa,
            x0 * sa + y0 * ca,
            parameters.depth + forward + cup + 0.12 * sin(parameters.orientation) * radial,
        )

    patches = []
    for i in range(parameters.segments_length):
        for j in range(parameters.segments_width):
            u0, u1 = i / parameters.segments_length, (i + 1) / parameters.segments_length
            v0, v1 = j / parameters.segments_width, (j + 1) / parameters.segments_width
            try:
                patches.append(
                    SurfacePatch(
                        (point(u0, v0), point(u1, v0), point(u1, v1), point(u0, v1)), style
                    )
                )
            except ValueError:
                pass
    return tuple(patches)
