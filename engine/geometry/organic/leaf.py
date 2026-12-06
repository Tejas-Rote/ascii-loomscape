from math import cos, pi, sin

import numpy as np

from engine.geometry.organic.surface import SurfacePatch
from engine.geometry.primitives.point import Point


def generate_leaf(*, base, length, width, angle, depth=0.0, style=None, segments=8):
    if (
        not all(np.isfinite(v) for v in (*base, length, width, angle, depth))
        or length <= 0
        or width <= 0
        or segments < 2
    ):
        raise ValueError("Invalid leaf parameters.")
    bx, by, bz = base
    ca, sa = cos(angle), sin(angle)

    def p(u, side):
        half = width * sin(pi * u) ** 0.8 * 0.5
        x, y = length * u, side * half
        return Point(
            bx + x * ca - y * sa,
            by + x * sa + y * ca,
            bz + depth + 0.12 * sin(pi * u) * (1 - side * side),
        )

    result = []
    for i in range(segments):
        u0, u1 = i / segments, (i + 1) / segments
        try:
            result.append(SurfacePatch((p(u0, -1), p(u1, -1), p(u1, 1), p(u0, 1)), style))
        except ValueError:
            pass
    return tuple(result)
