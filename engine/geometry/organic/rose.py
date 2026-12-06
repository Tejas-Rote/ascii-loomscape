from dataclasses import dataclass
from math import pi, sin

import numpy as np

from engine.core.evaluation import EvaluationContext
from engine.core.scene_object import SceneObject
from engine.geometry.curves.bezier import CubicBezier
from engine.geometry.organic.leaf import generate_leaf
from engine.geometry.organic.petal import PetalParameters, generate_petal
from engine.geometry.organic.surface import SurfacePatch
from engine.geometry.primitives.point import Point
from engine.rendering.palettes.colour import RenderStyle


@dataclass(frozen=True, slots=True)
class RoseConfig:
    seed: int = 42
    petals_per_layer: tuple[int, ...] = (5, 7, 9, 11)
    petal_length: float = 3.4
    petal_width: float = 1.9
    stem_length: float = 18.0
    stem_bend: float = 1.2
    leaf_pairs: int = 2
    surface_segments_length: int = 7
    surface_segments_width: int = 5

    def __post_init__(self):
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer.")
        if not self.petals_per_layer or any(n < 3 for n in self.petals_per_layer):
            raise ValueError("Each layer needs at least three petals.")
        for k in ("petal_length", "petal_width", "stem_length"):
            if not np.isfinite(getattr(self, k)) or getattr(self, k) <= 0:
                raise ValueError(f"{k} must be positive.")
        if not np.isfinite(self.stem_bend) or self.leaf_pairs < 0:
            raise ValueError("Invalid stem bend or leaf count.")
        if self.surface_segments_length < 2 or self.surface_segments_width < 2:
            raise ValueError("Surface resolution must be >= 2.")


class Rose(SceneObject):
    """Natural three-quarter procedural rose; animate its bloom property from 0 to 1."""

    def __init__(self, name="Rose", config=None, *, bloom=0.0):
        super().__init__(name=name)
        self.config = config or RoseConfig()
        self._validate_bloom(bloom)
        self.bloom = float(bloom)

    @staticmethod
    def _validate_bloom(value):
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("bloom must be in [0, 1].")

    def evaluate_geometry(self, context: EvaluationContext, *, bloom=None):
        amount = self.bloom if bloom is None else float(bloom)
        self._validate_bloom(amount)
        rng = np.random.default_rng(self.config.seed)
        out = []
        stem = self.config.stem_length
        out.append(
            CubicBezier(
                Point(0, 0, 0),
                Point(self.config.stem_bend * 0.35, stem * 0.34, 0),
                Point(-self.config.stem_bend * 0.45, stem * 0.72, 0.1),
                Point(0, stem, 0),
            )
        )
        leaf_style = RenderStyle((65, 145, 66), brightness=0.95)
        for pair in range(self.config.leaf_pairs):
            y = stem * (0.25 + 0.23 * pair)
            for sign in (-1, 1):
                out.extend(
                    generate_leaf(
                        base=(0, y, 0),
                        length=4.2 - pair * 0.35,
                        width=1.8,
                        angle=sign * (0.72 + 0.08 * pair),
                        depth=sign * 0.12,
                        style=leaf_style,
                    )
                )
        sepal_style = RenderStyle((45, 105, 48), brightness=0.85)
        for i in range(5):
            out.extend(
                generate_petal(
                    PetalParameters(
                        length=2.2,
                        width=0.72,
                        curvature=0.15,
                        cup=0.08,
                        orientation=2 * pi * i / 5,
                        depth=0.15,
                        segments_length=4,
                        segments_width=3,
                    ),
                    bloom=0.25 + 0.75 * amount,
                    style=sepal_style,
                )
            )
        colours = ((112, 18, 30), (158, 25, 42), (190, 38, 55), (214, 64, 77))
        layers = len(self.config.petals_per_layer)
        for layer, count in enumerate(self.config.petals_per_layer):
            lp = layer / max(1, layers - 1)
            opened = float(np.clip((amount - 0.06 * layer) / (1 - 0.06 * layer), 0, 1))
            radius = 0.12 + 0.55 * lp * opened
            length = self.config.petal_length * (0.72 + 0.42 * lp)
            width = self.config.petal_width * (0.72 + 0.28 * lp)
            base = colours[min(layer, len(colours) - 1)]
            for index in range(count):
                angle = 2 * pi * index / count + layer * 0.31 + float(rng.normal(0, 0.055))
                scale = float(rng.uniform(0.9, 1.1))
                depth = 1.35 * sin(angle) * 0.34
                style = RenderStyle(
                    tuple(int(np.clip(c + rng.integers(-12, 13), 0, 255)) for c in base),
                    brightness=float(rng.uniform(0.86, 1)),
                )
                params = PetalParameters(
                    length=length * scale,
                    width=width * scale,
                    curvature=0.30 + 0.18 * lp,
                    cup=0.30 + 0.35 * lp,
                    fold=float(rng.uniform(0.04, 0.16)),
                    twist=float(rng.uniform(-0.18, 0.18)),
                    orientation=angle,
                    depth=depth,
                    radial_position=radius,
                    segments_length=self.config.surface_segments_length,
                    segments_width=self.config.surface_segments_width,
                )
                for patch in generate_petal(
                    params, bloom=opened, style=style, variation=float(rng.uniform(0.015, 0.055))
                ):
                    out.append(
                        SurfacePatch(
                            tuple(Point(p.x, p.y + stem, p.z) for p in patch.vertices), patch.style
                        )
                    )
        return tuple(out)
