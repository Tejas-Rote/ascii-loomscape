from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from engine.simulation.forces.base import (
    Force,
    validate_acceleration,
    validate_scene_time,
)
from engine.simulation.particle import Particle

Vector3 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Gravity(Force):
    """Constant gravitational acceleration."""

    acceleration_vector: Vector3 | tuple[float, float, float] = (
        0.0,
        -9.81,
        0.0,
    )

    def __post_init__(self) -> None:
        acceleration = validate_acceleration(self.acceleration_vector)
        acceleration.setflags(write=False)
        object.__setattr__(self, "acceleration_vector", acceleration)

    @property
    def is_constant(self) -> bool:
        return True

    def acceleration(
        self,
        particle: Particle,
        scene_time: float,
    ) -> Vector3:
        """Return constant gravitational acceleration."""
        validate_scene_time(scene_time)

        return np.asarray(
            self.acceleration_vector,
            dtype=np.float64,
        ).copy()
