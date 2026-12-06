from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from engine.simulation.particle import Particle

Vector3 = NDArray[np.float64]


class Force(ABC):
    """Base interface for deterministic particle acceleration fields."""

    @property
    def is_constant(self) -> bool:
        """Whether acceleration is independent of particle state and time.

        Custom forces default to ``False`` so analytical integration cannot
        silently approximate a varying force as constant. Override this only
        when the force is genuinely constant for every particle and timestamp.
        """
        return False

    @abstractmethod
    def acceleration(
        self,
        particle: Particle,
        scene_time: float,
    ) -> Vector3:
        """Return the acceleration contributed to a particle.

        Args:
            particle: Particle being evaluated.
            scene_time: Absolute scene timestamp.

        Returns:
            A three-dimensional acceleration vector.
        """
        raise NotImplementedError


def validate_scene_time(scene_time: float) -> None:
    """Validate an absolute scene timestamp."""
    if not np.isfinite(scene_time) or scene_time < 0.0:
        raise ValueError("Scene time must be finite and non-negative.")


def validate_acceleration(
    value: Vector3 | tuple[float, float, float],
) -> Vector3:
    """Validate and return an independent acceleration vector."""
    acceleration = np.asarray(value, dtype=np.float64)

    if acceleration.shape != (3,):
        raise ValueError("Acceleration must have exactly three components.")

    if not np.all(np.isfinite(acceleration)):
        raise ValueError("Acceleration components must be finite.")

    return acceleration.copy()
