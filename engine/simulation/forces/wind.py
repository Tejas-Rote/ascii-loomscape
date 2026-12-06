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
class Wind(Force):
    """Deterministic wind acceleration field."""

    direction: Vector3 | tuple[float, float, float] = (1.0, 0.0, 0.0)
    strength: float = 1.0

    temporal_amplitude: float = 0.25
    temporal_frequency: float = 0.5

    spatial_amplitude: float = 0.1
    spatial_frequency: float = 0.1

    def __post_init__(self) -> None:
        direction = validate_acceleration(self.direction)

        magnitude = float(np.linalg.norm(direction))

        if magnitude == 0.0:
            raise ValueError("Wind direction cannot be a zero vector.")

        direction = direction / magnitude
        direction.setflags(write=False)

        object.__setattr__(self, "direction", direction)

        scalar_values = {
            "strength": self.strength,
            "temporal_amplitude": self.temporal_amplitude,
            "temporal_frequency": self.temporal_frequency,
            "spatial_amplitude": self.spatial_amplitude,
            "spatial_frequency": self.spatial_frequency,
        }

        for name, value in scalar_values.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.strength < 0.0:
            raise ValueError("Wind strength cannot be negative.")

        if self.temporal_amplitude < 0.0:
            raise ValueError("Temporal amplitude cannot be negative.")

        if self.spatial_amplitude < 0.0:
            raise ValueError("Spatial amplitude cannot be negative.")

        if self.temporal_frequency < 0.0:
            raise ValueError("Temporal frequency cannot be negative.")

        if self.spatial_frequency < 0.0:
            raise ValueError("Spatial frequency cannot be negative.")

    @property
    def is_constant(self) -> bool:
        """Whether this configuration reduces to constant acceleration."""
        return self.strength == 0.0 or (
            self.temporal_amplitude == 0.0 and self.spatial_amplitude == 0.0
        )

    def acceleration(
        self,
        particle: Particle,
        scene_time: float,
    ) -> Vector3:
        """Calculate wind acceleration at a particle's position and time."""
        validate_scene_time(scene_time)

        direction = np.asarray(self.direction, dtype=np.float64)
        position = np.asarray(particle.position, dtype=np.float64)

        temporal_variation = 1.0 + self.temporal_amplitude * np.sin(
            2.0 * np.pi * self.temporal_frequency * scene_time
        )

        spatial_phase = (position[0] + position[1] + position[2]) * self.spatial_frequency

        spatial_variation = 1.0 + self.spatial_amplitude * np.sin(spatial_phase)

        effective_strength = self.strength * temporal_variation * spatial_variation

        return direction * effective_strength
