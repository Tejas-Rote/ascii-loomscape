from dataclasses import dataclass
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

Vector3 = NDArray[np.float64]


def _readonly_vector3(value: Vector3 | tuple[float, float, float]) -> Vector3:
    """Create a validated, independent, read-only 3D vector."""
    vector = np.asarray(value, dtype=np.float64)

    if vector.shape != (3,):
        raise ValueError("Vector must have exactly three components.")

    if not np.all(np.isfinite(vector)):
        raise ValueError("Vector components must be finite.")

    result = vector.copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class EvaluatedParticle:
    """Particle state evaluated at a specific scene timestamp."""

    id: UUID
    position: Vector3 | tuple[float, float, float]
    velocity: Vector3 | tuple[float, float, float]
    age: float
    lifetime: float
    size: float
    opacity: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _readonly_vector3(self.position))
        object.__setattr__(self, "velocity", _readonly_vector3(self.velocity))

        if not isinstance(self.id, UUID):
            raise TypeError("Particle ID must be a UUID.")

        scalar_values = {
            "age": self.age,
            "lifetime": self.lifetime,
            "size": self.size,
            "opacity": self.opacity,
        }

        for name, value in scalar_values.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.age < 0.0:
            raise ValueError("Particle age cannot be negative.")

        if self.lifetime <= 0.0:
            raise ValueError("Particle lifetime must be positive.")

        if self.size <= 0.0:
            raise ValueError("Particle size must be positive.")

        if not 0.0 <= self.opacity <= 1.0:
            raise ValueError("Particle opacity must be between 0 and 1.")

    @property
    def normalized_age(self) -> float:
        """Return particle age as a fraction of its lifetime."""
        return min(self.age / self.lifetime, 1.0)


@dataclass(frozen=True, slots=True)
class ParticleSystemState:
    """Immutable snapshot of a particle system at a scene timestamp."""

    time: float
    particles: tuple[EvaluatedParticle, ...]

    def __post_init__(self) -> None:
        if not np.isfinite(self.time) or self.time < 0.0:
            raise ValueError("Particle system time must be finite and non-negative.")

        object.__setattr__(self, "particles", tuple(self.particles))
