from dataclasses import dataclass, field
from uuid import UUID, uuid4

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
class Particle:
    """Immutable initial conditions and properties of a particle."""

    position: Vector3 | tuple[float, float, float]
    birth_time: float
    lifetime: float

    velocity: Vector3 | tuple[float, float, float] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    acceleration: Vector3 | tuple[float, float, float] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )

    size: float = 1.0
    opacity: float = 1.0
    seed: int | None = None
    id: UUID = field(default_factory=uuid4)

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _readonly_vector3(self.position))
        object.__setattr__(self, "velocity", _readonly_vector3(self.velocity))
        object.__setattr__(
            self,
            "acceleration",
            _readonly_vector3(self.acceleration),
        )

        scalar_values = {
            "birth_time": self.birth_time,
            "lifetime": self.lifetime,
            "size": self.size,
            "opacity": self.opacity,
        }

        for name, value in scalar_values.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.birth_time < 0.0:
            raise ValueError("Particle birth time cannot be negative.")

        if self.lifetime <= 0.0:
            raise ValueError("Particle lifetime must be positive.")

        if self.size <= 0.0:
            raise ValueError("Particle size must be positive.")

        if not 0.0 <= self.opacity <= 1.0:
            raise ValueError("Particle opacity must be between 0 and 1.")

        if self.seed is not None and (
            not isinstance(self.seed, int) or isinstance(self.seed, bool)
        ):
            raise ValueError("Particle seed must be an integer or None.")

        if not isinstance(self.id, UUID):
            raise TypeError("Particle ID must be a UUID.")
