from dataclasses import dataclass, field
from math import ceil, floor
from uuid import UUID, uuid4, uuid5

import numpy as np
from numpy.typing import NDArray

from engine.simulation.particle import Particle
from engine.simulation.space import ParticleSpace

Vector3 = NDArray[np.float64]


def _readonly_vector3(
    value: Vector3 | tuple[float, float, float],
    name: str,
    *,
    non_negative: bool = False,
) -> Vector3:
    """Create a validated, independent, read-only 3D vector."""
    vector = np.asarray(value, dtype=np.float64)

    if vector.shape != (3,):
        raise ValueError(f"{name} must have exactly three components.")

    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} components must be finite.")

    if non_negative and np.any(vector < 0.0):
        raise ValueError(f"{name} components cannot be negative.")

    result = vector.copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class ParticleEmitter:
    """Deterministic particle emitter with configurable spawn variation."""

    emission_rate: float
    lifetime: float

    position: Vector3 | tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity: Vector3 | tuple[float, float, float] = (0.0, 0.0, 0.0)

    position_spread: Vector3 | tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_spread: Vector3 | tuple[float, float, float] = (0.0, 0.0, 0.0)

    lifetime_variation: float = 0.0
    size: float = 1.0
    size_variation: float = 0.0
    opacity: float = 1.0

    start_time: float = 0.0
    stop_time: float | None = None

    seed: int = 0
    space: ParticleSpace = ParticleSpace.WORLD
    id: UUID = field(default_factory=uuid4)

    def __post_init__(self) -> None:
        vector_fields = (
            ("position", False),
            ("velocity", False),
            ("position_spread", True),
            ("velocity_spread", True),
        )

        for name, non_negative in vector_fields:
            object.__setattr__(
                self,
                name,
                _readonly_vector3(
                    getattr(self, name),
                    name,
                    non_negative=non_negative,
                ),
            )

        scalar_values = {
            "emission_rate": self.emission_rate,
            "lifetime": self.lifetime,
            "lifetime_variation": self.lifetime_variation,
            "size": self.size,
            "size_variation": self.size_variation,
            "opacity": self.opacity,
            "start_time": self.start_time,
        }

        if self.stop_time is not None:
            scalar_values["stop_time"] = self.stop_time

        for name, value in scalar_values.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.emission_rate <= 0.0:
            raise ValueError("Emission rate must be positive.")

        if self.lifetime <= 0.0:
            raise ValueError("Particle lifetime must be positive.")

        if self.lifetime_variation < 0.0:
            raise ValueError("Lifetime variation cannot be negative.")

        if self.lifetime_variation >= self.lifetime:
            raise ValueError("Lifetime variation must be smaller than the base lifetime.")

        if self.size <= 0.0:
            raise ValueError("Particle size must be positive.")

        if self.size_variation < 0.0:
            raise ValueError("Size variation cannot be negative.")

        if self.size_variation >= self.size:
            raise ValueError("Size variation must be smaller than the base size.")

        if not 0.0 <= self.opacity <= 1.0:
            raise ValueError("Opacity must be between 0 and 1.")

        if self.start_time < 0.0:
            raise ValueError("Start time cannot be negative.")

        if self.stop_time is not None and self.stop_time <= self.start_time:
            raise ValueError("Stop time must be greater than start time.")

        if not isinstance(self.space, ParticleSpace):
            raise TypeError("space must be a ParticleSpace")

        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("Seed must be a non-negative integer.")

        if not isinstance(self.id, UUID):
            raise TypeError("Emitter ID must be a UUID.")

    def emission_count(self, scene_time: float) -> int:
        """Return the number of particles emitted by a scene timestamp."""
        if not np.isfinite(scene_time) or scene_time < 0.0:
            raise ValueError("Scene time must be finite and non-negative.")

        if scene_time < self.start_time:
            return 0

        effective_time = scene_time

        if self.stop_time is not None:
            effective_time = min(effective_time, self.stop_time)

        elapsed = effective_time - self.start_time

        # Include a particle born exactly at the requested timestamp.
        count = floor(elapsed * self.emission_rate + 1e-12) + 1

        if self.stop_time is not None:
            duration = self.stop_time - self.start_time

            # Stop time is exclusive.
            maximum_count = ceil(duration * self.emission_rate - 1e-12)
            count = min(count, maximum_count)

        return max(count, 0)

    def emit_until(self, scene_time: float) -> tuple[Particle, ...]:
        """Generate all particles emitted up to the requested timestamp."""
        count = self.emission_count(scene_time)

        particles: list[Particle] = []

        position_spread = np.asarray(self.position_spread, dtype=np.float64)
        velocity_spread = np.asarray(self.velocity_spread, dtype=np.float64)

        position = np.asarray(self.position, dtype=np.float64)
        velocity = np.asarray(self.velocity, dtype=np.float64)
        for index in range(count):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, index]))

            position_offset = rng.uniform(
                -position_spread,
                position_spread,
            )

            velocity_offset = rng.uniform(
                -velocity_spread,
                velocity_spread,
            )

            lifetime_offset = rng.uniform(
                -self.lifetime_variation,
                self.lifetime_variation,
            )

            size_offset = rng.uniform(
                -self.size_variation,
                self.size_variation,
            )

            particle_seed = int(rng.integers(0, 2**32))

            birth_time = self.start_time + index / self.emission_rate

            particles.append(
                Particle(
                    position=position + position_offset,
                    velocity=velocity + velocity_offset,
                    birth_time=birth_time,
                    lifetime=self.lifetime + lifetime_offset,
                    size=self.size + size_offset,
                    opacity=self.opacity,
                    seed=particle_seed,
                    id=uuid5(self.id, str(index)),
                )
            )

        return tuple(particles)
