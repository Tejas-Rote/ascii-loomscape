from dataclasses import dataclass, field
from uuid import UUID

import numpy as np

from engine.simulation.lifecycle import is_alive
from engine.simulation.particle import Particle


def _validate_scene_time(scene_time: float) -> None:
    if not np.isfinite(scene_time) or scene_time < 0.0:
        raise ValueError("Scene time must be finite and non-negative.")


@dataclass(slots=True)
class ParticleStore:
    """Manage a collection of particles independently of simulation."""

    _particles: dict[UUID, Particle] = field(default_factory=dict, init=False)

    def add(self, particle: Particle) -> None:
        """Add a particle to the store."""
        if not isinstance(particle, Particle):
            raise TypeError("Only Particle instances can be added.")

        if particle.id in self._particles:
            raise ValueError(f"Particle {particle.id} already exists.")

        self._particles[particle.id] = particle

    def remove(self, particle_id: UUID) -> bool:
        """Remove a particle by ID. Return False if it does not exist."""
        return self._particles.pop(particle_id, None) is not None

    def get(self, particle_id: UUID) -> Particle | None:
        """Retrieve a particle by ID."""
        return self._particles.get(particle_id)

    def active_at(self, scene_time: float) -> tuple[Particle, ...]:
        """Return particles alive at the given scene timestamp."""
        _validate_scene_time(scene_time)

        return tuple(
            particle for particle in self._particles.values() if is_alive(particle, scene_time)
        )

    def expired_at(self, scene_time: float) -> tuple[Particle, ...]:
        """Return particles born but no longer alive at the given timestamp."""
        _validate_scene_time(scene_time)

        return tuple(
            particle
            for particle in self._particles.values()
            if particle.birth_time <= scene_time and not is_alive(particle, scene_time)
        )

    def pending_at(self, scene_time: float) -> tuple[Particle, ...]:
        """Return particles whose birth time is still in the future."""
        _validate_scene_time(scene_time)

        return tuple(
            particle for particle in self._particles.values() if particle.birth_time > scene_time
        )

    @property
    def count(self) -> int:
        """Return the number of stored particles."""
        return len(self._particles)

    def clear(self) -> None:
        """Remove all particles from the store."""
        self._particles.clear()

    def __len__(self) -> int:
        return self.count

    def __iter__(self):
        """Iterate over particles in insertion order."""
        return iter(self._particles.values())
