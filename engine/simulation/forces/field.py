from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from engine.simulation.forces.base import Force, validate_scene_time
from engine.simulation.particle import Particle

Vector3 = NDArray[np.float64]


@dataclass(slots=True)
class ForceField:
    """Ordered collection of forces evaluated together."""

    forces: list[Force] = field(default_factory=list)

    def __post_init__(self) -> None:
        initial_forces = tuple(self.forces)
        self.forces = []

        for force in initial_forces:
            self.add(force)

    def add(self, force: Force) -> None:
        """Register a force."""
        if not isinstance(force, Force):
            raise TypeError("Force field only accepts Force instances.")

        if any(existing is force for existing in self.forces):
            raise ValueError("This force instance is already registered.")

        self.forces.append(force)

    def remove(self, force: Force) -> bool:
        """Remove a registered force by identity."""
        for index, existing in enumerate(self.forces):
            if existing is force:
                del self.forces[index]
                return True

        return False

    def acceleration(
        self,
        particle: Particle,
        scene_time: float,
    ) -> Vector3:
        """Calculate the combined acceleration from all registered forces."""
        validate_scene_time(scene_time)

        total = np.zeros(3, dtype=np.float64)

        for force in self.forces:
            contribution = np.asarray(
                force.acceleration(particle, scene_time),
                dtype=np.float64,
            )

            if contribution.shape != (3,):
                raise ValueError("Force acceleration must have exactly three components.")

            if not np.all(np.isfinite(contribution)):
                raise ValueError("Force acceleration must contain finite values.")

            total += contribution

        return total

    @property
    def is_constant(self) -> bool:
        """Whether every registered force contributes constant acceleration."""
        return all(force.is_constant for force in self.forces)

    def clear(self) -> None:
        """Remove all registered forces."""
        self.forces.clear()

    def __len__(self) -> int:
        return len(self.forces)

    def __iter__(self):
        return iter(self.forces)
