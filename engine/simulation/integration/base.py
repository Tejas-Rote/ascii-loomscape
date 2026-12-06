from abc import ABC, abstractmethod

from engine.simulation.forces.field import ForceField
from engine.simulation.particle import Particle
from engine.simulation.state import EvaluatedParticle


class Integrator(ABC):
    """Base interface for particle integration strategies."""

    @abstractmethod
    def integrate(
        self,
        particle: Particle,
        scene_time: float,
        force_field: ForceField,
    ) -> EvaluatedParticle:
        """Evaluate a particle's state at an absolute scene timestamp."""
        raise NotImplementedError
