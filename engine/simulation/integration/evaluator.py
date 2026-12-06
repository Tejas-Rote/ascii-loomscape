from dataclasses import dataclass

import numpy as np

from engine.simulation.forces.field import ForceField
from engine.simulation.integration.base import Integrator
from engine.simulation.lifecycle import is_alive
from engine.simulation.particle_store import ParticleStore
from engine.simulation.state import ParticleSystemState


@dataclass(frozen=True, slots=True)
class SimulationEvaluator:
    """Evaluate particle system states at arbitrary scene timestamps."""

    particle_store: ParticleStore
    force_field: ForceField
    integrator: Integrator

    def evaluate(self, scene_time: float) -> ParticleSystemState:
        """Evaluate all active particles at an absolute scene timestamp."""
        if not np.isfinite(scene_time) or scene_time < 0.0:
            raise ValueError("Scene time must be finite and non-negative.")

        evaluated_particles = []

        for particle in self.particle_store:
            if not is_alive(particle, scene_time):
                continue

            evaluated = self.integrator.integrate(
                particle=particle,
                scene_time=scene_time,
                force_field=self.force_field,
            )

            evaluated_particles.append(evaluated)

        return ParticleSystemState(
            time=scene_time,
            particles=tuple(evaluated_particles),
        )
