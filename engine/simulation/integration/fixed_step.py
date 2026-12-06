from dataclasses import dataclass

import numpy as np

from engine.simulation.forces.field import ForceField
from engine.simulation.integration.base import Integrator
from engine.simulation.particle import Particle
from engine.simulation.state import EvaluatedParticle


@dataclass(frozen=True, slots=True)
class FixedStepIntegrator(Integrator):
    """Deterministic semi-implicit Euler particle integrator."""

    time_step: float = 1.0 / 120.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.time_step) or self.time_step <= 0.0:
            raise ValueError("Time step must be finite and positive.")

    def integrate(
        self,
        particle: Particle,
        scene_time: float,
        force_field: ForceField,
    ) -> EvaluatedParticle:
        if not np.isfinite(scene_time) or scene_time < 0.0:
            raise ValueError("Scene time must be finite and non-negative.")

        age = scene_time - particle.birth_time

        if age < 0.0:
            raise ValueError("Cannot integrate a particle before its birth.")

        if age >= particle.lifetime:
            raise ValueError("Cannot integrate an expired particle.")

        position = np.asarray(particle.position, dtype=np.float64).copy()
        velocity = np.asarray(particle.velocity, dtype=np.float64).copy()

        elapsed = 0.0

        while elapsed < age:
            dt = min(self.time_step, age - elapsed)

            current_time = particle.birth_time + elapsed

            current_state = Particle(
                position=position,
                velocity=velocity,
                acceleration=particle.acceleration,
                birth_time=particle.birth_time,
                lifetime=particle.lifetime,
                size=particle.size,
                opacity=particle.opacity,
                seed=particle.seed,
                id=particle.id,
            )

            acceleration = force_field.acceleration(
                current_state,
                current_time,
            )

            velocity += acceleration * dt
            position += velocity * dt

            elapsed += dt

        return EvaluatedParticle(
            id=particle.id,
            position=position,
            velocity=velocity,
            age=age,
            lifetime=particle.lifetime,
            size=particle.size,
            opacity=particle.opacity,
        )
