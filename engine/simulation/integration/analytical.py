import numpy as np

from engine.simulation.forces.field import ForceField
from engine.simulation.integration.base import Integrator
from engine.simulation.particle import Particle
from engine.simulation.state import EvaluatedParticle


class AnalyticalIntegrator(Integrator):
    """Closed-form integration for constant acceleration."""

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

        if not force_field.is_constant:
            raise ValueError(
                "AnalyticalIntegrator requires a constant force field. "
                "Use FixedStepIntegrator for time- or position-dependent forces."
            )

        acceleration = np.asarray(
            force_field.acceleration(particle, particle.birth_time),
            dtype=np.float64,
        )

        position_0 = np.asarray(particle.position, dtype=np.float64)
        velocity_0 = np.asarray(particle.velocity, dtype=np.float64)

        position = position_0 + velocity_0 * age + 0.5 * acceleration * age**2

        velocity = velocity_0 + acceleration * age

        return EvaluatedParticle(
            id=particle.id,
            position=position,
            velocity=velocity,
            age=age,
            lifetime=particle.lifetime,
            size=particle.size,
            opacity=particle.opacity,
        )
