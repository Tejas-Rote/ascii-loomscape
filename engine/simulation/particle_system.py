from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from engine.simulation.emitter import ParticleEmitter
from engine.simulation.forces.base import Force
from engine.simulation.forces.field import ForceField
from engine.simulation.integration.analytical import AnalyticalIntegrator
from engine.simulation.integration.base import Integrator
from engine.simulation.integration.evaluator import SimulationEvaluator
from engine.simulation.particle import Particle
from engine.simulation.particle_store import ParticleStore
from engine.simulation.space import ParticleSpace
from engine.simulation.state import ParticleSystemState
from engine.simulation.transforms import (
    local_to_world_position,
    local_to_world_vector,
    world_to_local_acceleration,
)

Matrix4 = NDArray[np.float64]


class _LocalSpaceForceAdapter(Force):
    """Evaluate world-space forces for particles stored in local space."""

    def __init__(
        self,
        force_field: ForceField,
        world_matrix: Matrix4,
    ) -> None:
        self._force_field = force_field

        matrix = np.asarray(world_matrix, dtype=np.float64).copy()

        # Validate the matrix through the public transformation utility.
        local_to_world_position((0.0, 0.0, 0.0), matrix)

        self._world_matrix = matrix

    @property
    def is_constant(self) -> bool:
        return self._force_field.is_constant

    def acceleration(
        self,
        particle: Particle,
        scene_time: float,
    ) -> NDArray[np.float64]:
        world_particle = Particle(
            position=local_to_world_position(
                particle.position,
                self._world_matrix,
            ),
            velocity=local_to_world_vector(
                particle.velocity,
                self._world_matrix,
            ),
            acceleration=local_to_world_vector(
                particle.acceleration,
                self._world_matrix,
            ),
            birth_time=particle.birth_time,
            lifetime=particle.lifetime,
            size=particle.size,
            opacity=particle.opacity,
            seed=particle.seed,
            id=particle.id,
        )

        world_acceleration = self._force_field.acceleration(
            world_particle,
            scene_time,
        )

        return world_to_local_acceleration(
            world_acceleration,
            self._world_matrix,
        )


@dataclass(slots=True)
class ParticleSystem:
    """Coordinates particle emission, storage, forces, and integration."""

    emitter: ParticleEmitter
    force_field: ForceField = field(default_factory=ForceField)
    integrator: Integrator = field(default_factory=AnalyticalIntegrator)
    particle_store: ParticleStore = field(default_factory=ParticleStore)

    def __post_init__(self) -> None:
        if not isinstance(self.emitter, ParticleEmitter):
            raise TypeError("emitter must be a ParticleEmitter")

        if not isinstance(self.force_field, ForceField):
            raise TypeError("force_field must be a ForceField")

        if not isinstance(self.integrator, Integrator):
            raise TypeError("integrator must be an Integrator")

        if not isinstance(self.particle_store, ParticleStore):
            raise TypeError("particle_store must be a ParticleStore")

    def emit_until(self, scene_time: float) -> tuple[Particle, ...]:
        """Generate and store particles emitted up to a timestamp."""
        emitted = self.emitter.emit_until(scene_time)

        for particle in emitted:
            if self.particle_store.get(particle.id) is None:
                self.particle_store.add(particle)

        return emitted

    def _build_evaluation_store(self, scene_time: float) -> ParticleStore:
        """Build a temporary store without mutating persistent state."""
        particles_by_id = {
            particle.id: particle for particle in self.emitter.emit_until(scene_time)
        }

        # Include explicitly registered particles as well.
        for particle in self.particle_store:
            particles_by_id.setdefault(particle.id, particle)

        evaluation_store = ParticleStore()

        # Stable ordering independent of previous evaluation history.
        ordered_particles = sorted(
            particles_by_id.values(),
            key=lambda particle: (particle.birth_time, str(particle.id)),
        )

        for particle in ordered_particles:
            evaluation_store.add(particle)

        return evaluation_store

    def evaluate(
        self,
        scene_time: float,
        world_matrix: Matrix4 | None = None,
    ) -> ParticleSystemState:
        """Evaluate the system at an absolute scene timestamp.

        Local-space particles are integrated in local coordinates.
        Their force field is evaluated in world coordinates and converted
        back into local coordinates.

        The supplied world matrix is treated as constant over the
        simulated particle lifetime in this version.
        """
        evaluation_store = self._build_evaluation_store(scene_time)

        evaluation_force_field = self.force_field

        if self.emitter.space is ParticleSpace.LOCAL:
            matrix = (
                np.eye(4, dtype=np.float64)
                if world_matrix is None
                else np.asarray(world_matrix, dtype=np.float64)
            )

            adapter = _LocalSpaceForceAdapter(
                self.force_field,
                matrix,
            )

            evaluation_force_field = ForceField(forces=[adapter])

        evaluator = SimulationEvaluator(
            particle_store=evaluation_store,
            force_field=evaluation_force_field,
            integrator=self.integrator,
        )

        return evaluator.evaluate(scene_time)
