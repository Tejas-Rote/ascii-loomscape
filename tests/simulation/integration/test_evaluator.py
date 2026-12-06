import numpy as np
import pytest

from engine.simulation.forces.field import ForceField
from engine.simulation.forces.gravity import Gravity
from engine.simulation.forces.wind import Wind
from engine.simulation.integration.analytical import AnalyticalIntegrator
from engine.simulation.integration.evaluator import SimulationEvaluator
from engine.simulation.integration.fixed_step import FixedStepIntegrator
from engine.simulation.particle import Particle
from engine.simulation.particle_store import ParticleStore


@pytest.fixture
def particle_store():
    store = ParticleStore()

    store.add(
        Particle(
            position=(0.0, 10.0, 0.0),
            velocity=(1.0, 0.0, 0.0),
            birth_time=0.0,
            lifetime=5.0,
        )
    )

    store.add(
        Particle(
            position=(10.0, 0.0, 0.0),
            velocity=(0.0, 1.0, 0.0),
            birth_time=2.0,
            lifetime=5.0,
        )
    )

    return store


def test_evaluator_returns_particle_system_state(particle_store):
    evaluator = SimulationEvaluator(
        particle_store=particle_store,
        force_field=ForceField(),
        integrator=AnalyticalIntegrator(),
    )

    result = evaluator.evaluate(1.0)

    assert result.time == 1.0
    assert len(result.particles) == 1


def test_evaluator_includes_only_active_particles(particle_store):
    evaluator = SimulationEvaluator(
        particle_store=particle_store,
        force_field=ForceField(),
        integrator=AnalyticalIntegrator(),
    )

    result = evaluator.evaluate(3.0)

    assert len(result.particles) == 2


def test_evaluator_excludes_particles_before_birth(particle_store):
    evaluator = SimulationEvaluator(
        particle_store=particle_store,
        force_field=ForceField(),
        integrator=AnalyticalIntegrator(),
    )

    result = evaluator.evaluate(1.0)

    assert len(result.particles) == 1
    assert result.particles[0].age == 1.0


def test_evaluator_excludes_expired_particles(particle_store):
    evaluator = SimulationEvaluator(
        particle_store=particle_store,
        force_field=ForceField(),
        integrator=AnalyticalIntegrator(),
    )

    result = evaluator.evaluate(6.0)

    assert len(result.particles) == 1
    assert result.particles[0].age == 4.0


def test_evaluator_returns_empty_state_when_no_particles_are_alive():
    store = ParticleStore()

    store.add(
        Particle(
            position=(0.0, 0.0, 0.0),
            birth_time=0.0,
            lifetime=1.0,
        )
    )

    evaluator = SimulationEvaluator(
        particle_store=store,
        force_field=ForceField(),
        integrator=AnalyticalIntegrator(),
    )

    result = evaluator.evaluate(2.0)

    assert len(result.particles) == 0


def test_evaluator_uses_analytical_integrator(particle_store):
    evaluator = SimulationEvaluator(
        particle_store=particle_store,
        force_field=ForceField(forces=[Gravity()]),
        integrator=AnalyticalIntegrator(),
    )

    result = evaluator.evaluate(1.0)

    particle = result.particles[0]

    np.testing.assert_allclose(particle.position, [1.0, 5.095, 0.0])
    np.testing.assert_allclose(particle.velocity, [1.0, -9.81, 0.0])


def test_evaluator_uses_fixed_step_integrator(particle_store):
    wind = Wind(
        direction=(1.0, 0.0, 0.0),
        strength=2.0,
        temporal_amplitude=0.0,
        spatial_amplitude=0.0,
    )

    evaluator = SimulationEvaluator(
        particle_store=particle_store,
        force_field=ForceField(forces=[wind]),
        integrator=FixedStepIntegrator(time_step=0.01),
    )

    result = evaluator.evaluate(1.0)

    assert result.particles[0].position[0] > 1.0


def test_evaluator_supports_out_of_order_evaluation(particle_store):
    evaluator = SimulationEvaluator(
        particle_store=particle_store,
        force_field=ForceField(forces=[Gravity(), Wind()]),
        integrator=FixedStepIntegrator(time_step=0.01),
    )

    first = evaluator.evaluate(3.0)
    evaluator.evaluate(1.0)
    third = evaluator.evaluate(3.0)

    assert len(first.particles) == len(third.particles)

    for first_particle, third_particle in zip(
        first.particles,
        third.particles,
        strict=True,
    ):
        assert first_particle.id == third_particle.id
        np.testing.assert_array_equal(
            first_particle.position,
            third_particle.position,
        )
        np.testing.assert_array_equal(
            first_particle.velocity,
            third_particle.velocity,
        )


@pytest.mark.parametrize(
    "scene_time",
    [-1.0, float("inf"), float("nan")],
)
def test_evaluator_rejects_invalid_scene_time(particle_store, scene_time):
    evaluator = SimulationEvaluator(
        particle_store=particle_store,
        force_field=ForceField(),
        integrator=AnalyticalIntegrator(),
    )

    with pytest.raises(ValueError):
        evaluator.evaluate(scene_time)


def test_evaluator_does_not_modify_particle_store(particle_store):
    original_particles = tuple(particle_store)

    evaluator = SimulationEvaluator(
        particle_store=particle_store,
        force_field=ForceField(forces=[Gravity()]),
        integrator=AnalyticalIntegrator(),
    )

    evaluator.evaluate(2.0)

    assert tuple(particle_store) == original_particles
