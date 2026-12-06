import numpy as np

from engine.simulation.forces.field import ForceField
from engine.simulation.forces.gravity import Gravity
from engine.simulation.forces.wind import Wind
from engine.simulation.integration.analytical import AnalyticalIntegrator
from engine.simulation.integration.evaluator import SimulationEvaluator
from engine.simulation.integration.fixed_step import FixedStepIntegrator
from engine.simulation.particle import Particle
from engine.simulation.particle_store import ParticleStore


def make_particle(
    *,
    position=(0.0, 10.0, 0.0),
    velocity=(2.0, 0.0, 0.0),
    birth_time=0.0,
    lifetime=10.0,
):
    return Particle(
        position=position,
        velocity=velocity,
        birth_time=birth_time,
        lifetime=lifetime,
    )


def make_evaluator(particles, force_field, integrator):
    store = ParticleStore()

    for particle in particles:
        store.add(particle)

    return SimulationEvaluator(
        particle_store=store,
        force_field=force_field,
        integrator=integrator,
    )


def test_analytical_gravity_matches_equations_of_motion():
    particle = make_particle()
    gravity = ForceField(forces=[Gravity()])
    integrator = AnalyticalIntegrator()

    time = 2.0
    result = integrator.integrate(particle, time, gravity)

    expected_position = (
        np.asarray(particle.position)
        + np.asarray(particle.velocity) * time
        + 0.5 * np.array([0.0, -9.81, 0.0]) * time**2
    )

    expected_velocity = np.asarray(particle.velocity) + np.array([0.0, -9.81, 0.0]) * time

    np.testing.assert_allclose(result.position, expected_position)
    np.testing.assert_allclose(result.velocity, expected_velocity)


def test_fixed_step_converges_towards_analytical_gravity():
    particle = make_particle()
    field = ForceField(forces=[Gravity()])

    analytical = AnalyticalIntegrator().integrate(
        particle,
        2.0,
        field,
    )

    coarse = FixedStepIntegrator(time_step=0.1).integrate(
        particle,
        2.0,
        field,
    )

    fine = FixedStepIntegrator(time_step=0.01).integrate(
        particle,
        2.0,
        field,
    )

    coarse_position = np.asarray(coarse.position, dtype=np.float64)
    fine_position = np.asarray(fine.position, dtype=np.float64)
    analytical_position = np.asarray(
        analytical.position,
        dtype=np.float64,
    )

    coarse_error = np.linalg.norm(coarse_position - analytical_position)
    fine_error = np.linalg.norm(fine_position - analytical_position)
    assert fine_error < coarse_error


def test_time_dependent_wind_changes_trajectory():
    particle = make_particle()

    wind = Wind(
        direction=(1.0, 0.0, 0.0),
        strength=2.0,
        temporal_amplitude=0.8,
        temporal_frequency=0.5,
        spatial_amplitude=0.0,
    )

    evaluator = make_evaluator(
        [particle],
        ForceField(forces=[wind]),
        FixedStepIntegrator(time_step=0.01),
    )

    result = evaluator.evaluate(2.0).particles[0]

    assert result.position[0] > particle.position[0]
    assert result.velocity[0] > particle.velocity[0]


def test_position_dependent_wind_changes_trajectory():
    particle = make_particle()

    wind = Wind(
        direction=(1.0, 0.0, 0.0),
        strength=1.0,
        temporal_amplitude=0.0,
        spatial_amplitude=0.5,
        spatial_frequency=0.5,
    )

    evaluator = make_evaluator(
        [particle],
        ForceField(forces=[wind]),
        FixedStepIntegrator(time_step=0.01),
    )

    result = evaluator.evaluate(2.0).particles[0]

    assert result.position[0] > particle.position[0]
    assert result.velocity[0] > particle.velocity[0]


def test_evaluation_order_does_not_change_results():
    particle = make_particle()

    evaluator = make_evaluator(
        [particle],
        ForceField(forces=[Gravity(), Wind()]),
        FixedStepIntegrator(time_step=0.01),
    )

    first_at_3 = evaluator.evaluate(3.0).particles[0]
    first_at_1 = evaluator.evaluate(1.0).particles[0]
    first_at_5 = evaluator.evaluate(5.0).particles[0]

    second_at_5 = evaluator.evaluate(5.0).particles[0]
    second_at_3 = evaluator.evaluate(3.0).particles[0]
    second_at_1 = evaluator.evaluate(1.0).particles[0]

    for first, second in (
        (first_at_1, second_at_1),
        (first_at_3, second_at_3),
        (first_at_5, second_at_5),
    ):
        np.testing.assert_array_equal(first.position, second.position)
        np.testing.assert_array_equal(first.velocity, second.velocity)


def test_particle_birth_and_expiration_boundaries():
    particle = make_particle(
        birth_time=2.0,
        lifetime=3.0,
    )

    evaluator = make_evaluator(
        [particle],
        ForceField(),
        AnalyticalIntegrator(),
    )

    assert len(evaluator.evaluate(1.99).particles) == 0
    assert len(evaluator.evaluate(2.0).particles) == 1
    assert len(evaluator.evaluate(4.99).particles) == 1
    assert len(evaluator.evaluate(5.0).particles) == 0


def test_evaluation_does_not_mutate_original_particle():
    particle = make_particle()
    original_position = np.asarray(particle.position).copy()
    original_velocity = np.asarray(particle.velocity).copy()

    evaluator = make_evaluator(
        [particle],
        ForceField(forces=[Gravity()]),
        FixedStepIntegrator(time_step=0.01),
    )

    evaluator.evaluate(5.0)

    np.testing.assert_array_equal(particle.position, original_position)
    np.testing.assert_array_equal(particle.velocity, original_velocity)


def test_evaluation_does_not_mutate_particle_store():
    particles = [
        make_particle(),
        make_particle(position=(10.0, 0.0, 0.0)),
    ]

    evaluator = make_evaluator(
        particles,
        ForceField(forces=[Gravity()]),
        FixedStepIntegrator(time_step=0.01),
    )

    original_particles = tuple(evaluator.particle_store)

    evaluator.evaluate(3.0)

    assert tuple(evaluator.particle_store) == original_particles


def test_analytical_and_fixed_step_agree_without_acceleration():
    particle = make_particle()

    field = ForceField()

    analytical = AnalyticalIntegrator().integrate(
        particle,
        3.0,
        field,
    )

    numerical = FixedStepIntegrator(time_step=0.01).integrate(
        particle,
        3.0,
        field,
    )

    np.testing.assert_allclose(
        numerical.position,
        analytical.position,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        numerical.velocity,
        analytical.velocity,
        atol=1e-10,
    )
