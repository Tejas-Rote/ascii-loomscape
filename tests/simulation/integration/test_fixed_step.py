import numpy as np
import pytest

from engine.simulation.forces.field import ForceField
from engine.simulation.forces.gravity import Gravity
from engine.simulation.forces.wind import Wind
from engine.simulation.integration.fixed_step import FixedStepIntegrator
from engine.simulation.particle import Particle


@pytest.fixture
def particle():
    return Particle(
        position=(0.0, 10.0, 0.0),
        velocity=(2.0, 0.0, 0.0),
        birth_time=0.0,
        lifetime=10.0,
    )


def test_fixed_step_integrator_at_birth(particle):
    integrator = FixedStepIntegrator()

    result = integrator.integrate(particle, 0.0, ForceField())

    np.testing.assert_array_equal(result.position, particle.position)
    np.testing.assert_array_equal(result.velocity, particle.velocity)
    assert result.age == 0.0


def test_fixed_step_integrator_uses_configured_time_step():
    integrator = FixedStepIntegrator(time_step=0.01)

    assert integrator.time_step == 0.01


def test_fixed_step_integrator_with_gravity(particle):
    integrator = FixedStepIntegrator(time_step=0.01)
    field = ForceField(forces=[Gravity()])

    result = integrator.integrate(particle, 1.0, field)

    assert result.position[1] < particle.position[1]
    assert result.velocity[1] < 0.0


def test_fixed_step_integrator_with_wind(particle):
    integrator = FixedStepIntegrator(time_step=0.01)

    wind = Wind(
        direction=(1.0, 0.0, 0.0),
        strength=2.0,
        temporal_amplitude=0.0,
        spatial_amplitude=0.0,
    )

    result = integrator.integrate(
        particle,
        1.0,
        ForceField(forces=[wind]),
    )

    assert result.velocity[0] > particle.velocity[0]
    assert result.position[0] > particle.position[0]


def test_fixed_step_integrator_combines_gravity_and_wind(particle):
    integrator = FixedStepIntegrator(time_step=0.01)

    field = ForceField(
        forces=[
            Gravity(),
            Wind(
                direction=(1.0, 0.0, 0.0),
                strength=2.0,
                temporal_amplitude=0.0,
                spatial_amplitude=0.0,
            ),
        ]
    )

    result = integrator.integrate(particle, 1.0, field)

    assert result.velocity[0] > particle.velocity[0]
    assert result.velocity[1] < particle.velocity[1]


def test_fixed_step_integrator_supports_birth_time():
    particle = Particle(
        position=(0.0, 0.0, 0.0),
        velocity=(1.0, 0.0, 0.0),
        birth_time=5.0,
        lifetime=10.0,
    )

    integrator = FixedStepIntegrator(time_step=0.1)

    result = integrator.integrate(particle, 7.0, ForceField())

    np.testing.assert_allclose(result.position, [2.0, 0.0, 0.0])
    assert result.age == 2.0


def test_fixed_step_integrator_supports_partial_final_step():
    particle = Particle(
        position=(0.0, 0.0, 0.0),
        velocity=(1.0, 0.0, 0.0),
        birth_time=0.0,
        lifetime=10.0,
    )

    integrator = FixedStepIntegrator(time_step=0.3)

    result = integrator.integrate(particle, 1.0, ForceField())

    np.testing.assert_allclose(result.position, [1.0, 0.0, 0.0])


def test_fixed_step_integrator_is_deterministic(particle):
    integrator = FixedStepIntegrator(time_step=0.01)
    field = ForceField(forces=[Gravity(), Wind()])

    first = integrator.integrate(particle, 2.0, field)
    second = integrator.integrate(particle, 2.0, field)

    np.testing.assert_array_equal(first.position, second.position)
    np.testing.assert_array_equal(first.velocity, second.velocity)


def test_fixed_step_integrator_supports_out_of_order_evaluation(particle):
    integrator = FixedStepIntegrator(time_step=0.01)
    field = ForceField(forces=[Gravity(), Wind()])

    first = integrator.integrate(particle, 2.0, field)
    integrator.integrate(particle, 1.0, field)
    third = integrator.integrate(particle, 2.0, field)

    np.testing.assert_array_equal(first.position, third.position)
    np.testing.assert_array_equal(first.velocity, third.velocity)


@pytest.mark.parametrize(
    "time_step",
    [0.0, -0.1, float("inf"), float("nan")],
)
def test_fixed_step_integrator_rejects_invalid_time_step(time_step):
    with pytest.raises(ValueError):
        FixedStepIntegrator(time_step=time_step)


@pytest.mark.parametrize(
    "scene_time",
    [-1.0, float("inf"), float("nan")],
)
def test_fixed_step_integrator_rejects_invalid_scene_time(
    particle,
    scene_time,
):
    integrator = FixedStepIntegrator()

    with pytest.raises(ValueError):
        integrator.integrate(particle, scene_time, ForceField())


def test_fixed_step_integrator_rejects_time_before_birth():
    particle = Particle(
        position=(0.0, 0.0, 0.0),
        birth_time=5.0,
        lifetime=10.0,
    )

    integrator = FixedStepIntegrator()

    with pytest.raises(ValueError):
        integrator.integrate(particle, 4.0, ForceField())


def test_fixed_step_integrator_rejects_expired_particle(particle):
    integrator = FixedStepIntegrator()

    with pytest.raises(ValueError):
        integrator.integrate(
            particle,
            particle.birth_time + particle.lifetime,
            ForceField(),
        )
