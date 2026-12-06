import numpy as np
import pytest

from engine.simulation.forces.field import ForceField
from engine.simulation.forces.gravity import Gravity
from engine.simulation.integration.analytical import AnalyticalIntegrator
from engine.simulation.particle import Particle


@pytest.fixture
def integrator():
    return AnalyticalIntegrator()


@pytest.fixture
def particle():
    return Particle(
        position=(0.0, 10.0, 0.0),
        velocity=(2.0, 0.0, 0.0),
        birth_time=0.0,
        lifetime=10.0,
    )


def test_analytical_integrator_at_birth(integrator, particle):
    field = ForceField(forces=[Gravity()])

    result = integrator.integrate(particle, 0.0, field)

    np.testing.assert_allclose(result.position, [0.0, 10.0, 0.0])
    np.testing.assert_allclose(result.velocity, [2.0, 0.0, 0.0])
    assert result.age == 0.0


def test_analytical_integrator_position(integrator, particle):
    field = ForceField(forces=[Gravity()])

    result = integrator.integrate(particle, 1.0, field)

    np.testing.assert_allclose(result.position, [2.0, 5.095, 0.0])
    np.testing.assert_allclose(result.velocity, [2.0, -9.81, 0.0])


def test_analytical_integrator_velocity(integrator, particle):
    field = ForceField(forces=[Gravity()])

    result = integrator.integrate(particle, 2.0, field)

    np.testing.assert_allclose(result.velocity, [2.0, -19.62, 0.0])


def test_analytical_integrator_respects_birth_time(integrator):
    particle = Particle(
        position=(0.0, 0.0, 0.0),
        velocity=(1.0, 0.0, 0.0),
        birth_time=5.0,
        lifetime=10.0,
    )

    result = integrator.integrate(particle, 7.0, ForceField())

    np.testing.assert_allclose(result.position, [2.0, 0.0, 0.0])
    assert result.age == 2.0


def test_analytical_integrator_preserves_particle_properties(
    integrator,
    particle,
):
    result = integrator.integrate(particle, 1.0, ForceField())

    assert result.id == particle.id
    assert result.lifetime == particle.lifetime
    assert result.size == particle.size
    assert result.opacity == particle.opacity


def test_analytical_integrator_supports_out_of_order_evaluation(
    integrator,
    particle,
):
    field = ForceField(forces=[Gravity()])

    first = integrator.integrate(particle, 5.0, field)
    integrator.integrate(particle, 2.0, field)
    third = integrator.integrate(particle, 5.0, field)

    np.testing.assert_array_equal(first.position, third.position)
    np.testing.assert_array_equal(first.velocity, third.velocity)


@pytest.mark.parametrize("scene_time", [-1.0, float("inf"), float("nan")])
def test_analytical_integrator_rejects_invalid_time(
    integrator,
    particle,
    scene_time,
):
    with pytest.raises(ValueError):
        integrator.integrate(particle, scene_time, ForceField())


def test_analytical_integrator_rejects_time_before_birth(integrator):
    particle = Particle(
        position=(0.0, 0.0, 0.0),
        birth_time=5.0,
        lifetime=10.0,
    )

    with pytest.raises(ValueError):
        integrator.integrate(particle, 4.0, ForceField())


def test_analytical_integrator_rejects_expired_particle(
    integrator,
    particle,
):
    with pytest.raises(ValueError):
        integrator.integrate(
            particle,
            particle.birth_time + particle.lifetime,
            ForceField(),
        )


def test_analytical_integrator_rejects_time_or_position_dependent_force(
    integrator,
    particle,
):
    from engine.simulation.forces.wind import Wind

    field = ForceField(forces=[Wind()])

    with pytest.raises(ValueError, match="requires a constant force field"):
        integrator.integrate(particle, 1.0, field)


def test_analytical_integrator_accepts_constant_wind(
    integrator,
    particle,
):
    from engine.simulation.forces.wind import Wind

    field = ForceField(forces=[Wind(strength=2.0, temporal_amplitude=0.0, spatial_amplitude=0.0)])

    result = integrator.integrate(particle, 1.0, field)

    np.testing.assert_allclose(result.velocity, [4.0, 0.0, 0.0])
