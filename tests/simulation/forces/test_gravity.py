import numpy as np
import pytest

from engine.simulation.forces.gravity import Gravity
from engine.simulation.particle import Particle


@pytest.fixture
def particle():
    return Particle(
        position=(1.0, 2.0, 3.0),
        velocity=(0.0, 0.0, 0.0),
        birth_time=0.0,
        lifetime=10.0,
    )


def test_gravity_uses_default_acceleration(particle):
    gravity = Gravity()

    result = gravity.acceleration(particle, 0.0)

    np.testing.assert_array_equal(result, [0.0, -9.81, 0.0])


def test_gravity_accepts_custom_acceleration(particle):
    gravity = Gravity(acceleration_vector=(0.0, -3.0, 0.0))

    result = gravity.acceleration(particle, 0.0)

    np.testing.assert_array_equal(result, [0.0, -3.0, 0.0])


def test_gravity_is_independent_of_scene_time(particle):
    gravity = Gravity()

    first = gravity.acceleration(particle, 0.0)
    second = gravity.acceleration(particle, 5.0)

    np.testing.assert_array_equal(first, second)


def test_gravity_is_independent_of_particle_position():
    gravity = Gravity()

    first_particle = Particle(
        position=(0.0, 0.0, 0.0),
        birth_time=0.0,
        lifetime=10.0,
    )

    second_particle = Particle(
        position=(100.0, 50.0, -20.0),
        birth_time=0.0,
        lifetime=10.0,
    )

    first = gravity.acceleration(first_particle, 1.0)
    second = gravity.acceleration(second_particle, 1.0)

    np.testing.assert_array_equal(first, second)


def test_gravity_returns_independent_array(particle):
    gravity = Gravity()

    first = gravity.acceleration(particle, 0.0)
    first[1] = 0.0

    second = gravity.acceleration(particle, 0.0)

    np.testing.assert_array_equal(second, [0.0, -9.81, 0.0])


def test_gravity_rejects_invalid_scene_time(particle):
    gravity = Gravity()

    with pytest.raises(ValueError):
        gravity.acceleration(particle, -1.0)


@pytest.mark.parametrize(
    "acceleration",
    [
        (1.0, 2.0),
        (1.0, 2.0, float("nan")),
        (1.0, float("inf"), 3.0),
    ],
)
def test_gravity_rejects_invalid_acceleration(acceleration):
    with pytest.raises(ValueError):
        Gravity(acceleration_vector=acceleration)


def test_gravity_acceleration_vector_is_read_only():
    gravity = Gravity()

    with pytest.raises(ValueError):
        gravity.acceleration_vector[1] = 0.0  # type: ignore[index]
