import numpy as np
import pytest

from engine.simulation.forces.wind import Wind
from engine.simulation.particle import Particle


@pytest.fixture
def particle():
    return Particle(
        position=(1.0, 2.0, 3.0),
        velocity=(0.0, 0.0, 0.0),
        birth_time=0.0,
        lifetime=10.0,
    )


def test_wind_uses_default_configuration(particle):
    wind = Wind(
        temporal_amplitude=0.0,
        spatial_amplitude=0.0,
    )

    result = wind.acceleration(particle, 0.0)

    np.testing.assert_allclose(result, [1.0, 0.0, 0.0])


def test_wind_normalizes_direction(particle):
    wind = Wind(
        direction=(2.0, 0.0, 0.0),
        strength=3.0,
        temporal_amplitude=0.0,
        spatial_amplitude=0.0,
    )

    result = wind.acceleration(particle, 0.0)

    np.testing.assert_allclose(result, [3.0, 0.0, 0.0])


def test_wind_respects_strength(particle):
    wind = Wind(
        direction=(1.0, 0.0, 0.0),
        strength=5.0,
        temporal_amplitude=0.0,
        spatial_amplitude=0.0,
    )

    result = wind.acceleration(particle, 2.0)

    np.testing.assert_allclose(result, [5.0, 0.0, 0.0])


def test_wind_temporal_variation(particle):
    wind = Wind(
        direction=(1.0, 0.0, 0.0),
        strength=1.0,
        temporal_amplitude=0.5,
        temporal_frequency=0.25,
        spatial_amplitude=0.0,
    )

    at_zero = wind.acceleration(particle, 0.0)
    at_quarter_period = wind.acceleration(particle, 1.0)

    np.testing.assert_allclose(at_zero, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(at_quarter_period, [1.5, 0.0, 0.0])


def test_wind_spatial_variation():
    wind = Wind(
        direction=(1.0, 0.0, 0.0),
        strength=1.0,
        temporal_amplitude=0.0,
        spatial_amplitude=0.5,
        spatial_frequency=np.pi / 2.0,
    )

    first_particle = Particle(
        position=(0.0, 0.0, 0.0),
        birth_time=0.0,
        lifetime=10.0,
    )

    second_particle = Particle(
        position=(1.0, 0.0, 0.0),
        birth_time=0.0,
        lifetime=10.0,
    )

    first = wind.acceleration(first_particle, 0.0)
    second = wind.acceleration(second_particle, 0.0)

    np.testing.assert_allclose(first, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(second, [1.5, 0.0, 0.0])


def test_wind_is_deterministic(particle):
    wind = Wind()

    first = wind.acceleration(particle, 3.5)
    second = wind.acceleration(particle, 3.5)

    np.testing.assert_array_equal(first, second)


def test_wind_supports_out_of_order_evaluation(particle):
    wind = Wind()

    first = wind.acceleration(particle, 5.0)
    wind.acceleration(particle, 2.0)
    third = wind.acceleration(particle, 5.0)

    np.testing.assert_array_equal(first, third)


def test_wind_returns_independent_arrays(particle):
    wind = Wind(
        temporal_amplitude=0.0,
        spatial_amplitude=0.0,
    )

    first = wind.acceleration(particle, 0.0)
    first[0] = 100.0

    second = wind.acceleration(particle, 0.0)

    np.testing.assert_allclose(second, [1.0, 0.0, 0.0])


def test_wind_rejects_zero_direction():
    with pytest.raises(ValueError):
        Wind(direction=(0.0, 0.0, 0.0))


@pytest.mark.parametrize(
    "configuration",
    [
        {"strength": -1.0},
        {"temporal_amplitude": -0.1},
        {"spatial_amplitude": -0.1},
        {"temporal_frequency": -1.0},
        {"spatial_frequency": -1.0},
        {"strength": float("nan")},
        {"temporal_amplitude": float("inf")},
    ],
)
def test_wind_rejects_invalid_configuration(configuration):
    with pytest.raises(ValueError):
        Wind(**configuration)


def test_wind_rejects_invalid_scene_time(particle):
    wind = Wind()

    with pytest.raises(ValueError):
        wind.acceleration(particle, -1.0)


def test_wind_direction_is_read_only():
    wind = Wind()

    with pytest.raises(ValueError):
        wind.direction[0] = 0.0  # type: ignore[index]
