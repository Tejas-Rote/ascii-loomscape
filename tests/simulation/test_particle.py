from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from engine.simulation.particle import Particle


def test_particle_creation():
    particle = Particle(
        position=(1.0, 2.0, 3.0),
        birth_time=0.0,
        lifetime=5.0,
    )

    np.testing.assert_array_equal(particle.position, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(particle.velocity, [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(particle.acceleration, [0.0, 0.0, 0.0])

    assert particle.birth_time == 0.0
    assert particle.lifetime == 5.0
    assert particle.size == 1.0
    assert particle.opacity == 1.0
    assert particle.seed is None


def test_particle_has_unique_id():
    first = Particle(position=(0, 0, 0), birth_time=0, lifetime=2)
    second = Particle(position=(0, 0, 0), birth_time=0, lifetime=2)

    assert first.id != second.id


def test_particle_accepts_initial_velocity_and_acceleration():
    particle = Particle(
        position=(1, 2, 3),
        velocity=(4, 5, 6),
        acceleration=(0, -9.81, 0),
        birth_time=1.0,
        lifetime=3.0,
    )

    np.testing.assert_array_equal(particle.velocity, [4, 5, 6])
    np.testing.assert_array_equal(particle.acceleration, [0, -9.81, 0])


def test_particle_accepts_custom_properties():
    particle = Particle(
        position=(0, 0, 0),
        birth_time=2.0,
        lifetime=4.0,
        size=2.5,
        opacity=0.6,
        seed=42,
    )

    assert particle.size == 2.5
    assert particle.opacity == 0.6
    assert particle.seed == 42


@pytest.mark.parametrize(
    "position",
    [
        (1.0, 2.0),
        (1.0, 2.0, 3.0, 4.0),
    ],
)
def test_particle_rejects_invalid_position_shape(position):
    with pytest.raises(ValueError):
        Particle(position=position, birth_time=0, lifetime=1)


@pytest.mark.parametrize(
    "field",
    ["position", "velocity", "acceleration"],
)
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_particle_rejects_non_finite_vectors(field, invalid_value):
    kwargs: dict[str, Any] = {
        "position": (0.0, 0.0, 0.0),
        "birth_time": 0.0,
        "lifetime": 1.0,
    }
    kwargs[field] = (invalid_value, 0.0, 0.0)

    with pytest.raises(ValueError):
        Particle(**kwargs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("birth_time", -1.0),
        ("lifetime", 0.0),
        ("lifetime", -1.0),
        ("size", 0.0),
        ("size", -1.0),
        ("opacity", -0.1),
        ("opacity", 1.1),
    ],
)
def test_particle_rejects_invalid_properties(field, value):
    kwargs: dict[str, Any] = {
        "position": (0.0, 0.0, 0.0),
        "birth_time": 0.0,
        "lifetime": 1.0,
    }
    kwargs[field] = value

    with pytest.raises(ValueError):
        Particle(**kwargs)


@pytest.mark.parametrize(
    "field",
    ["birth_time", "lifetime", "size", "opacity"],
)
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_particle_rejects_non_finite_scalar_properties(field, invalid_value):
    kwargs: dict[str, Any] = {
        "position": (0.0, 0.0, 0.0),
        "birth_time": 0.0,
        "lifetime": 1.0,
    }
    kwargs[field] = invalid_value

    with pytest.raises(ValueError):
        Particle(**kwargs)


def test_particle_rejects_non_integer_seed():
    invalid_seed: Any = 1.5

    with pytest.raises(ValueError):
        Particle(
            position=(0, 0, 0),
            birth_time=0,
            lifetime=1,
            seed=invalid_seed,
        )


def test_particle_vectors_are_read_only():
    particle = Particle(
        position=(1, 2, 3),
        birth_time=0,
        lifetime=1,
    )

    with pytest.raises(ValueError):
        np.asarray(particle.position)[0] = 10.0

    with pytest.raises(ValueError):
        np.asarray(particle.velocity)[0] = 10.0

    with pytest.raises(ValueError):
        np.asarray(particle.acceleration)[0] = 10.0


def test_particle_vectors_do_not_share_memory_with_input():
    position = np.array([1.0, 2.0, 3.0])

    particle = Particle(
        position=position,
        birth_time=0,
        lifetime=1,
    )

    position[0] = 100.0

    assert particle.position[0] == 1.0


def test_particle_is_frozen():
    particle = Particle(
        position=(0, 0, 0),
        birth_time=0,
        lifetime=1,
    )

    with pytest.raises(FrozenInstanceError):
        setattr(particle, "birth_time", 5.0)
