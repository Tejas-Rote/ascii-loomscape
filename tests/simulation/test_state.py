from dataclasses import FrozenInstanceError
from typing import Any
from uuid import uuid4

import numpy as np
import pytest

from engine.simulation.state import (
    EvaluatedParticle,
    ParticleSystemState,
)


def create_evaluated_particle(**overrides: Any) -> EvaluatedParticle:
    values: dict[str, Any] = {
        "id": uuid4(),
        "position": (1.0, 2.0, 3.0),
        "velocity": (4.0, 5.0, 6.0),
        "age": 2.0,
        "lifetime": 5.0,
        "size": 1.5,
        "opacity": 0.8,
    }
    values.update(overrides)

    return EvaluatedParticle(**values)


def test_evaluated_particle_creation():
    particle = create_evaluated_particle()

    np.testing.assert_array_equal(particle.position, [1, 2, 3])
    np.testing.assert_array_equal(particle.velocity, [4, 5, 6])

    assert particle.age == 2.0
    assert particle.lifetime == 5.0
    assert particle.size == 1.5
    assert particle.opacity == 0.8


def test_evaluated_particle_normalized_age():
    particle = create_evaluated_particle(age=2.0, lifetime=5.0)

    assert particle.normalized_age == pytest.approx(0.4)


def test_evaluated_particle_normalized_age_is_capped():
    particle = create_evaluated_particle(age=6.0, lifetime=5.0)

    assert particle.normalized_age == 1.0


def test_evaluated_particle_vectors_are_read_only():
    particle = create_evaluated_particle()

    with pytest.raises(ValueError):
        np.asarray(particle.position)[0] = 10.0

    with pytest.raises(ValueError):
        np.asarray(particle.velocity)[0] = 10.0


def test_evaluated_particle_is_frozen():
    particle = create_evaluated_particle()

    with pytest.raises(FrozenInstanceError):
        setattr(particle, "age", 3.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("age", -1.0),
        ("lifetime", 0.0),
        ("lifetime", -1.0),
        ("size", 0.0),
        ("opacity", -0.1),
        ("opacity", 1.1),
    ],
)
def test_evaluated_particle_rejects_invalid_properties(field, value):
    with pytest.raises(ValueError):
        create_evaluated_particle(**{field: value})


@pytest.mark.parametrize(
    "field",
    ["age", "lifetime", "size", "opacity"],
)
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_evaluated_particle_rejects_non_finite_values(field, invalid_value):
    with pytest.raises(ValueError):
        create_evaluated_particle(**{field: invalid_value})


def test_particle_system_state_creation():
    particle = create_evaluated_particle()

    state = ParticleSystemState(
        time=2.0,
        particles=(particle,),
    )

    assert state.time == 2.0
    assert len(state.particles) == 1
    assert state.particles[0] is particle


def test_particle_system_state_accepts_empty_particles():
    state = ParticleSystemState(time=0.0, particles=())

    assert state.time == 0.0
    assert state.particles == ()


def test_particle_system_state_converts_particles_to_tuple():
    particle = create_evaluated_particle()
    particles: list[EvaluatedParticle] = [particle]

    state = ParticleSystemState(
        time=2.0,
        particles=particles,  # type: ignore[arg-type]
    )

    particles.clear()

    assert len(state.particles) == 1
    assert isinstance(state.particles, tuple)


@pytest.mark.parametrize("time", [-1.0, np.nan, np.inf, -np.inf])
def test_particle_system_state_rejects_invalid_time(time):
    with pytest.raises(ValueError):
        ParticleSystemState(time=time, particles=())


def test_particle_system_state_is_frozen():
    state = ParticleSystemState(time=2.0, particles=())

    with pytest.raises(FrozenInstanceError):
        setattr(state, "time", 3.0)
