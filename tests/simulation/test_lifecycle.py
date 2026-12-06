import numpy as np
import pytest

from engine.simulation.lifecycle import (
    age_at,
    is_alive,
    normalized_age_at,
    remaining_lifetime,
)
from engine.simulation.particle import Particle


@pytest.fixture
def particle() -> Particle:
    return Particle(
        position=(0.0, 0.0, 0.0),
        birth_time=2.0,
        lifetime=5.0,
    )


# --------------------------------------------------
# Alive / expired checks
# --------------------------------------------------


def test_particle_is_not_alive_before_birth(particle):
    assert not is_alive(particle, 1.0)


def test_particle_is_alive_at_birth(particle):
    assert is_alive(particle, 2.0)


def test_particle_is_alive_during_lifetime(particle):
    assert is_alive(particle, 4.0)


def test_particle_is_not_alive_at_expiration(particle):
    assert not is_alive(particle, 7.0)


def test_particle_is_not_alive_after_expiration(particle):
    assert not is_alive(particle, 8.0)


# --------------------------------------------------
# Age calculation
# --------------------------------------------------


def test_particle_age_before_birth_is_none(particle):
    assert age_at(particle, 1.0) is None


def test_particle_age_at_birth_is_zero(particle):
    assert age_at(particle, 2.0) == 0.0


def test_particle_age_during_lifetime(particle):
    assert age_at(particle, 3.5) == pytest.approx(1.5)


def test_particle_age_at_expiration(particle):
    assert age_at(particle, 7.0) == pytest.approx(5.0)


def test_particle_age_after_expiration(particle):
    assert age_at(particle, 8.0) == pytest.approx(6.0)


# --------------------------------------------------
# Normalized age
# --------------------------------------------------


def test_normalized_age_before_birth_is_none(particle):
    assert normalized_age_at(particle, 1.0) is None


def test_normalized_age_at_birth_is_zero(particle):
    assert normalized_age_at(particle, 2.0) == 0.0


def test_normalized_age_during_lifetime(particle):
    assert normalized_age_at(particle, 3.0) == pytest.approx(0.2)


def test_normalized_age_at_expiration_is_one(particle):
    assert normalized_age_at(particle, 7.0) == 1.0


def test_normalized_age_after_expiration_is_capped(particle):
    assert normalized_age_at(particle, 10.0) == 1.0


# --------------------------------------------------
# Remaining lifetime
# --------------------------------------------------


def test_remaining_lifetime_before_birth_is_none(particle):
    assert remaining_lifetime(particle, 1.0) is None


def test_remaining_lifetime_at_birth(particle):
    assert remaining_lifetime(particle, 2.0) == 5.0


def test_remaining_lifetime_during_lifetime(particle):
    assert remaining_lifetime(particle, 4.0) == 3.0


def test_remaining_lifetime_at_expiration_is_zero(particle):
    assert remaining_lifetime(particle, 7.0) == 0.0


def test_remaining_lifetime_after_expiration_is_zero(particle):
    assert remaining_lifetime(particle, 9.0) == 0.0


# --------------------------------------------------
# Timestamp validation
# --------------------------------------------------


@pytest.mark.parametrize(
    "scene_time",
    [-1.0, np.nan, np.inf, -np.inf],
)
def test_lifecycle_rejects_invalid_timestamps(particle, scene_time):
    with pytest.raises(ValueError):
        is_alive(particle, scene_time)

    with pytest.raises(ValueError):
        age_at(particle, scene_time)

    with pytest.raises(ValueError):
        normalized_age_at(particle, scene_time)

    with pytest.raises(ValueError):
        remaining_lifetime(particle, scene_time)


# --------------------------------------------------
# Determinism
# --------------------------------------------------


def test_lifecycle_evaluation_is_deterministic(particle):
    first = normalized_age_at(particle, 4.5)

    # Evaluate at another timestamp.
    normalized_age_at(particle, 6.0)

    repeated = normalized_age_at(particle, 4.5)

    assert first == repeated
