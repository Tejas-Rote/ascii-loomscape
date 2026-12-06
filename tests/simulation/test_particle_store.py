from uuid import uuid4

import numpy as np
import pytest

from engine.simulation.particle import Particle
from engine.simulation.particle_store import ParticleStore


@pytest.fixture
def store() -> ParticleStore:
    return ParticleStore()


def create_particle(
    birth_time: float = 0.0,
    lifetime: float = 5.0,
) -> Particle:
    return Particle(
        position=(0.0, 0.0, 0.0),
        birth_time=birth_time,
        lifetime=lifetime,
    )


# --------------------------------------------------
# Adding particles
# --------------------------------------------------


def test_particle_store_starts_empty(store):
    assert store.count == 0
    assert len(store) == 0


def test_add_particle(store):
    particle = create_particle()

    store.add(particle)

    assert store.count == 1
    assert len(store) == 1
    assert store.get(particle.id) is particle


def test_add_multiple_particles(store):
    particles = [create_particle() for _ in range(3)]

    for particle in particles:
        store.add(particle)

    assert store.count == 3


def test_add_preserves_insertion_order(store):
    particles = [create_particle() for _ in range(3)]

    for particle in particles:
        store.add(particle)

    assert list(store) == particles


def test_add_rejects_duplicate_particle_id(store):
    particle = create_particle()
    duplicate = Particle(
        position=(1.0, 1.0, 1.0),
        birth_time=0.0,
        lifetime=3.0,
        id=particle.id,
    )

    store.add(particle)

    with pytest.raises(ValueError, match="already exists"):
        store.add(duplicate)

    assert store.count == 1
    assert store.get(particle.id) is particle


def test_add_rejects_non_particle(store):
    with pytest.raises(TypeError):
        store.add("not a particle")  # type: ignore[arg-type]

    assert store.count == 0


# --------------------------------------------------
# Retrieving particles
# --------------------------------------------------


def test_get_existing_particle(store):
    particle = create_particle()
    store.add(particle)

    assert store.get(particle.id) is particle


def test_get_missing_particle_returns_none(store):
    assert store.get(uuid4()) is None


# --------------------------------------------------
# Removing particles
# --------------------------------------------------


def test_remove_existing_particle(store):
    particle = create_particle()
    store.add(particle)

    result = store.remove(particle.id)

    assert result is True
    assert store.count == 0
    assert store.get(particle.id) is None


def test_remove_missing_particle_returns_false(store):
    assert store.remove(uuid4()) is False


def test_remove_does_not_affect_other_particles(store):
    first = create_particle()
    second = create_particle()

    store.add(first)
    store.add(second)

    assert store.remove(first.id) is True

    assert store.count == 1
    assert store.get(second.id) is second


# --------------------------------------------------
# Active particles
# --------------------------------------------------


def test_active_at_returns_alive_particles(store):
    first = create_particle(birth_time=0.0, lifetime=5.0)
    second = create_particle(birth_time=2.0, lifetime=5.0)
    third = create_particle(birth_time=0.0, lifetime=1.0)

    store.add(first)
    store.add(second)
    store.add(third)

    active = store.active_at(3.0)

    assert active == (first, second)


def test_active_at_excludes_particles_before_birth(store):
    future = create_particle(birth_time=5.0, lifetime=3.0)
    store.add(future)

    assert store.active_at(2.0) == ()


def test_active_at_excludes_expired_particles(store):
    expired = create_particle(birth_time=0.0, lifetime=2.0)
    store.add(expired)

    assert store.active_at(2.0) == ()


def test_active_at_returns_empty_tuple_when_no_particles_are_alive(store):
    store.add(create_particle(birth_time=0.0, lifetime=1.0))
    store.add(create_particle(birth_time=5.0, lifetime=1.0))

    assert store.active_at(2.0) == ()


# --------------------------------------------------
# Expired particles
# --------------------------------------------------


def test_expired_at_returns_expired_particles(store):
    active = create_particle(birth_time=0.0, lifetime=5.0)
    expired = create_particle(birth_time=0.0, lifetime=2.0)
    future = create_particle(birth_time=5.0, lifetime=3.0)

    store.add(active)
    store.add(expired)
    store.add(future)

    assert store.expired_at(3.0) == (expired,)


def test_expired_at_includes_particle_at_exact_expiration(store):
    particle = create_particle(birth_time=2.0, lifetime=3.0)
    store.add(particle)

    assert store.expired_at(5.0) == (particle,)


def test_expired_at_excludes_particles_not_yet_born(store):
    future = create_particle(birth_time=5.0, lifetime=3.0)
    store.add(future)

    assert store.expired_at(2.0) == ()


# --------------------------------------------------
# Pending particles
# --------------------------------------------------


def test_pending_at_returns_particles_not_yet_born(store):
    active = create_particle(birth_time=0.0, lifetime=5.0)
    future = create_particle(birth_time=5.0, lifetime=3.0)

    store.add(active)
    store.add(future)

    assert store.pending_at(2.0) == (future,)


def test_pending_at_excludes_particle_at_birth_time(store):
    particle = create_particle(birth_time=2.0, lifetime=5.0)
    store.add(particle)

    assert store.pending_at(2.0) == ()


# --------------------------------------------------
# Store lifecycle and collection behaviour
# --------------------------------------------------


def test_expired_particles_remain_in_store(store):
    particle = create_particle(birth_time=0.0, lifetime=1.0)
    store.add(particle)

    assert store.expired_at(2.0) == (particle,)
    assert store.count == 1
    assert store.get(particle.id) is particle


def test_clear_removes_all_particles(store):
    for _ in range(3):
        store.add(create_particle())

    store.clear()

    assert store.count == 0
    assert len(store) == 0
    assert list(store) == []


def test_clear_on_empty_store(store):
    store.clear()

    assert store.count == 0


def test_iteration_does_not_modify_store(store):
    particles = [create_particle() for _ in range(3)]

    for particle in particles:
        store.add(particle)

    iterated = tuple(store)

    assert iterated == tuple(particles)
    assert store.count == 3


def test_filtered_results_are_tuples(store):
    particle = create_particle()
    store.add(particle)

    assert isinstance(store.active_at(1.0), tuple)
    assert isinstance(store.expired_at(10.0), tuple)
    assert isinstance(store.pending_at(10.0), tuple)


# --------------------------------------------------
# Timestamp validation
# --------------------------------------------------


@pytest.mark.parametrize(
    "scene_time",
    [-1.0, np.nan, np.inf, -np.inf],
)
def test_store_rejects_invalid_timestamps(store, scene_time):
    with pytest.raises(ValueError):
        store.active_at(scene_time)

    with pytest.raises(ValueError):
        store.expired_at(scene_time)

    with pytest.raises(ValueError):
        store.pending_at(scene_time)


def test_store_validates_timestamp_even_when_empty(store):
    with pytest.raises(ValueError):
        store.active_at(-1.0)

    with pytest.raises(ValueError):
        store.expired_at(-1.0)

    with pytest.raises(ValueError):
        store.pending_at(-1.0)
