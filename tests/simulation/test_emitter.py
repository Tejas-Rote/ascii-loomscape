from typing import Any

import numpy as np
import pytest

from engine.simulation.emitter import ParticleEmitter


@pytest.fixture
def emitter() -> ParticleEmitter:
    return ParticleEmitter(
        emission_rate=4.0,
        lifetime=5.0,
        seed=42,
    )


def test_emitter_creation(emitter):
    assert emitter.emission_rate == 4.0
    assert emitter.lifetime == 5.0
    assert emitter.start_time == 0.0
    assert emitter.stop_time is None
    assert emitter.seed == 42


def test_emitter_has_unique_id():
    first = ParticleEmitter(emission_rate=4.0, lifetime=5.0)
    second = ParticleEmitter(emission_rate=4.0, lifetime=5.0)

    assert first.id != second.id


# --------------------------------------------------
# Emission scheduling
# --------------------------------------------------


def test_emitter_produces_no_particles_before_start():
    emitter = ParticleEmitter(
        emission_rate=4.0,
        lifetime=5.0,
        start_time=2.0,
    )

    assert emitter.emit_until(1.0) == ()


def test_emitter_produces_first_particle_at_start():
    emitter = ParticleEmitter(
        emission_rate=4.0,
        lifetime=5.0,
        start_time=2.0,
    )

    particles = emitter.emit_until(2.0)

    assert len(particles) == 1
    assert particles[0].birth_time == 2.0


def test_emitter_emission_count_at_start(emitter):
    assert emitter.emission_count(0.0) == 1


def test_emitter_emission_count_after_one_interval(emitter):
    assert emitter.emission_count(0.25) == 2


def test_emitter_emission_count_after_one_second(emitter):
    assert emitter.emission_count(1.0) == 5


def test_emitter_emission_count_after_two_seconds(emitter):
    assert emitter.emission_count(2.0) == 9


def test_emitter_birth_times_follow_emission_rate(emitter):
    particles = emitter.emit_until(1.0)

    expected_birth_times = [
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
    ]

    assert [particle.birth_time for particle in particles] == pytest.approx(expected_birth_times)


def test_emitter_does_not_emit_before_start_time():
    emitter = ParticleEmitter(
        emission_rate=2.0,
        lifetime=5.0,
        start_time=3.0,
    )

    particles = emitter.emit_until(2.9)

    assert particles == ()


# --------------------------------------------------
# Start and stop boundaries
# --------------------------------------------------


def test_emitter_stops_emitting_at_stop_time():
    emitter = ParticleEmitter(
        emission_rate=4.0,
        lifetime=5.0,
        start_time=0.0,
        stop_time=1.0,
    )

    particles = emitter.emit_until(2.0)

    assert len(particles) == 4
    assert [particle.birth_time for particle in particles] == pytest.approx([0.0, 0.25, 0.5, 0.75])


def test_emitter_does_not_emit_at_exact_stop_time():
    emitter = ParticleEmitter(
        emission_rate=2.0,
        lifetime=5.0,
        start_time=1.0,
        stop_time=2.0,
    )

    particles = emitter.emit_until(2.0)

    assert len(particles) == 2
    assert [particle.birth_time for particle in particles] == pytest.approx([1.0, 1.5])


def test_emitter_with_non_aligned_stop_time():
    emitter = ParticleEmitter(
        emission_rate=4.0,
        lifetime=5.0,
        start_time=0.0,
        stop_time=0.6,
    )

    particles = emitter.emit_until(1.0)

    assert len(particles) == 3
    assert [particle.birth_time for particle in particles] == pytest.approx([0.0, 0.25, 0.5])


def test_emitter_does_not_emit_before_start_when_stopped():
    emitter = ParticleEmitter(
        emission_rate=4.0,
        lifetime=5.0,
        start_time=2.0,
        stop_time=4.0,
    )

    assert emitter.emit_until(1.0) == ()


# --------------------------------------------------
# Particle properties
# --------------------------------------------------


def test_emitted_particles_have_configured_properties():
    emitter = ParticleEmitter(
        emission_rate=1.0,
        lifetime=6.0,
        position=(1.0, 2.0, 3.0),
        velocity=(4.0, 5.0, 6.0),
        size=2.0,
        opacity=0.7,
    )

    particle = emitter.emit_until(0.0)[0]

    np.testing.assert_array_equal(particle.position, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(particle.velocity, [4.0, 5.0, 6.0])

    assert particle.lifetime == 6.0
    assert particle.size == 2.0
    assert particle.opacity == 0.7


def test_emitted_particles_have_unique_ids(emitter):
    particles = emitter.emit_until(2.0)

    ids = [particle.id for particle in particles]

    assert len(ids) == len(set(ids))


def test_emitted_particles_have_deterministic_ids(emitter):
    first = emitter.emit_until(2.0)
    second = emitter.emit_until(2.0)

    assert [particle.id for particle in first] == [particle.id for particle in second]


def test_emitted_particles_have_deterministic_seeds(emitter):
    first = emitter.emit_until(2.0)
    second = emitter.emit_until(2.0)

    assert [particle.seed for particle in first] == [particle.seed for particle in second]


# --------------------------------------------------
# Random variation
# --------------------------------------------------


def test_emitter_applies_position_variation():
    emitter = ParticleEmitter(
        emission_rate=1.0,
        lifetime=5.0,
        position=(10.0, 10.0, 10.0),
        position_spread=(1.0, 2.0, 3.0),
        seed=42,
    )

    particles = emitter.emit_until(10.0)

    for particle in particles:
        assert 9.0 <= particle.position[0] <= 11.0
        assert 8.0 <= particle.position[1] <= 12.0
        assert 7.0 <= particle.position[2] <= 13.0


def test_emitter_applies_velocity_variation():
    emitter = ParticleEmitter(
        emission_rate=1.0,
        lifetime=5.0,
        velocity=(5.0, 5.0, 5.0),
        velocity_spread=(1.0, 2.0, 3.0),
        seed=42,
    )

    particles = emitter.emit_until(10.0)

    for particle in particles:
        assert 4.0 <= particle.velocity[0] <= 6.0
        assert 3.0 <= particle.velocity[1] <= 7.0
        assert 2.0 <= particle.velocity[2] <= 8.0


def test_emitter_applies_lifetime_variation():
    emitter = ParticleEmitter(
        emission_rate=1.0,
        lifetime=5.0,
        lifetime_variation=1.0,
        seed=42,
    )

    particles = emitter.emit_until(10.0)

    for particle in particles:
        assert 4.0 <= particle.lifetime <= 6.0


def test_emitter_applies_size_variation():
    emitter = ParticleEmitter(
        emission_rate=1.0,
        lifetime=5.0,
        size=2.0,
        size_variation=0.5,
        seed=42,
    )

    particles = emitter.emit_until(10.0)

    for particle in particles:
        assert 1.5 <= particle.size <= 2.5


def test_emitter_random_variation_is_deterministic(emitter):
    configured_emitter = ParticleEmitter(
        emission_rate=emitter.emission_rate,
        lifetime=emitter.lifetime,
        position_spread=(1.0, 1.0, 1.0),
        velocity_spread=(2.0, 2.0, 2.0),
        lifetime_variation=1.0,
        size_variation=0.2,
        seed=emitter.seed,
        id=emitter.id,
    )

    first = configured_emitter.emit_until(3.0)
    second = configured_emitter.emit_until(3.0)

    for first_particle, second_particle in zip(first, second, strict=True):
        np.testing.assert_array_equal(
            first_particle.position,
            second_particle.position,
        )
        np.testing.assert_array_equal(
            first_particle.velocity,
            second_particle.velocity,
        )

        assert first_particle.lifetime == second_particle.lifetime
        assert first_particle.size == second_particle.size
        assert first_particle.seed == second_particle.seed


def test_different_seeds_produce_different_variation():
    first_emitter = ParticleEmitter(
        emission_rate=1.0,
        lifetime=5.0,
        position_spread=(1.0, 1.0, 1.0),
        seed=42,
    )

    second_emitter = ParticleEmitter(
        emission_rate=1.0,
        lifetime=5.0,
        position_spread=(1.0, 1.0, 1.0),
        seed=99,
    )

    first = first_emitter.emit_until(0.0)[0]
    second = second_emitter.emit_until(0.0)[0]

    assert not np.array_equal(first.position, second.position)


# --------------------------------------------------
# Arbitrary timestamp evaluation
# --------------------------------------------------


def test_emitter_evaluation_is_deterministic_out_of_order(emitter):
    first = emitter.emit_until(2.0)

    emitter.emit_until(5.0)
    emitter.emit_until(1.0)

    repeated = emitter.emit_until(2.0)

    assert [particle.id for particle in first] == [particle.id for particle in repeated]

    for first_particle, repeated_particle in zip(first, repeated, strict=True):
        np.testing.assert_array_equal(
            first_particle.position,
            repeated_particle.position,
        )


def test_later_timestamp_contains_earlier_emissions(emitter):
    earlier = emitter.emit_until(1.0)
    later = emitter.emit_until(2.0)

    assert len(later) > len(earlier)

    assert [particle.id for particle in later[: len(earlier)]] == [
        particle.id for particle in earlier
    ]


# --------------------------------------------------
# Input validation
# --------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("emission_rate", 0.0),
        ("emission_rate", -1.0),
        ("lifetime", 0.0),
        ("lifetime", -1.0),
        ("lifetime_variation", -0.1),
        ("lifetime_variation", 5.0),
        ("size", 0.0),
        ("size", -1.0),
        ("size_variation", -0.1),
        ("size_variation", 2.0),
        ("opacity", -0.1),
        ("opacity", 1.1),
        ("start_time", -1.0),
        ("stop_time", -1.0),
    ],
)
def test_emitter_rejects_invalid_properties(field, value):
    values: dict[str, Any] = {
        "emission_rate": 1.0,
        "lifetime": 5.0,
    }
    values[field] = value

    with pytest.raises(ValueError):
        ParticleEmitter(**values)


@pytest.mark.parametrize(
    "field",
    [
        "emission_rate",
        "lifetime",
        "lifetime_variation",
        "size",
        "size_variation",
        "opacity",
        "start_time",
        "stop_time",
    ],
)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_emitter_rejects_non_finite_properties(field, value):
    values: dict[str, Any] = {
        "emission_rate": 1.0,
        "lifetime": 5.0,
    }
    values[field] = value

    with pytest.raises(ValueError):
        ParticleEmitter(**values)


@pytest.mark.parametrize(
    "field",
    ["position", "velocity", "position_spread", "velocity_spread"],
)
def test_emitter_rejects_invalid_vector_shapes(field):
    values: dict[str, Any] = {
        "emission_rate": 1.0,
        "lifetime": 5.0,
    }
    values[field] = (1.0, 2.0)

    with pytest.raises(ValueError):
        ParticleEmitter(**values)


@pytest.mark.parametrize(
    "field",
    ["position_spread", "velocity_spread"],
)
def test_emitter_rejects_negative_spread(field):
    values: dict[str, Any] = {
        "emission_rate": 1.0,
        "lifetime": 5.0,
    }
    values[field] = (1.0, -1.0, 1.0)

    with pytest.raises(ValueError):
        ParticleEmitter(**values)


def test_emitter_rejects_non_integer_seed():
    invalid_seed: Any = 1.5

    with pytest.raises(ValueError):
        ParticleEmitter(
            emission_rate=1.0,
            lifetime=5.0,
            seed=invalid_seed,
        )


def test_emitter_rejects_negative_seed():
    with pytest.raises(ValueError):
        ParticleEmitter(
            emission_rate=1.0,
            lifetime=5.0,
            seed=-1,
        )


def test_emitter_rejects_stop_time_before_start_time():
    with pytest.raises(ValueError):
        ParticleEmitter(
            emission_rate=1.0,
            lifetime=5.0,
            start_time=3.0,
            stop_time=2.0,
        )


def test_emitter_rejects_invalid_id():
    invalid_id: Any = "not-a-uuid"

    with pytest.raises(TypeError):
        ParticleEmitter(
            emission_rate=1.0,
            lifetime=5.0,
            id=invalid_id,
        )


@pytest.mark.parametrize(
    "scene_time",
    [-1.0, np.nan, np.inf, -np.inf],
)
def test_emitter_rejects_invalid_scene_time(emitter, scene_time):
    with pytest.raises(ValueError):
        emitter.emission_count(scene_time)

    with pytest.raises(ValueError):
        emitter.emit_until(scene_time)


def test_emitter_vectors_are_read_only(emitter):
    with pytest.raises(ValueError):
        np.asarray(emitter.position)[0] = 10.0

    with pytest.raises(ValueError):
        np.asarray(emitter.velocity)[0] = 10.0

    with pytest.raises(ValueError):
        np.asarray(emitter.position_spread)[0] = 10.0


def test_emitter_is_frozen(emitter):
    with pytest.raises(AttributeError):
        setattr(emitter, "emission_rate", 10.0)


def test_emitter_does_not_mutate_between_evaluations(emitter):
    first = emitter.emit_until(2.0)
    emitter.emit_until(5.0)
    repeated = emitter.emit_until(2.0)

    assert [particle.id for particle in first] == [particle.id for particle in repeated]
