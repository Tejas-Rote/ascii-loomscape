import numpy as np
import pytest

from engine.simulation.emitter import ParticleEmitter
from engine.simulation.space import ParticleSpace


def make_emitter(space=ParticleSpace.WORLD):
    return ParticleEmitter(
        emission_rate=2.0,
        lifetime=5.0,
        position=(1.0, 2.0, 3.0),
        velocity=(0.0, 1.0, 0.0),
        seed=42,
        space=space,
    )


def test_emitter_defaults_to_world_space():
    emitter = ParticleEmitter(
        emission_rate=2.0,
        lifetime=5.0,
    )

    assert emitter.space is ParticleSpace.WORLD


def test_emitter_accepts_world_space():
    emitter = make_emitter(ParticleSpace.WORLD)

    assert emitter.space is ParticleSpace.WORLD


def test_emitter_accepts_local_space():
    emitter = make_emitter(ParticleSpace.LOCAL)

    assert emitter.space is ParticleSpace.LOCAL


def test_emitter_rejects_invalid_space():
    with pytest.raises(TypeError, match="space must be a ParticleSpace"):
        make_emitter("screen")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "space",
    [ParticleSpace.LOCAL, ParticleSpace.WORLD],
)
def test_emission_is_deterministic_in_both_spaces(space):
    emitter = make_emitter(space)

    first = emitter.emit_until(2.0)
    second = emitter.emit_until(2.0)

    assert len(first) == len(second)

    for a, b in zip(first, second, strict=True):
        assert a.id == b.id
        assert a.seed == b.seed

        np.testing.assert_array_equal(a.position, b.position)
        np.testing.assert_array_equal(a.velocity, b.velocity)


@pytest.mark.parametrize(
    "space",
    [ParticleSpace.LOCAL, ParticleSpace.WORLD],
)
def test_emitted_particles_preserve_configured_coordinates(space):
    emitter = make_emitter(space)

    particles = emitter.emit_until(0.0)

    assert len(particles) == 1

    np.testing.assert_array_equal(
        particles[0].position,
        [1.0, 2.0, 3.0],
    )

    np.testing.assert_array_equal(
        particles[0].velocity,
        [0.0, 1.0, 0.0],
    )


def test_space_configuration_does_not_change_emission_count():
    world_emitter = make_emitter(ParticleSpace.WORLD)
    local_emitter = make_emitter(ParticleSpace.LOCAL)

    assert world_emitter.emission_count(3.0) == 7
    assert local_emitter.emission_count(3.0) == 7
