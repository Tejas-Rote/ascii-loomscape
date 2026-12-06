import pytest

from engine.simulation.space import ParticleSpace


def test_particle_space_has_local_value():
    assert ParticleSpace.LOCAL.value == "local"


def test_particle_space_has_world_value():
    assert ParticleSpace.WORLD.value == "world"


def test_particle_space_is_string_enum():
    assert ParticleSpace.LOCAL == "local"
    assert ParticleSpace.WORLD == "world"


def test_particle_space_can_be_created_from_string():
    assert ParticleSpace("local") is ParticleSpace.LOCAL
    assert ParticleSpace("world") is ParticleSpace.WORLD


def test_particle_space_rejects_invalid_value():
    with pytest.raises(ValueError):
        ParticleSpace("screen")
