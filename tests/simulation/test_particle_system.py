import numpy as np
import pytest

from engine.core.transform import Transform
from engine.simulation.emitter import ParticleEmitter
from engine.simulation.forces.field import ForceField
from engine.simulation.forces.gravity import Gravity
from engine.simulation.integration.analytical import AnalyticalIntegrator
from engine.simulation.integration.fixed_step import FixedStepIntegrator
from engine.simulation.particle_system import ParticleSystem
from engine.simulation.space import ParticleSpace


def make_emitter(space=ParticleSpace.WORLD):
    return ParticleEmitter(
        emission_rate=2.0,
        lifetime=5.0,
        position=(0.0, 0.0, 0.0),
        velocity=(1.0, 0.0, 0.0),
        seed=42,
        space=space,
    )


def make_system(emitter=None):
    return ParticleSystem(
        emitter=emitter or make_emitter(),
        force_field=ForceField(forces=[Gravity()]),
        integrator=AnalyticalIntegrator(),
    )


def test_particle_system_defaults():
    system = ParticleSystem(emitter=ParticleEmitter(emission_rate=1.0, lifetime=5.0))

    assert isinstance(system.force_field, ForceField)
    assert isinstance(system.integrator, AnalyticalIntegrator)
    assert len(system.particle_store) == 0


def test_particle_system_emits_particles():
    system = make_system()

    emitted = system.emit_until(2.0)

    assert len(emitted) == 5
    assert len(system.particle_store) == 5


def test_emission_does_not_duplicate_particles():
    system = make_system()

    system.emit_until(2.0)
    system.emit_until(2.0)

    assert len(system.particle_store) == 5


def test_emission_can_continue_to_later_timestamp():
    system = make_system()

    system.emit_until(1.0)
    system.emit_until(3.0)

    assert len(system.particle_store) == 7


def test_evaluate_returns_particle_system_state():
    system = make_system()

    result = system.evaluate(2.0)

    assert result.time == 2.0
    assert len(result.particles) == 5


def test_evaluate_filters_expired_particles():
    system = make_system()

    result = system.evaluate(5.0)

    assert len(result.particles) == 10
    assert all(particle.age < particle.lifetime for particle in result.particles)


def test_evaluation_is_deterministic():
    system = make_system()

    first = system.evaluate(2.0)
    second = system.evaluate(2.0)

    assert len(first.particles) == len(second.particles)

    for a, b in zip(first.particles, second.particles, strict=True):
        assert a.id == b.id
        assert a.age == b.age

        np.testing.assert_array_equal(a.position, b.position)
        np.testing.assert_array_equal(a.velocity, b.velocity)


def test_particle_system_supports_fixed_step_integrator():
    system = ParticleSystem(
        emitter=ParticleEmitter(emission_rate=1.0, lifetime=5.0),
        force_field=ForceField(forces=[Gravity()]),
        integrator=FixedStepIntegrator(time_step=0.01),
    )

    result = system.evaluate(1.0)

    assert len(result.particles) == 2


def test_invalid_emitter_is_rejected():
    with pytest.raises(TypeError):
        ParticleSystem(emitter="invalid")  # type: ignore[arg-type]


def test_invalid_force_field_is_rejected():
    with pytest.raises(TypeError):
        ParticleSystem(
            emitter=make_emitter(),
            force_field="invalid",  # type: ignore[arg-type]
        )


def test_invalid_integrator_is_rejected():
    with pytest.raises(TypeError):
        ParticleSystem(
            emitter=make_emitter(),
            integrator="invalid",  # type: ignore[arg-type]
        )


def test_evaluation_does_not_mutate_particle_store():
    system = make_system()

    system.evaluate(5.0)

    assert len(system.particle_store) == 0


def test_evaluation_order_does_not_change_results():
    emitter = make_emitter()

    first_system = make_system(emitter)
    second_system = make_system(emitter)

    first_system.evaluate(10.0)
    first_at_two = first_system.evaluate(2.0)

    second_at_two = second_system.evaluate(2.0)

    assert len(first_at_two.particles) == len(second_at_two.particles)

    first_by_id = {p.id: p for p in first_at_two.particles}
    second_by_id = {p.id: p for p in second_at_two.particles}

    assert first_by_id.keys() == second_by_id.keys()

    for particle_id in first_by_id:
        first = first_by_id[particle_id]
        second = second_by_id[particle_id]

        np.testing.assert_array_equal(first.position, second.position)
        np.testing.assert_array_equal(first.velocity, second.velocity)


def test_local_space_particles_use_identity_transform_by_default():
    emitter = make_emitter(ParticleSpace.LOCAL)
    system = make_system(emitter)

    result = system.evaluate(0.5)

    assert len(result.particles) == 2

    first_particle = next(
        particle for particle in result.particles if particle.age == pytest.approx(0.5)
    )

    np.testing.assert_allclose(
        first_particle.position,
        [0.5, -1.22625, 0.0],
    )


def test_local_space_particles_use_world_space_gravity():
    emitter = ParticleEmitter(
        emission_rate=1.0,
        lifetime=5.0,
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        space=ParticleSpace.LOCAL,
    )

    system = make_system(emitter)

    transform = Transform(rotation=np.pi / 2.0)

    result = system.evaluate(
        0.5,
        world_matrix=transform.to_matrix(),
    )

    assert len(result.particles) == 1

    # World gravity points down.
    # In the rotated local coordinate system, it points along -X.
    np.testing.assert_allclose(
        result.particles[0].position,
        [-1.22625, 0.0, 0.0],
        atol=1e-10,
    )


def test_world_space_particles_ignore_emitter_transform():
    emitter = ParticleEmitter(
        emission_rate=1.0,
        lifetime=5.0,
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        space=ParticleSpace.WORLD,
    )

    system = make_system(emitter)

    transform = Transform(
        position=np.array([100.0, 50.0, 0.0]),
        rotation=np.pi / 2.0,
        scale=np.array([2.0, 2.0, 1.0]),
    )

    result = system.evaluate(
        0.5,
        world_matrix=transform.to_matrix(),
    )

    np.testing.assert_allclose(
        result.particles[0].position,
        [0.0, -1.22625, 0.0],
        atol=1e-10,
    )


def test_local_space_particles_respect_emitter_translation():
    emitter = ParticleEmitter(
        emission_rate=1.0,
        lifetime=5.0,
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        space=ParticleSpace.LOCAL,
    )

    system = make_system(emitter)

    transform = Transform(
        position=np.array([10.0, 20.0, 0.0]),
    )

    result = system.evaluate(
        0.5,
        world_matrix=transform.to_matrix(),
    )

    # Particle state remains in local coordinates.
    np.testing.assert_allclose(
        result.particles[0].position,
        [0.0, -1.22625, 0.0],
        atol=1e-10,
    )


def test_local_space_particles_support_non_uniform_scale():
    emitter = ParticleEmitter(
        emission_rate=1.0,
        lifetime=5.0,
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        space=ParticleSpace.LOCAL,
    )

    system = make_system(emitter)

    transform = Transform(
        scale=np.array([1.0, 2.0, 1.0]),
    )

    result = system.evaluate(
        0.5,
        world_matrix=transform.to_matrix(),
    )

    local_position = np.asarray(
        result.particles[0].position,
        dtype=np.float64,
    )

    world_position = transform.to_matrix() @ np.append(local_position, 1.0)

    np.testing.assert_allclose(
        world_position[:3],
        [0.0, -1.22625, 0.0],
        atol=1e-10,
    )


def test_local_space_rejects_singular_world_transform():
    emitter = make_emitter(ParticleSpace.LOCAL)
    system = make_system(emitter)

    singular_matrix = np.eye(4)
    singular_matrix[0, 0] = 0.0

    with pytest.raises(ValueError, match="invertible"):
        system.evaluate(0.5, world_matrix=singular_matrix)


def test_local_space_evaluation_is_deterministic_out_of_order():
    emitter = make_emitter(ParticleSpace.LOCAL)

    transform = Transform(
        position=np.array([5.0, 3.0, 0.0]),
        rotation=0.4,
    )

    system = make_system(emitter)

    first = system.evaluate(3.0, transform.to_matrix())
    system.evaluate(1.0, transform.to_matrix())
    second = system.evaluate(3.0, transform.to_matrix())

    assert len(first.particles) == len(second.particles)

    for a, b in zip(first.particles, second.particles, strict=True):
        assert a.id == b.id

        np.testing.assert_array_equal(a.position, b.position)
        np.testing.assert_array_equal(a.velocity, b.velocity)
