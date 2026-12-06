import numpy as np

from engine.core.evaluation import EvaluationContext
from engine.simulation.particle_system import ParticleSystem
from engine.simulation.space import ParticleSpace
from examples.particle_system.drifting_particles import (
    create_firefly_meadow,
    evaluate_firefly_meadow,
)


def test_firefly_meadow_has_expected_scene_objects():
    scene = create_firefly_meadow()

    assert scene.name == "Firefly Meadow"
    assert scene.find_by_name("Meadow Ground") is not None
    assert scene.find_by_name("Left Fireflies") is not None
    assert scene.find_by_name("Right Fireflies") is not None


def test_firefly_meadow_has_local_and_world_particle_emitters():
    scene = create_firefly_meadow()

    left = scene.find_by_name("Left Fireflies")
    right = scene.find_by_name("Right Fireflies")

    assert left is not None
    assert right is not None

    left_system = left.get_component(ParticleSystem)
    right_system = right.get_component(ParticleSystem)

    assert left_system is not None
    assert right_system is not None
    assert left_system.emitter.space is ParticleSpace.LOCAL
    assert right_system.emitter.space is ParticleSpace.WORLD


def test_firefly_meadow_evaluates_active_particles():
    evaluated = evaluate_firefly_meadow(2.0)

    left = evaluated.find_by_name("Left Fireflies")
    right = evaluated.find_by_name("Right Fireflies")

    assert left is not None
    assert right is not None
    assert len(left.particle_system_states) == 1
    assert len(right.particle_system_states) == 1

    left_state = left.particle_system_states[0]
    right_state = right.particle_system_states[0]

    assert left_state.time == 2.0
    assert right_state.time == 2.0
    assert len(left_state.particles) > 0
    assert len(right_state.particles) > 0


def test_firefly_meadow_local_emitter_animation_updates_world_matrix():
    scene = create_firefly_meadow()

    at_start = scene.evaluate(EvaluationContext.from_time(0.0))
    later = scene.evaluate(EvaluationContext.from_time(2.0))

    start_emitter = at_start.find_by_name("Left Fireflies")
    later_emitter = later.find_by_name("Left Fireflies")

    assert start_emitter is not None
    assert later_emitter is not None

    assert not np.allclose(
        start_emitter.world_matrix,
        later_emitter.world_matrix,
    )


def test_firefly_meadow_evaluation_is_deterministic_out_of_order():
    scene = create_firefly_meadow()

    at_three_first = scene.evaluate(EvaluationContext.from_time(3.0))
    scene.evaluate(EvaluationContext.from_time(1.0))
    at_three_again = scene.evaluate(EvaluationContext.from_time(3.0))

    for name in ("Left Fireflies", "Right Fireflies"):
        first = at_three_first.find_by_name(name)
        second = at_three_again.find_by_name(name)

        assert first is not None
        assert second is not None

        first_particles = first.particle_system_states[0].particles
        second_particles = second.particle_system_states[0].particles

        assert len(first_particles) == len(second_particles)

        for particle_a, particle_b in zip(
            first_particles,
            second_particles,
            strict=True,
        ):
            assert particle_a.id == particle_b.id
            np.testing.assert_array_equal(particle_a.position, particle_b.position)
            np.testing.assert_array_equal(particle_a.velocity, particle_b.velocity)


def test_firefly_meadow_does_not_mutate_particle_stores():
    scene = create_firefly_meadow()

    left = scene.find_by_name("Left Fireflies")
    right = scene.find_by_name("Right Fireflies")

    assert left is not None
    assert right is not None

    left_system = left.get_component(ParticleSystem)
    right_system = right.get_component(ParticleSystem)

    assert left_system is not None
    assert right_system is not None

    scene.evaluate(EvaluationContext.from_time(3.0))

    assert len(left_system.particle_store) == 0
    assert len(right_system.particle_store) == 0


def test_firefly_meadow_particles_have_varied_appearance():
    evaluated = evaluate_firefly_meadow(2.0)
    left = evaluated.find_by_name("Left Fireflies")

    assert left is not None
    particles = left.particle_system_states[0].particles

    assert len({particle.size for particle in particles}) > 1
    assert all(0.0 <= particle.opacity <= 1.0 for particle in particles)
