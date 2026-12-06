import numpy as np
import pytest

from engine.core.evaluation import EvaluationContext
from engine.core.scene import Scene
from engine.core.scene_object import SceneObject
from engine.simulation.emitter import ParticleEmitter
from engine.simulation.forces.field import ForceField
from engine.simulation.forces.gravity import Gravity
from engine.simulation.particle_system import ParticleSystem
from engine.simulation.space import ParticleSpace


def make_particle_system(
    *,
    space: ParticleSpace = ParticleSpace.WORLD,
    emission_rate: float = 1.0,
) -> ParticleSystem:
    emitter = ParticleEmitter(
        emission_rate=emission_rate,
        lifetime=5.0,
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        space=space,
        seed=17,
    )

    return ParticleSystem(
        emitter=emitter,
        force_field=ForceField(forces=[Gravity()]),
    )


def test_scene_object_can_attach_particle_system_component():
    obj = SceneObject(name="Emitter")
    system = make_particle_system()

    obj.add_component(system)

    assert obj.get_component(ParticleSystem) is system


def test_scene_object_rejects_duplicate_component_type():
    obj = SceneObject(name="Emitter")
    obj.add_component(make_particle_system())

    with pytest.raises(ValueError, match="already exists"):
        obj.add_component(make_particle_system())


def test_scene_evaluates_attached_particle_system():
    scene = Scene()
    emitter_object = SceneObject(name="Emitter")
    system = make_particle_system()

    emitter_object.add_component(system)
    scene.add(emitter_object)

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))
    evaluated_emitter = evaluated.find_by_name("Emitter")

    assert evaluated_emitter is not None
    assert len(evaluated_emitter.particle_system_states) == 1

    state = evaluated_emitter.particle_system_states[0]
    assert state.time == 1.0
    assert len(state.particles) == 2


def test_scene_evaluates_local_particles_using_object_world_transform():
    scene = Scene()
    emitter_object = SceneObject(name="Emitter")
    emitter_object.transform.rotation = np.pi / 2.0

    system = make_particle_system(space=ParticleSpace.LOCAL)
    emitter_object.add_component(system)
    scene.add(emitter_object)

    evaluated = scene.evaluate(EvaluationContext.from_time(0.5))
    evaluated_emitter = evaluated.find_by_name("Emitter")

    assert evaluated_emitter is not None
    state = evaluated_emitter.particle_system_states[0]

    assert len(state.particles) == 1
    np.testing.assert_allclose(
        state.particles[0].position,
        [-1.22625, 0.0, 0.0],
        atol=1e-10,
    )


def test_world_space_particles_are_not_transformed_by_emitter_object():
    scene = Scene()
    emitter_object = SceneObject(name="Emitter")
    emitter_object.transform.set_position(100.0, 50.0, 0.0)

    system = make_particle_system(space=ParticleSpace.WORLD)
    emitter_object.add_component(system)
    scene.add(emitter_object)

    evaluated = scene.evaluate(EvaluationContext.from_time(0.5))
    evaluated_emitter = evaluated.find_by_name("Emitter")

    assert evaluated_emitter is not None
    particle = evaluated_emitter.particle_system_states[0].particles[0]

    np.testing.assert_allclose(
        particle.position,
        [0.0, -1.22625, 0.0],
        atol=1e-10,
    )


def test_nested_emitter_uses_composed_world_transform():
    scene = Scene()

    parent = SceneObject(name="Parent")
    parent.transform.rotation = np.pi / 2.0

    emitter_object = SceneObject(name="Emitter")
    parent.add_child(emitter_object)

    emitter_object.add_component(make_particle_system(space=ParticleSpace.LOCAL))
    scene.add(parent)

    evaluated = scene.evaluate(EvaluationContext.from_time(0.5))
    evaluated_emitter = evaluated.find_by_name("Emitter")

    assert evaluated_emitter is not None
    particle = evaluated_emitter.particle_system_states[0].particles[0]

    np.testing.assert_allclose(
        particle.position,
        [-1.22625, 0.0, 0.0],
        atol=1e-10,
    )


def test_multiple_scene_objects_can_own_particle_systems():
    scene = Scene()

    first = SceneObject(name="First Emitter")
    second = SceneObject(name="Second Emitter")

    first.add_component(make_particle_system())
    second.add_component(make_particle_system(emission_rate=2.0))

    scene.add(first)
    scene.add(second)

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))

    first_result = evaluated.find_by_name("First Emitter")
    second_result = evaluated.find_by_name("Second Emitter")

    assert first_result is not None
    assert second_result is not None

    assert len(first_result.particle_system_states) == 1
    assert len(second_result.particle_system_states) == 1

    assert len(first_result.particle_system_states[0].particles) == 2
    assert len(second_result.particle_system_states[0].particles) == 3


def test_scene_particle_evaluation_does_not_mutate_particle_store():
    scene = Scene()
    emitter_object = SceneObject(name="Emitter")
    system = make_particle_system()

    emitter_object.add_component(system)
    scene.add(emitter_object)

    scene.evaluate(EvaluationContext.from_time(3.0))

    assert len(system.particle_store) == 0


def test_scene_particle_evaluation_is_deterministic_out_of_order():
    scene = Scene()
    emitter_object = SceneObject(name="Emitter")
    emitter_object.add_component(make_particle_system())
    scene.add(emitter_object)

    at_three_first = scene.evaluate(EvaluationContext.from_time(3.0))
    at_one = scene.evaluate(EvaluationContext.from_time(1.0))
    at_three_again = scene.evaluate(EvaluationContext.from_time(3.0))

    first_state = at_three_first.objects[0].particle_system_states[0]
    second_state = at_three_again.objects[0].particle_system_states[0]

    assert len(first_state.particles) == len(second_state.particles)

    for first, second in zip(
        first_state.particles,
        second_state.particles,
        strict=True,
    ):
        assert first.id == second.id
        np.testing.assert_array_equal(first.position, second.position)
        np.testing.assert_array_equal(first.velocity, second.velocity)

    assert at_one.time == 1.0


def test_objects_without_particle_system_have_empty_particle_states():
    scene = Scene()
    scene.add(SceneObject(name="Plain Object"))

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))

    assert evaluated.objects[0].particle_system_states == ()


def test_particle_system_state_is_part_of_evaluated_object_snapshot():
    scene = Scene()
    emitter_object = SceneObject(name="Emitter")
    emitter_object.add_component(make_particle_system())
    scene.add(emitter_object)

    evaluated = scene.evaluate(EvaluationContext.from_time(0.0))
    evaluated_emitter = evaluated.find_by_name("Emitter")

    assert evaluated_emitter is not None
    assert isinstance(evaluated_emitter.particle_system_states, tuple)
    assert len(evaluated_emitter.particle_system_states) == 1
