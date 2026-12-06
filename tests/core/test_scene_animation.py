import numpy as np
import pytest

from engine.animation.base import Animation, PropertyPath
from engine.animation.keyframe import Keyframe
from engine.animation.timeline import Timeline
from engine.core.evaluation import EvaluationContext
from engine.core.scene import Scene
from engine.core.scene_object import SceneObject


def create_animation(target, property_path="transform.position"):
    timeline = Timeline()
    timeline.add_keyframe(Keyframe(0.0, (0.0, 0.0, 0.0)))
    timeline.add_keyframe(Keyframe(2.0, (10.0, 20.0, 0.0)))

    return Animation(
        target=target,
        property_path=PropertyPath(property_path),
        timeline=timeline,
    )


def test_scene_starts_without_animations():
    scene = Scene()

    assert scene.animations == []


def test_add_animation():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)

    animation = create_animation(obj)
    scene.add_animation(animation)

    assert len(scene.animations) == 1
    assert scene.animations[0] is animation


def test_add_animation_to_child_object():
    scene = Scene()
    parent = SceneObject(name="Parent")
    child = SceneObject(name="Child")
    parent.add_child(child)
    scene.add(parent)

    animation = create_animation(child)
    scene.add_animation(animation)

    assert len(scene.animations) == 1


def test_add_animation_rejects_object_outside_scene():
    scene = Scene()
    obj = SceneObject(name="External Object")

    with pytest.raises(ValueError):
        scene.add_animation(create_animation(obj))


def test_add_animation_rejects_non_scene_object_target():
    scene = Scene()

    animation = create_animation(SceneObject(name="Temporary"))

    animation = Animation(
        target="not a scene object",
        property_path=animation.property_path,
        timeline=animation.timeline,
    )

    with pytest.raises(TypeError):
        scene.add_animation(animation)


def test_add_animation_rejects_duplicate_property_animation():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)

    scene.add_animation(create_animation(obj))

    with pytest.raises(ValueError):
        scene.add_animation(create_animation(obj))


def test_remove_animation():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)

    animation = create_animation(obj)
    scene.add_animation(animation)
    scene.remove_animation(animation)

    assert scene.animations == []


def test_remove_unregistered_animation():
    scene = Scene()
    obj = SceneObject(name="Moving Object")

    with pytest.raises(ValueError):
        scene.remove_animation(create_animation(obj))


def test_evaluate_includes_animated_property():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)
    scene.add_animation(create_animation(obj))

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))
    evaluated_obj = evaluated.find_by_id(obj.id)

    assert evaluated_obj is not None
    assert len(evaluated_obj.animated_properties) == 1

    animated_property = evaluated_obj.animated_properties[0]

    assert animated_property.property_path == "transform.position"
    assert animated_property.value == (5.0, 10.0, 0.0)


def test_evaluate_animation_at_different_timestamps():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)
    scene.add_animation(create_animation(obj))

    first = scene.evaluate(EvaluationContext.from_time(0.5))
    second = scene.evaluate(EvaluationContext.from_time(1.5))

    first_obj = first.find_by_id(obj.id)
    second_obj = second.find_by_id(obj.id)

    assert first_obj is not None
    assert second_obj is not None

    assert first_obj.animated_properties[0].value == (2.5, 5.0, 0.0)
    assert second_obj.animated_properties[0].value == (7.5, 15.0, 0.0)


def test_evaluation_does_not_mutate_scene_object():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)
    scene.add_animation(create_animation(obj))

    original_position = obj.transform.position.copy()

    scene.evaluate(EvaluationContext.from_time(1.0))

    np.testing.assert_array_equal(
        obj.transform.position,
        original_position,
    )


def test_evaluation_does_not_mutate_animation_timeline():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)

    animation = create_animation(obj)
    scene.add_animation(animation)

    original_keyframes = tuple(animation.timeline.keyframes)

    scene.evaluate(EvaluationContext.from_time(1.0))

    assert tuple(animation.timeline.keyframes) == original_keyframes


def test_remove_object_rejects_active_animations():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)
    scene.add_animation(create_animation(obj))

    with pytest.raises(ValueError):
        scene.remove(obj)


def test_remove_parent_rejects_child_animation():
    scene = Scene()
    parent = SceneObject(name="Parent")
    child = SceneObject(name="Child")
    parent.add_child(child)
    scene.add(parent)
    scene.add_animation(create_animation(child))

    with pytest.raises(ValueError):
        scene.remove(parent)


def test_remove_object_after_removing_animation():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)

    animation = create_animation(obj)
    scene.add_animation(animation)
    scene.remove_animation(animation)
    scene.remove(obj)

    assert obj not in scene.objects


def test_evaluated_animated_array_is_read_only():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)

    timeline = Timeline()
    timeline.add_keyframe(Keyframe(0.0, np.array([0.0, 0.0, 0.0])))
    timeline.add_keyframe(Keyframe(2.0, np.array([10.0, 20.0, 0.0])))

    animation = Animation(
        target=obj,
        property_path=PropertyPath("transform.position"),
        timeline=timeline,
    )

    scene.add_animation(animation)

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))
    evaluated_obj = evaluated.find_by_id(obj.id)

    assert evaluated_obj is not None

    value = evaluated_obj.animated_properties[0].value

    assert isinstance(value, np.ndarray)
    assert not value.flags.writeable
