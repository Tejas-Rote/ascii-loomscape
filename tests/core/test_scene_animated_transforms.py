import numpy as np
import pytest

from engine.animation.base import Animation, PropertyPath
from engine.animation.keyframe import Keyframe
from engine.animation.timeline import Timeline
from engine.core.evaluation import EvaluationContext
from engine.core.scene import Scene
from engine.core.scene_object import SceneObject


def create_animation(target, property_path, start_value, end_value):
    timeline = Timeline()
    timeline.add_keyframe(Keyframe(0.0, start_value))
    timeline.add_keyframe(Keyframe(2.0, end_value))

    return Animation(
        target=target,
        property_path=PropertyPath(property_path),
        timeline=timeline,
    )


def test_animated_position_updates_evaluated_transform():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)

    scene.add_animation(
        create_animation(
            obj,
            "transform.position",
            (0.0, 0.0, 0.0),
            (10.0, 20.0, 0.0),
        )
    )

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))
    evaluated_obj = evaluated.find_by_id(obj.id)

    assert evaluated_obj is not None

    np.testing.assert_allclose(
        evaluated_obj.transform.position,
        [5.0, 10.0, 0.0],
    )


def test_animated_position_updates_world_matrix():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)

    scene.add_animation(
        create_animation(
            obj,
            "transform.position",
            (0.0, 0.0, 0.0),
            (10.0, 20.0, 0.0),
        )
    )

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))
    evaluated_obj = evaluated.find_by_id(obj.id)

    assert evaluated_obj is not None

    np.testing.assert_allclose(
        evaluated_obj.world_matrix[:3, 3],
        [5.0, 10.0, 0.0],
    )


def test_animated_rotation_updates_world_matrix():
    scene = Scene()
    obj = SceneObject(name="Rotating Object")
    scene.add(obj)

    scene.add_animation(
        create_animation(
            obj,
            "transform.rotation",
            0.0,
            np.pi,
        )
    )

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))
    evaluated_obj = evaluated.find_by_id(obj.id)

    assert evaluated_obj is not None

    expected = np.eye(4)
    expected[0, 0] = 0.0
    expected[0, 1] = -1.0
    expected[1, 0] = 1.0
    expected[1, 1] = 0.0

    np.testing.assert_allclose(
        evaluated_obj.world_matrix,
        expected,
        atol=1e-10,
    )


def test_animated_scale_updates_world_matrix():
    scene = Scene()
    obj = SceneObject(name="Scaling Object")
    scene.add(obj)

    scene.add_animation(
        create_animation(
            obj,
            "transform.scale",
            (1.0, 1.0, 1.0),
            (3.0, 5.0, 1.0),
        )
    )

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))
    evaluated_obj = evaluated.find_by_id(obj.id)

    assert evaluated_obj is not None

    np.testing.assert_allclose(
        np.diag(evaluated_obj.world_matrix)[:3],
        [2.0, 3.0, 1.0],
    )


def test_parent_animation_affects_child_world_matrix():
    scene = Scene()

    parent = SceneObject(name="Parent")
    child = SceneObject(name="Child")
    child.transform.set_position(2.0, 0.0, 0.0)

    parent.add_child(child)
    scene.add(parent)

    scene.add_animation(
        create_animation(
            parent,
            "transform.position",
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
        )
    )

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))

    evaluated_child = evaluated.find_by_id(child.id)

    assert evaluated_child is not None

    np.testing.assert_allclose(
        evaluated_child.world_matrix[:3, 3],
        [7.0, 0.0, 0.0],
    )


def test_child_animation_combines_with_parent_transform():
    scene = Scene()

    parent = SceneObject(name="Parent")
    child = SceneObject(name="Child")

    parent.transform.set_position(10.0, 0.0, 0.0)
    parent.add_child(child)
    scene.add(parent)

    scene.add_animation(
        create_animation(
            child,
            "transform.position",
            (0.0, 0.0, 0.0),
            (4.0, 0.0, 0.0),
        )
    )

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))
    evaluated_child = evaluated.find_by_id(child.id)

    assert evaluated_child is not None

    np.testing.assert_allclose(
        evaluated_child.world_matrix[:3, 3],
        [12.0, 0.0, 0.0],
    )


def test_parent_rotation_affects_child_world_position():
    scene = Scene()

    parent = SceneObject(name="Parent")
    child = SceneObject(name="Child")

    child.transform.set_position(2.0, 0.0, 0.0)
    parent.add_child(child)
    scene.add(parent)

    scene.add_animation(
        create_animation(
            parent,
            "transform.rotation",
            0.0,
            np.pi,
        )
    )

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))
    evaluated_child = evaluated.find_by_id(child.id)

    assert evaluated_child is not None

    np.testing.assert_allclose(
        evaluated_child.world_matrix[:3, 3],
        [0.0, 2.0, 0.0],
        atol=1e-10,
    )


def test_evaluated_transform_does_not_modify_original():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)

    original_position = obj.transform.position.copy()

    scene.add_animation(
        create_animation(
            obj,
            "transform.position",
            (0.0, 0.0, 0.0),
            (10.0, 20.0, 0.0),
        )
    )

    scene.evaluate(EvaluationContext.from_time(1.0))

    np.testing.assert_array_equal(
        obj.transform.position,
        original_position,
    )


def test_evaluating_timestamps_out_of_order_is_deterministic():
    scene = Scene()
    obj = SceneObject(name="Moving Object")
    scene.add(obj)

    scene.add_animation(
        create_animation(
            obj,
            "transform.position",
            (0.0, 0.0, 0.0),
            (10.0, 20.0, 0.0),
        )
    )

    at_one = scene.evaluate(EvaluationContext.from_time(1.0))
    at_two = scene.evaluate(EvaluationContext.from_time(2.0))
    at_one_again = scene.evaluate(EvaluationContext.from_time(1.0))

    first = at_one.find_by_id(obj.id)
    second = at_two.find_by_id(obj.id)
    repeated = at_one_again.find_by_id(obj.id)

    assert first is not None
    assert second is not None
    assert repeated is not None

    np.testing.assert_allclose(
        first.world_matrix,
        repeated.world_matrix,
    )

    assert not np.allclose(
        first.world_matrix,
        second.world_matrix,
    )


def test_evaluated_world_matrix_is_read_only():
    scene = Scene()
    obj = SceneObject(name="Object")
    scene.add(obj)

    evaluated = scene.evaluate(EvaluationContext.from_time(0.0))
    evaluated_obj = evaluated.find_by_id(obj.id)

    assert evaluated_obj is not None
    assert not evaluated_obj.world_matrix.flags.writeable

    with pytest.raises(ValueError):
        evaluated_obj.world_matrix[0, 3] = 100.0


def test_evaluated_transform_is_available_without_animation():
    scene = Scene()
    obj = SceneObject(name="Static Object")
    obj.transform.set_position(3.0, 4.0, 5.0)
    scene.add(obj)

    evaluated = scene.evaluate(EvaluationContext.from_time(0.0))
    evaluated_obj = evaluated.find_by_id(obj.id)

    assert evaluated_obj is not None

    np.testing.assert_allclose(
        evaluated_obj.transform.position,
        [3.0, 4.0, 5.0],
    )
