import numpy as np

from engine.core.evaluation import EvaluationContext
from engine.core.scene import Scene
from engine.core.scene_object import SceneObject


def test_evaluate_empty_scene():
    scene = Scene()

    context = EvaluationContext.from_time(1.0)

    result = scene.evaluate(context)

    assert result.time == 1.0
    assert result.frame == 30
    assert result.objects == ()


def test_evaluate_scene_with_objects():
    scene = Scene()

    tree = SceneObject(name="Tree")
    tree.transform.set_position(10, 20, 5)

    scene.add(tree)

    result = scene.evaluate(EvaluationContext.from_time(2.0))

    assert len(result.objects) == 1

    evaluated_tree = result.find_by_name("Tree")

    assert evaluated_tree is not None

    np.testing.assert_allclose(
        evaluated_tree.world_matrix[:3, 3],
        [10, 20, 5],
    )


def test_evaluate_nested_objects():
    scene = Scene()

    parent = SceneObject(name="Parent")
    child = SceneObject(name="Child")

    parent.transform.set_position(10, 5, 0)
    child.transform.set_position(3, 2, 0)

    parent.add_child(child)
    scene.add(parent)

    result = scene.evaluate(EvaluationContext.from_time(1.0))

    evaluated_child = result.find_by_name("Child")

    assert evaluated_child is not None
    assert evaluated_child.parent_id == parent.id

    np.testing.assert_allclose(
        evaluated_child.world_matrix[:3, 3],
        [13, 7, 0],
    )


def test_evaluation_does_not_modify_original_scene():
    scene = Scene()

    tree = SceneObject(name="Tree")
    tree.transform.set_position(10, 20, 0)

    scene.add(tree)

    original_position = tree.transform.position.copy()

    scene.evaluate(EvaluationContext.from_time(5.0))

    np.testing.assert_array_equal(
        tree.transform.position,
        original_position,
    )


def test_evaluated_matrix_is_read_only():
    scene = Scene()
    tree = SceneObject(name="Tree")

    scene.add(tree)

    result = scene.evaluate(EvaluationContext.from_time(1.0))

    evaluated_tree = result.find_by_name("Tree")

    assert evaluated_tree is not None

    assert not evaluated_tree.world_matrix.flags.writeable


def test_effective_visibility():
    scene = Scene()

    parent = SceneObject(name="Parent", visible=False)
    child = SceneObject(name="Child", visible=True)

    parent.add_child(child)
    scene.add(parent)

    result = scene.evaluate(EvaluationContext.from_time(1.0))

    evaluated_parent = result.find_by_name("Parent")
    evaluated_child = result.find_by_name("Child")

    assert evaluated_parent is not None
    assert evaluated_child is not None

    assert evaluated_parent.visible is False
    assert evaluated_child.visible is False


def test_evaluation_is_deterministic():
    scene = Scene()

    tree = SceneObject(name="Tree")
    tree.transform.set_position(10, 20, 5)

    scene.add(tree)

    context = EvaluationContext.from_time(2.5)

    first = scene.evaluate(context)
    second = scene.evaluate(context)

    np.testing.assert_array_equal(
        first.objects[0].world_matrix,
        second.objects[0].world_matrix,
    )

    assert first.time == second.time
    assert first.frame == second.frame
