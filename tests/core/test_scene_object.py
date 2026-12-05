import numpy as np

from engine.core.scene_object import SceneObject


def test_child_world_position():
    parent = SceneObject(name="Parent")
    child = SceneObject(name="Child")

    parent.transform.set_position(10, 5, 0)
    child.transform.set_position(3, 2, 0)

    parent.add_child(child)

    np.testing.assert_allclose(
        child.world_matrix[:3, 3],
        np.array([13, 7, 0]),
    )


def test_child_world_transform_includes_parent_rotation():
    parent = SceneObject(name="Parent")
    child = SceneObject(name="Child")

    parent.transform.rotation = np.pi / 2
    child.transform.set_position(5, 0, 0)

    parent.add_child(child)

    np.testing.assert_allclose(
        child.world_matrix[:3, 3],
        np.array([0, 5, 0]),
        atol=1e-10,
    )
