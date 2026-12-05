import pytest

from engine.core.scene import Scene
from engine.core.scene_object import SceneObject


def test_scene_creation():
    scene = Scene(name="Test Scene")

    assert scene.name == "Test Scene"
    assert scene.objects == []


def test_add_object_to_scene():
    scene = Scene()
    tree = SceneObject(name="Tree")

    scene.add(tree)

    assert tree in scene.objects


def test_remove_object_from_scene():
    scene = Scene()
    tree = SceneObject(name="Tree")

    scene.add(tree)
    scene.remove(tree)

    assert tree not in scene.objects


def test_cannot_add_child_as_root():
    scene = Scene()

    parent = SceneObject(name="Parent")
    child = SceneObject(name="Child")

    parent.add_child(child)

    with pytest.raises(ValueError):
        scene.add(child)


def test_find_nested_object():
    scene = Scene()

    parent = SceneObject(name="Parent")
    child = SceneObject(name="Child")

    parent.add_child(child)
    scene.add(parent)

    assert scene.find_by_name("Child") is child


def test_find_missing_object():
    scene = Scene()

    assert scene.find_by_name("Missing") is None
