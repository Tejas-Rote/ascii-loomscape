import pytest

from engine.core.scene_object import SceneObject
from engine.geometry.primitives.line import Line
from engine.geometry.primitives.point import Point
from engine.geometry.primitives.polygon import Polygon


@pytest.fixture
def scene_object():
    return SceneObject(name="Test Object")


@pytest.fixture
def sample_geometries():
    return [
        Point(1.0, 2.0, 0.0),
        Line(
            Point(0.0, 0.0),
            Point(2.0, 2.0),
        ),
        Polygon(
            (
                Point(0.0, 0.0),
                Point(4.0, 0.0),
                Point(4.0, 3.0),
            )
        ),
    ]


def test_scene_object_starts_with_empty_geometry_collection(scene_object):
    assert scene_object.geometries == []


def test_add_geometry(scene_object):
    point = Point(1.0, 2.0)

    scene_object.add_geometry(point)

    assert len(scene_object.geometries) == 1
    assert scene_object.geometries[0] is point


def test_add_multiple_geometries(scene_object, sample_geometries):
    for geometry in sample_geometries:
        scene_object.add_geometry(geometry)

    assert scene_object.geometries == sample_geometries


def test_add_multiple_geometries_of_same_type(scene_object):
    first_line = Line(Point(0.0, 0.0), Point(1.0, 1.0))
    second_line = Line(Point(2.0, 2.0), Point(3.0, 3.0))

    scene_object.add_geometry(first_line)
    scene_object.add_geometry(second_line)

    assert len(scene_object.geometries) == 2
    assert scene_object.geometries == [first_line, second_line]


def test_add_geometry_rejects_non_geometry(scene_object):
    with pytest.raises(TypeError):
        scene_object.add_geometry("not geometry")


def test_remove_geometry(scene_object):
    point = Point(1.0, 2.0)
    scene_object.add_geometry(point)

    scene_object.remove_geometry(point)

    assert scene_object.geometries == []


def test_remove_geometry_rejects_unowned_geometry(scene_object):
    point = Point(1.0, 2.0)

    with pytest.raises(ValueError):
        scene_object.remove_geometry(point)


def test_geometry_collection_is_independent_between_objects():
    first = SceneObject(name="First")
    second = SceneObject(name="Second")

    first.add_geometry(Point(1.0, 2.0))

    assert len(first.geometries) == 1
    assert len(second.geometries) == 0
