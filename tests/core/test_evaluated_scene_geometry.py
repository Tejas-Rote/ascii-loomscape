from engine.core.evaluation import EvaluationContext
from engine.core.scene import Scene
from engine.core.scene_object import SceneObject
from engine.geometry.primitives.line import Line
from engine.geometry.primitives.point import Point
from engine.geometry.primitives.polygon import Polygon


def test_evaluate_object_with_geometry():
    scene = Scene()
    obj = SceneObject(name="Triangle")

    point = Point(1.0, 2.0, 0.0)
    obj.add_geometry(point)
    scene.add(obj)

    evaluated = scene.evaluate(EvaluationContext.from_time(0.0))

    evaluated_object = evaluated.find_by_id(obj.id)

    assert evaluated_object is not None
    assert evaluated_object.geometries == (point,)


def test_evaluate_object_with_multiple_geometries():
    scene = Scene()
    obj = SceneObject(name="Tree")

    trunk = Line(Point(0.0, 0.0), Point(0.0, 3.0))
    branch = Line(Point(0.0, 2.0), Point(1.0, 3.0))
    foliage = Polygon(
        (
            Point(-1.0, 3.0),
            Point(1.0, 3.0),
            Point(0.0, 5.0),
        )
    )

    obj.add_geometry(trunk)
    obj.add_geometry(branch)
    obj.add_geometry(foliage)
    scene.add(obj)

    evaluated = scene.evaluate(EvaluationContext.from_time(0.0))
    evaluated_object = evaluated.find_by_id(obj.id)

    assert evaluated_object is not None
    assert evaluated_object.geometries == (
        trunk,
        branch,
        foliage,
    )


def test_evaluated_geometry_collection_is_immutable():
    scene = Scene()
    obj = SceneObject(name="Object")

    point = Point(1.0, 2.0)
    obj.add_geometry(point)
    scene.add(obj)

    evaluated = scene.evaluate(EvaluationContext.from_time(0.0))
    evaluated_object = evaluated.find_by_id(obj.id)

    assert evaluated_object is not None
    assert isinstance(evaluated_object.geometries, tuple)


def test_evaluation_does_not_modify_original_geometry_collection():
    scene = Scene()
    obj = SceneObject(name="Object")

    point = Point(1.0, 2.0)
    obj.add_geometry(point)
    scene.add(obj)

    scene.evaluate(EvaluationContext.from_time(0.0))

    assert obj.geometries == [point]


def test_evaluated_geometry_is_independent_of_later_collection_changes():
    scene = Scene()
    obj = SceneObject(name="Object")

    first = Point(1.0, 2.0)
    second = Point(3.0, 4.0)

    obj.add_geometry(first)
    scene.add(obj)

    evaluated = scene.evaluate(EvaluationContext.from_time(0.0))
    evaluated_object = evaluated.find_by_id(obj.id)

    assert evaluated_object is not None

    obj.add_geometry(second)

    assert evaluated_object.geometries == (first,)
    assert obj.geometries == [first, second]
