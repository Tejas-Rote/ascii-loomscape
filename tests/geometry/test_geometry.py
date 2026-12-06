import pytest

from engine.geometry.base import Geometry
from engine.geometry.bounding_box import BoundingBox
from engine.geometry.primitives.line import Line
from engine.geometry.primitives.point import Point
from engine.geometry.primitives.polygon import Polygon


@pytest.fixture
def geometries():
    return [
        Point(2.0, 3.0, 1.0),
        Line(
            Point(0.0, 0.0),
            Point(4.0, 3.0),
        ),
        Polygon(
            (
                Point(0.0, 0.0),
                Point(4.0, 0.0),
                Point(4.0, 3.0),
                Point(0.0, 3.0),
            )
        ),
    ]


def test_all_primitives_implement_geometry(geometries):
    for geometry in geometries:
        assert isinstance(geometry, Geometry)


def test_geometry_type_identifiers(geometries):
    assert [geometry.geometry_type for geometry in geometries] == [
        "point",
        "line",
        "polygon",
    ]


def test_all_geometries_expose_vertices(geometries):
    assert len(geometries[0].vertices) == 1
    assert len(geometries[1].vertices) == 2
    assert len(geometries[2].vertices) == 4


def test_all_geometries_expose_bounding_boxes(geometries):
    for geometry in geometries:
        assert isinstance(geometry.bounding_box, BoundingBox)


def test_point_bounding_box():
    point = Point(2.0, 3.0, 1.0)

    assert point.bounding_box.minimum == point
    assert point.bounding_box.maximum == point


def test_line_bounding_box():
    line = Line(
        Point(4.0, 5.0, 2.0),
        Point(1.0, 2.0, 0.0),
    )

    assert line.bounding_box.minimum == Point(1.0, 2.0, 0.0)
    assert line.bounding_box.maximum == Point(4.0, 5.0, 2.0)


def test_polygon_bounding_box():
    polygon = Polygon(
        (
            Point(1.0, 2.0, 3.0),
            Point(5.0, 2.0, 3.0),
            Point(5.0, 6.0, 3.0),
            Point(1.0, 6.0, 3.0),
        )
    )

    assert polygon.bounding_box.minimum == Point(1.0, 2.0, 3.0)
    assert polygon.bounding_box.maximum == Point(5.0, 6.0, 3.0)


def test_geometry_base_cannot_be_instantiated():
    with pytest.raises(TypeError):
        Geometry()  # type: ignore[abstract]
