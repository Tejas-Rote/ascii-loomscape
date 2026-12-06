from dataclasses import FrozenInstanceError

import pytest

from engine.geometry.primitives.point import Point
from engine.geometry.primitives.polygon import Polygon


def test_polygon_creation():
    polygon = Polygon(
        vertices=(
            Point(0.0, 0.0),
            Point(4.0, 0.0),
            Point(4.0, 3.0),
            Point(0.0, 3.0),
        )
    )

    assert len(polygon.vertices) == 4


def test_polygon_requires_at_least_three_vertices():
    with pytest.raises(ValueError):
        Polygon(
            vertices=(
                Point(0.0, 0.0),
                Point(1.0, 0.0),
            )
        )


def test_polygon_rejects_duplicate_vertices():
    with pytest.raises(ValueError):
        Polygon(
            vertices=(
                Point(0.0, 0.0),
                Point(4.0, 0.0),
                Point(4.0, 3.0),
                Point(0.0, 0.0),
            )
        )


def test_polygon_requires_same_depth():
    with pytest.raises(ValueError):
        Polygon(
            vertices=(
                Point(0.0, 0.0, 0.0),
                Point(4.0, 0.0, 0.0),
                Point(4.0, 3.0, 1.0),
            )
        )


def test_polygon_area():
    polygon = Polygon(
        vertices=(
            Point(0.0, 0.0),
            Point(4.0, 0.0),
            Point(4.0, 3.0),
            Point(0.0, 3.0),
        )
    )

    assert polygon.area == pytest.approx(12.0)


def test_polygon_area_is_independent_of_vertex_order():
    vertices = (
        Point(0.0, 0.0),
        Point(4.0, 0.0),
        Point(4.0, 3.0),
        Point(0.0, 3.0),
    )

    forward = Polygon(vertices)
    reversed_polygon = Polygon(tuple(reversed(vertices)))

    assert forward.area == pytest.approx(reversed_polygon.area)


def test_polygon_rejects_zero_area():
    with pytest.raises(ValueError):
        Polygon(
            vertices=(
                Point(0.0, 0.0),
                Point(1.0, 1.0),
                Point(2.0, 2.0),
            )
        )


def test_polygon_perimeter():
    polygon = Polygon(
        vertices=(
            Point(0.0, 0.0),
            Point(4.0, 0.0),
            Point(4.0, 3.0),
            Point(0.0, 3.0),
        )
    )

    assert polygon.perimeter == pytest.approx(14.0)


def test_polygon_centroid():
    polygon = Polygon(
        vertices=(
            Point(0.0, 0.0),
            Point(4.0, 0.0),
            Point(4.0, 3.0),
            Point(0.0, 3.0),
        )
    )

    assert polygon.centroid == Point(2.0, 1.5, 0.0)


def test_polygon_centroid_preserves_depth():
    polygon = Polygon(
        vertices=(
            Point(0.0, 0.0, 5.0),
            Point(4.0, 0.0, 5.0),
            Point(0.0, 4.0, 5.0),
        )
    )

    assert polygon.centroid == Point(
        4.0 / 3.0,
        4.0 / 3.0,
        5.0,
    )


def test_polygon_bounding_box():
    polygon = Polygon(
        vertices=(
            Point(1.0, 2.0, 3.0),
            Point(5.0, 2.0, 3.0),
            Point(5.0, 6.0, 3.0),
            Point(1.0, 6.0, 3.0),
        )
    )

    bounding_box = polygon.bounding_box

    assert bounding_box.minimum == Point(1.0, 2.0, 3.0)
    assert bounding_box.maximum == Point(5.0, 6.0, 3.0)


def test_polygon_is_immutable():
    polygon = Polygon(
        vertices=(
            Point(0.0, 0.0),
            Point(4.0, 0.0),
            Point(0.0, 4.0),
        )
    )

    with pytest.raises(FrozenInstanceError):
        setattr(polygon, "vertices", ())
