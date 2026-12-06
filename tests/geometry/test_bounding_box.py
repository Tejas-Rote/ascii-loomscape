from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from engine.geometry.bounding_box import BoundingBox
from engine.geometry.primitives.point import Point


def test_bounding_box_creation():
    box = BoundingBox(
        minimum=Point(0.0, 0.0, 0.0),
        maximum=Point(4.0, 3.0, 2.0),
    )

    assert box.minimum == Point(0.0, 0.0, 0.0)
    assert box.maximum == Point(4.0, 3.0, 2.0)


def test_bounding_box_rejects_invalid_bounds():
    with pytest.raises(ValueError):
        BoundingBox(
            minimum=Point(5.0, 0.0, 0.0),
            maximum=Point(4.0, 3.0, 2.0),
        )


def test_bounding_box_allows_zero_size_dimensions():
    box = BoundingBox(
        minimum=Point(1.0, 2.0, 3.0),
        maximum=Point(1.0, 2.0, 3.0),
    )

    np.testing.assert_array_equal(
        box.size,
        np.array([0.0, 0.0, 0.0]),
    )


def test_bounding_box_size():
    box = BoundingBox(
        minimum=Point(1.0, 2.0, 3.0),
        maximum=Point(5.0, 8.0, 10.0),
    )

    np.testing.assert_array_equal(
        box.size,
        np.array([4.0, 6.0, 7.0]),
    )


def test_bounding_box_center():
    box = BoundingBox(
        minimum=Point(0.0, 0.0, 0.0),
        maximum=Point(4.0, 6.0, 8.0),
    )

    assert box.center == Point(2.0, 3.0, 4.0)


def test_bounding_box_contains_point():
    box = BoundingBox(
        minimum=Point(0.0, 0.0, 0.0),
        maximum=Point(4.0, 4.0, 4.0),
    )

    assert box.contains(Point(2.0, 2.0, 2.0))


def test_bounding_box_contains_boundary_point():
    box = BoundingBox(
        minimum=Point(0.0, 0.0, 0.0),
        maximum=Point(4.0, 4.0, 4.0),
    )

    assert box.contains(Point(0.0, 4.0, 2.0))


def test_bounding_box_rejects_point_outside():
    box = BoundingBox(
        minimum=Point(0.0, 0.0, 0.0),
        maximum=Point(4.0, 4.0, 4.0),
    )

    assert not box.contains(Point(5.0, 2.0, 2.0))


def test_bounding_box_union():
    first = BoundingBox(
        minimum=Point(0.0, 0.0, 0.0),
        maximum=Point(2.0, 2.0, 2.0),
    )

    second = BoundingBox(
        minimum=Point(1.0, 1.0, 1.0),
        maximum=Point(4.0, 5.0, 6.0),
    )

    result = first.union(second)

    assert result.minimum == Point(0.0, 0.0, 0.0)
    assert result.maximum == Point(4.0, 5.0, 6.0)


def test_bounding_boxes_intersect():
    first = BoundingBox(
        minimum=Point(0.0, 0.0, 0.0),
        maximum=Point(3.0, 3.0, 3.0),
    )

    second = BoundingBox(
        minimum=Point(2.0, 2.0, 2.0),
        maximum=Point(5.0, 5.0, 5.0),
    )

    assert first.intersects(second)


def test_bounding_boxes_touch_at_boundary():
    first = BoundingBox(
        minimum=Point(0.0, 0.0, 0.0),
        maximum=Point(2.0, 2.0, 2.0),
    )

    second = BoundingBox(
        minimum=Point(2.0, 0.0, 0.0),
        maximum=Point(4.0, 2.0, 2.0),
    )

    assert first.intersects(second)


def test_bounding_boxes_do_not_intersect():
    first = BoundingBox(
        minimum=Point(0.0, 0.0, 0.0),
        maximum=Point(1.0, 1.0, 1.0),
    )

    second = BoundingBox(
        minimum=Point(2.0, 2.0, 2.0),
        maximum=Point(3.0, 3.0, 3.0),
    )

    assert not first.intersects(second)


def test_bounding_box_is_immutable():
    box = BoundingBox(
        minimum=Point(0.0, 0.0, 0.0),
        maximum=Point(4.0, 4.0, 4.0),
    )

    with pytest.raises(FrozenInstanceError):
        setattr(box, "minimum", Point(1.0, 1.0, 1.0))
