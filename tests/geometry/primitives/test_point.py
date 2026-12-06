from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from engine.geometry.primitives.point import Point


def test_point_creation():
    point = Point(1.0, 2.0, 3.0)

    assert point.x == 1.0
    assert point.y == 2.0
    assert point.z == 3.0


def test_point_defaults_to_zero_depth():
    point = Point(1.0, 2.0)

    assert point.z == 0.0


def test_point_coordinates_returns_numpy_array():
    point = Point(1.0, 2.0, 3.0)

    np.testing.assert_array_equal(
        point.coordinates,
        np.array([1.0, 2.0, 3.0]),
    )


@pytest.mark.parametrize(
    "coordinates",
    [
        (float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0),
        (0.0, 0.0, float("-inf")),
    ],
)
def test_point_rejects_non_finite_coordinates(coordinates):
    with pytest.raises(ValueError):
        Point(*coordinates)


def test_point_is_immutable():
    point = Point(1.0, 2.0, 3.0)

    with pytest.raises(FrozenInstanceError):
        setattr(point, "x", 5.0)
