from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from engine.geometry.primitives.line import Line
from engine.geometry.primitives.point import Point


def test_line_creation():
    start = Point(0.0, 0.0)
    end = Point(3.0, 4.0)

    line = Line(start, end)

    assert line.start == start
    assert line.end == end


def test_line_vector():
    line = Line(
        start=Point(1.0, 2.0, 3.0),
        end=Point(4.0, 6.0, 8.0),
    )

    np.testing.assert_array_equal(
        line.vector,
        np.array([3.0, 4.0, 5.0]),
    )


def test_line_length():
    line = Line(
        start=Point(0.0, 0.0, 0.0),
        end=Point(3.0, 4.0, 0.0),
    )

    assert line.length == pytest.approx(5.0)


def test_line_length_includes_depth():
    line = Line(
        start=Point(0.0, 0.0, 0.0),
        end=Point(2.0, 3.0, 6.0),
    )

    assert line.length == pytest.approx(7.0)


def test_line_direction():
    line = Line(
        start=Point(0.0, 0.0, 0.0),
        end=Point(3.0, 4.0, 0.0),
    )

    np.testing.assert_allclose(
        line.direction,
        np.array([0.6, 0.8, 0.0]),
    )


def test_line_direction_is_normalized():
    line = Line(
        start=Point(1.0, 2.0, 3.0),
        end=Point(4.0, 6.0, 8.0),
    )

    assert np.linalg.norm(line.direction) == pytest.approx(1.0)


def test_zero_length_line_has_zero_length():
    point = Point(1.0, 2.0, 3.0)
    line = Line(point, point)

    assert line.length == pytest.approx(0.0)


def test_zero_length_line_has_no_direction():
    point = Point(1.0, 2.0, 3.0)
    line = Line(point, point)

    with pytest.raises(ValueError):
        _ = line.direction


def test_line_midpoint():
    line = Line(
        start=Point(0.0, 2.0, 4.0),
        end=Point(4.0, 6.0, 8.0),
    )

    assert line.midpoint == Point(2.0, 4.0, 6.0)


def test_line_is_immutable():
    line = Line(
        start=Point(0.0, 0.0),
        end=Point(1.0, 1.0),
    )

    with pytest.raises(FrozenInstanceError):
        setattr(line, "start", Point(2.0, 2.0))
