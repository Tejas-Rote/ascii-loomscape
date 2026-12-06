import numpy as np
import pytest

from engine.animation.evaluator import interpolate


def test_scalar_interpolation():
    assert interpolate(0.0, 10.0, 0.5) == 5.0


def test_scalar_interpolation_at_boundaries():
    assert interpolate(2.0, 8.0, 0.0) == 2.0
    assert interpolate(2.0, 8.0, 1.0) == 8.0


def test_tuple_interpolation():
    result = interpolate(
        (0.0, 0.0, 0.0),
        (10.0, 5.0, 2.0),
        0.5,
    )

    assert result == (5.0, 2.5, 1.0)


def test_list_interpolation():
    result = interpolate([0.0, 2.0], [10.0, 6.0], 0.5)

    assert result == [5.0, 4.0]


def test_numpy_array_interpolation():
    result = interpolate(
        np.array([0.0, 2.0]),
        np.array([10.0, 6.0]),
        0.5,
    )

    np.testing.assert_array_equal(result, np.array([5.0, 4.0]))


@pytest.mark.parametrize("progress", [-0.1, 1.1])
def test_interpolation_rejects_invalid_progress(progress):
    with pytest.raises(ValueError):
        interpolate(0.0, 10.0, progress)


def test_interpolation_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        interpolate((0.0, 1.0), (1.0, 2.0, 3.0), 0.5)


def test_interpolation_rejects_non_finite_values():
    with pytest.raises(ValueError):
        interpolate(float("nan"), 10.0, 0.5)
