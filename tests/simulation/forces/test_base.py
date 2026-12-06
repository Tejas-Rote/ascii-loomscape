import numpy as np
import pytest

from engine.simulation.forces.base import (
    Force,
    validate_acceleration,
    validate_scene_time,
)


def test_force_is_abstract():
    with pytest.raises(TypeError):
        Force()  # type: ignore[abstract]


@pytest.mark.parametrize("scene_time", [0.0, 1.0, 10.5])
def test_validate_scene_time_accepts_valid_values(scene_time):
    validate_scene_time(scene_time)


@pytest.mark.parametrize(
    "scene_time",
    [-1.0, float("inf"), float("-inf"), float("nan")],
)
def test_validate_scene_time_rejects_invalid_values(scene_time):
    with pytest.raises(ValueError):
        validate_scene_time(scene_time)


def test_validate_acceleration_returns_independent_copy():
    original = np.array([0.0, 9.81, 0.0])

    result = validate_acceleration(original)

    np.testing.assert_array_equal(result, original)
    assert result is not original


@pytest.mark.parametrize(
    "acceleration",
    [
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([1.0, np.nan, 3.0]),
        np.array([1.0, np.inf, 3.0]),
    ],
)
def test_validate_acceleration_rejects_invalid_values(acceleration):
    with pytest.raises(ValueError):
        validate_acceleration(acceleration)
