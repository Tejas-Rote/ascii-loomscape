import numpy as np
import pytest

from engine.core.transform import Transform
from engine.simulation.transforms import (
    local_to_world_position,
    local_to_world_vector,
    world_to_local_acceleration,
    world_to_local_position,
    world_to_local_vector,
)


def test_local_to_world_position_applies_translation():
    transform = Transform(position=np.array([10.0, 5.0, 2.0]))

    result = local_to_world_position(
        (1.0, 2.0, 3.0),
        transform.to_matrix(),
    )

    np.testing.assert_allclose(result, [11.0, 7.0, 5.0])


def test_world_to_local_position_removes_translation():
    transform = Transform(position=np.array([10.0, 5.0, 2.0]))

    result = world_to_local_position(
        (11.0, 7.0, 5.0),
        transform.to_matrix(),
    )

    np.testing.assert_allclose(result, [1.0, 2.0, 3.0])


def test_local_to_world_vector_ignores_translation():
    transform = Transform(position=np.array([10.0, 5.0, 2.0]))

    result = local_to_world_vector(
        (1.0, 2.0, 3.0),
        transform.to_matrix(),
    )

    np.testing.assert_allclose(result, [1.0, 2.0, 3.0])


def test_world_to_local_vector_ignores_translation():
    transform = Transform(position=np.array([10.0, 5.0, 2.0]))

    result = world_to_local_vector(
        (1.0, 2.0, 3.0),
        transform.to_matrix(),
    )

    np.testing.assert_allclose(result, [1.0, 2.0, 3.0])


def test_local_to_world_position_applies_scale():
    transform = Transform(scale=np.array([2.0, 3.0, 4.0]))

    result = local_to_world_position(
        (1.0, 1.0, 1.0),
        transform.to_matrix(),
    )

    np.testing.assert_allclose(result, [2.0, 3.0, 4.0])


def test_local_to_world_vector_applies_rotation():
    transform = Transform(rotation=np.pi / 2.0)

    result = local_to_world_vector(
        (1.0, 0.0, 0.0),
        transform.to_matrix(),
    )

    np.testing.assert_allclose(result, [0.0, 1.0, 0.0], atol=1e-10)


def test_world_to_local_acceleration_converts_world_gravity():
    transform = Transform(rotation=np.pi / 2.0)

    result = world_to_local_acceleration(
        (0.0, -9.81, 0.0),
        transform.to_matrix(),
    )

    np.testing.assert_allclose(result, [-9.81, 0.0, 0.0], atol=1e-10)


def test_position_round_trip():
    transform = Transform(
        position=np.array([4.0, 5.0, 6.0]),
        rotation=0.7,
        scale=np.array([2.0, 3.0, 1.5]),
    )

    original = np.array([1.0, 2.0, 3.0])

    world = local_to_world_position(original, transform.to_matrix())
    recovered = world_to_local_position(world, transform.to_matrix())

    np.testing.assert_allclose(recovered, original)


def test_vector_round_trip():
    transform = Transform(
        position=np.array([4.0, 5.0, 6.0]),
        rotation=0.7,
        scale=np.array([2.0, 3.0, 1.5]),
    )

    original = np.array([1.0, 2.0, 3.0])

    world = local_to_world_vector(original, transform.to_matrix())
    recovered = world_to_local_vector(world, transform.to_matrix())

    np.testing.assert_allclose(recovered, original)


@pytest.mark.parametrize(
    "position",
    [
        (1.0, 2.0),
        (1.0, 2.0, 3.0, 4.0),
        (np.nan, 0.0, 0.0),
        (np.inf, 0.0, 0.0),
    ],
)
def test_position_conversion_rejects_invalid_vectors(position):
    transform = Transform()

    with pytest.raises(ValueError):
        local_to_world_position(position, transform.to_matrix())


def test_position_conversion_rejects_invalid_matrix_shape():
    with pytest.raises(ValueError):
        local_to_world_position(
            (1.0, 2.0, 3.0),
            np.eye(3),
        )


def test_position_conversion_rejects_singular_matrix():
    singular = np.eye(4)
    singular[0, 0] = 0.0

    with pytest.raises(ValueError):
        world_to_local_position((1.0, 2.0, 3.0), singular)
