import numpy as np

from engine.core.transform import Transform


def test_default_transform_is_identity():
    transform = Transform()

    np.testing.assert_array_equal(
        transform.to_matrix(),
        np.eye(4),
    )


def test_translation():
    transform = Transform()
    transform.set_position(10, 20, 5)

    matrix = transform.to_matrix()

    np.testing.assert_array_equal(
        matrix[:3, 3],
        np.array([10, 20, 5]),
    )


def test_scale():
    transform = Transform()
    transform.scale = np.array([2.0, 3.0, 4.0])

    matrix = transform.to_matrix()

    np.testing.assert_array_equal(
        np.diag(matrix)[:3],
        np.array([2, 3, 4]),
    )


def test_rotation_90_degrees():
    transform = Transform(rotation=np.pi / 2)

    matrix = transform.to_matrix()

    point = np.array([1, 0, 0, 1])
    result = matrix @ point

    np.testing.assert_allclose(
        result[:3],
        np.array([0, 1, 0]),
        atol=1e-10,
    )
