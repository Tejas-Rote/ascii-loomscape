import numpy as np
from numpy.typing import NDArray

Vector3 = NDArray[np.float64]
Matrix4 = NDArray[np.float64]


def _validate_vector3(value: Vector3 | tuple[float, float, float]) -> Vector3:
    vector = np.asarray(value, dtype=np.float64)

    if vector.shape != (3,):
        raise ValueError("Expected a 3D vector")

    if not np.all(np.isfinite(vector)):
        raise ValueError("Vector values must be finite")

    return vector


def _validate_matrix4(value: Matrix4) -> Matrix4:
    matrix = np.asarray(value, dtype=np.float64)

    if matrix.shape != (4, 4):
        raise ValueError("Expected a 4x4 transformation matrix")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix values must be finite")

    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError("Invalid homogeneous transformation matrix")

    if abs(np.linalg.det(matrix[:3, :3])) < 1e-12:
        raise ValueError("Transformation matrix must be invertible")

    return matrix


def transform_position(
    position: Vector3 | tuple[float, float, float],
    matrix: Matrix4,
) -> Vector3:
    """Transform a position, including translation."""
    point = _validate_vector3(position)
    transform = _validate_matrix4(matrix)

    homogeneous = np.append(point, 1.0)
    result = transform @ homogeneous

    return result[:3].copy()


def transform_vector(
    vector: Vector3 | tuple[float, float, float],
    matrix: Matrix4,
) -> Vector3:
    """Transform a direction or velocity without translation."""
    direction = _validate_vector3(vector)
    transform = _validate_matrix4(matrix)

    homogeneous = np.append(direction, 0.0)
    result = transform @ homogeneous

    return result[:3].copy()


def local_to_world_position(
    position: Vector3 | tuple[float, float, float],
    world_matrix: Matrix4,
) -> Vector3:
    """Convert a local-space position into world space."""
    return transform_position(position, world_matrix)


def world_to_local_position(
    position: Vector3 | tuple[float, float, float],
    world_matrix: Matrix4,
) -> Vector3:
    """Convert a world-space position into local space."""
    transform = _validate_matrix4(world_matrix)
    inverse = np.asarray(
        np.linalg.inv(transform),
        dtype=np.float64,
    )

    return transform_position(position, inverse)


def local_to_world_vector(
    vector: Vector3 | tuple[float, float, float],
    world_matrix: Matrix4,
) -> Vector3:
    """Convert a local-space vector into world space."""
    return transform_vector(vector, world_matrix)


def world_to_local_vector(
    vector: Vector3 | tuple[float, float, float],
    world_matrix: Matrix4,
) -> Vector3:
    """Convert a world-space vector into local space."""
    transform = _validate_matrix4(world_matrix)
    inverse = np.asarray(
        np.linalg.inv(transform),
        dtype=np.float64,
    )

    return transform_vector(vector, inverse)


def world_to_local_acceleration(
    acceleration: Vector3 | tuple[float, float, float],
    world_matrix: Matrix4,
) -> Vector3:
    """Convert world-space acceleration into local-space acceleration."""
    return world_to_local_vector(acceleration, world_matrix)
