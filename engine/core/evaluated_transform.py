from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from engine.core.transform import Transform

Vector3 = NDArray[np.float64]
Matrix4 = NDArray[np.float64]


def _readonly_vector3(value: Vector3) -> Vector3:
    """Return a validated, read-only copy of a 3D vector."""
    result = np.asarray(value, dtype=np.float64).copy()

    if result.shape != (3,):
        raise ValueError("Transform vectors must have shape (3,).")

    if not np.all(np.isfinite(result)):
        raise ValueError("Transform vectors must contain finite values.")

    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class EvaluatedTransform:
    """Immutable local transform evaluated at a specific timestamp."""

    position: Vector3
    rotation: float
    scale: Vector3

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "position",
            _readonly_vector3(self.position),
        )

        object.__setattr__(
            self,
            "scale",
            _readonly_vector3(self.scale),
        )

        if not np.isfinite(self.rotation):
            raise ValueError("Transform rotation must be finite.")

    @classmethod
    def from_transform(cls, transform: Transform) -> EvaluatedTransform:
        """Create an evaluated snapshot from a regular Transform."""
        return cls(
            position=transform.position,
            rotation=transform.rotation,
            scale=transform.scale,
        )

    def to_matrix(self) -> Matrix4:
        """Construct the local transformation matrix using T × R × S."""

        cos_theta = np.cos(self.rotation)
        sin_theta = np.sin(self.rotation)

        translation = np.eye(4, dtype=np.float64)
        translation[:3, 3] = self.position

        rotation = np.eye(4, dtype=np.float64)
        rotation[0, 0] = cos_theta
        rotation[0, 1] = -sin_theta
        rotation[1, 0] = sin_theta
        rotation[1, 1] = cos_theta

        scale = np.eye(4, dtype=np.float64)
        scale[0, 0] = self.scale[0]
        scale[1, 1] = self.scale[1]
        scale[2, 2] = self.scale[2]

        return translation @ rotation @ scale
