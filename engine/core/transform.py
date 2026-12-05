from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Vector3 = NDArray[np.float64]
Matrix4 = NDArray[np.float64]


def _vector3(value: tuple[float, float, float]) -> Vector3:
    return np.asarray(value, dtype=np.float64)


@dataclass
class Transform:
    """
    Local spatial transformation of a scene object.

    Coordinates:
        X: horizontal
        Y: vertical
        Z: depth

    Rotation is measured in radians around the Z-axis.
    """

    position: Vector3 = field(default_factory=lambda: _vector3((0.0, 0.0, 0.0)))

    rotation: float = 0.0

    scale: Vector3 = field(default_factory=lambda: _vector3((1.0, 1.0, 1.0)))

    def translate(
        self,
        x: float,
        y: float,
        z: float = 0.0,
    ) -> None:
        self.position += _vector3((x, y, z))

    def set_position(
        self,
        x: float,
        y: float,
        z: float = 0.0,
    ) -> None:
        self.position = _vector3((x, y, z))

    def to_matrix(self) -> Matrix4:
        """
        Construct the local transformation matrix.

        Transformation order: Translation × Rotation × Scale.
        """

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
