from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Vector3 = NDArray[np.float64]
Vector2 = NDArray[np.float64]


@dataclass
class OrthographicCamera:
    """
    Orthographic camera for 2.5D scenes.

    The camera projects world coordinates onto a 2D viewport.

    Coordinate conventions:
        World:
            X increases right.
            Y increases up.
            Z represents depth.

        Viewport:
            X increases right.
            Y increases down.
            Origin is the top-left corner.

    view_height defines the visible vertical extent in world units.
    """

    width: int = 160
    height: int = 50

    position: Vector3 = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    view_height: float = 50.0
    zoom: float = 1.0

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Viewport dimensions must be positive.")

        if self.view_height <= 0:
            raise ValueError("View height must be positive.")

        if self.zoom <= 0:
            raise ValueError("Zoom must be positive.")

        if self.position.shape != (3,):
            raise ValueError("Camera position must have 3 coordinates.")
        else:
            self.position = np.asarray(
                self.position,
                dtype=np.float64,
            )

            if self.position.shape != (3,):
                raise ValueError("Camera position must have 3 coordinates.")

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def visible_height(self) -> float:
        return self.view_height / self.zoom

    @property
    def visible_width(self) -> float:
        return self.visible_height * self.aspect_ratio

    def world_to_viewport(
        self,
        point: Vector3,
    ) -> Vector3:
        """
        Project a world-space point into viewport coordinates.

        Returns:
            [viewport_x, viewport_y, relative_depth]

        Viewport coordinates are continuous. They are not yet
        rounded to character-grid indices.
        """

        point = np.asarray(point, dtype=np.float64)

        if point.shape != (3,):
            raise ValueError("World point must have 3 coordinates.")

        relative = point - self.position

        viewport_x = (relative[0] / self.visible_width + 0.5) * self.width

        viewport_y = (0.5 - relative[1] / self.visible_height) * self.height

        relative_depth = relative[2]

        return np.array(
            [viewport_x, viewport_y, relative_depth],
            dtype=np.float64,
        )

    def viewport_to_world(
        self,
        point: Vector3,
    ) -> Vector3:
        """
        Convert viewport coordinates back into world coordinates.

        The third coordinate represents relative depth.
        """

        point = np.asarray(point, dtype=np.float64)

        if point.shape != (3,):
            raise ValueError("Viewport point must have 3 coordinates.")

        relative_x = (point[0] / self.width - 0.5) * self.visible_width

        relative_y = (0.5 - point[1] / self.height) * self.visible_height

        relative_z = point[2]

        return self.position + np.array(
            [relative_x, relative_y, relative_z],
            dtype=np.float64,
        )
