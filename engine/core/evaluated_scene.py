from dataclasses import dataclass
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

Matrix4 = NDArray[np.float64]


@dataclass(frozen=True)
class EvaluatedObject:
    """
    Immutable snapshot of a scene object at a particular time.
    """

    id: UUID
    name: str
    parent_id: UUID | None
    world_matrix: Matrix4
    visible: bool


@dataclass(frozen=True)
class EvaluatedScene:
    """
    Snapshot of the complete scene at a specific timestamp.

    This is the representation consumed by future rendering systems.
    """

    time: float
    frame: int
    fps: float
    objects: tuple[EvaluatedObject, ...]

    def find_by_id(self, object_id: UUID) -> EvaluatedObject | None:
        for obj in self.objects:
            if obj.id == object_id:
                return obj

        return None

    def find_by_name(self, name: str) -> EvaluatedObject | None:
        for obj in self.objects:
            if obj.name == name:
                return obj

        return None
