from dataclasses import dataclass
from typing import Any
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from engine.core.evaluated_transform import EvaluatedTransform
from engine.geometry.base import Geometry
from engine.simulation.state import ParticleSystemState

Matrix4 = NDArray[np.float64]


@dataclass(frozen=True)
class AnimatedProperty:
    """An evaluated animated property belonging to a scene object."""

    property_path: str
    value: Any


@dataclass(frozen=True)
class EvaluatedObject:
    """Immutable snapshot of a scene object at a particular time."""

    id: UUID
    name: str
    parent_id: UUID | None
    transform: EvaluatedTransform
    world_matrix: Matrix4
    visible: bool
    geometries: tuple[Geometry, ...]
    animated_properties: tuple[AnimatedProperty, ...] = ()
    particle_system_states: tuple[ParticleSystemState, ...] = ()
    particle_system_spaces: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluatedScene:
    """Snapshot of the complete scene at a specific timestamp."""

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
