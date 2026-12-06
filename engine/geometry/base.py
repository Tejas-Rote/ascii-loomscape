from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from engine.geometry.bounding_box import BoundingBox


class Geometry(ABC):
    """Abstract base class for all geometry types."""

    @property
    @abstractmethod
    def geometry_type(self) -> str: ...

    @property
    @abstractmethod
    def bounding_box(self) -> BoundingBox: ...
