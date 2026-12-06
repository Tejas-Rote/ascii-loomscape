from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from engine.core.transform import Transform
from engine.geometry.base import Geometry


@dataclass
class SceneObject:
    """Base class for objects managed by the scene graph."""

    name: str

    id: UUID = field(default_factory=uuid4, init=False)

    transform: Transform = field(default_factory=Transform)

    parent: SceneObject | None = field(
        default=None,
        init=False,
        repr=False,
    )

    children: list[SceneObject] = field(
        default_factory=list,
        init=False,
        repr=False,
    )

    components: dict[str, Any] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    geometries: list[Geometry] = field(
        default_factory=list,
        init=False,
        repr=False,
    )

    visible: bool = True

    def add_child(self, child: SceneObject) -> None:
        if child is self:
            raise ValueError("An object cannot be its own child.")

        if child.parent is not None:
            raise ValueError("Object already belongs to another parent.")

        ancestor: SceneObject | None = self

        while ancestor is not None:
            if ancestor is child:
                raise ValueError("Adding this child would create a cycle.")
            ancestor = ancestor.parent

        child.parent = self
        self.children.append(child)

    def remove_child(self, child: SceneObject) -> None:
        if child not in self.children:
            raise ValueError("Object is not a child of this parent.")

        self.children.remove(child)
        child.parent = None

    def add_component(self, component: Any) -> None:
        component_type = type(component).__name__

        if component_type in self.components:
            raise ValueError(f"Component {component_type} already exists.")

        self.components[component_type] = component

    def get_component(self, component_type: type) -> Any | None:
        return self.components.get(component_type.__name__)

    def add_geometry(self, geometry: Geometry) -> None:
        """Add a geometry instance to this object's local geometry collection."""
        if not isinstance(geometry, Geometry):
            raise TypeError("Only Geometry instances can be added.")

        self.geometries.append(geometry)

    def remove_geometry(self, geometry: Geometry) -> None:
        """Remove a geometry instance from this object's collection."""
        if geometry not in self.geometries:
            raise ValueError("Geometry does not belong to this object.")

        self.geometries.remove(geometry)

    @property
    def world_matrix(self):
        """Calculate the transformation matrix in world space."""
        local_matrix = self.transform.to_matrix()

        if self.parent is None:
            return local_matrix

        return self.parent.world_matrix @ local_matrix
