from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import numpy as np

from engine.animation.base import Animation
from engine.animation.evaluator import evaluate_animation
from engine.core.evaluated_scene import (
    AnimatedProperty,
    EvaluatedObject,
    EvaluatedScene,
)
from engine.core.evaluated_transform import EvaluatedTransform
from engine.core.evaluation import EvaluationContext
from engine.core.scene_object import SceneObject
from engine.simulation.particle_system import ParticleSystem


def _freeze_value(value: Any) -> Any:
    """Create an immutable snapshot of an evaluated property value."""
    if isinstance(value, np.ndarray):
        result = value.copy()
        result.setflags(write=False)
        return result

    if isinstance(value, list):
        return tuple(_freeze_value(item) for item in value)

    if isinstance(value, tuple):
        return tuple(_freeze_value(item) for item in value)

    return value


def _apply_transform_animations(
    transform: EvaluatedTransform,
    animations: list[Animation],
    scene_time: float,
) -> EvaluatedTransform:
    """Apply animated transform properties to an evaluated local transform."""
    position = transform.position.copy()
    rotation = transform.rotation
    scale = transform.scale.copy()

    for animation in animations:
        path = animation.property_path.path
        value = evaluate_animation(animation, scene_time)

        if path == "transform.position":
            position = np.asarray(value, dtype=np.float64)

        elif path == "transform.rotation":
            rotation = float(value)

        elif path == "transform.scale":
            scale = np.asarray(value, dtype=np.float64)

    return EvaluatedTransform(
        position=position,
        rotation=rotation,
        scale=scale,
    )


@dataclass
class Scene:
    """Root container for all objects, animations, and evaluated systems."""

    name: str = "Untitled Scene"

    objects: list[SceneObject] = field(default_factory=list)

    animations: list[Animation] = field(default_factory=list, init=False)

    def _all_objects(self) -> list[SceneObject]:
        """Return all objects in the scene, including descendants."""
        result: list[SceneObject] = []

        def collect(obj: SceneObject) -> None:
            result.append(obj)

            for child in obj.children:
                collect(child)

        for obj in self.objects:
            collect(obj)

        return result

    def add(self, obj: SceneObject) -> None:
        if obj.parent is not None:
            raise ValueError("Cannot add an object that already has a parent.")

        if obj in self.objects:
            raise ValueError("Object already belongs to this scene.")

        self.objects.append(obj)

    def remove(self, obj: SceneObject) -> None:
        if obj not in self.objects:
            raise ValueError("Object does not belong to this scene.")

        descendant_ids: set[UUID] = set()

        def collect_descendants(current: SceneObject) -> None:
            descendant_ids.add(current.id)

            for child in current.children:
                collect_descendants(child)

        collect_descendants(obj)

        if any(animation.target.id in descendant_ids for animation in self.animations):
            raise ValueError("Cannot remove an object while it has associated animations.")

        self.objects.remove(obj)

    def find_by_name(self, name: str) -> SceneObject | None:
        for obj in self._all_objects():
            if obj.name == name:
                return obj

        return None

    def add_animation(self, animation: Animation) -> None:
        """Register an animation whose target belongs to this scene."""
        if not isinstance(animation.target, SceneObject):
            raise TypeError("Animation target must be a SceneObject.")

        if animation.target not in self._all_objects():
            raise ValueError("Animation target does not belong to this scene.")

        for existing in self.animations:
            same_target = existing.target is animation.target
            same_property = existing.property_path.path == animation.property_path.path

            if same_target and same_property:
                raise ValueError("An animation already controls this object's property.")

        self.animations.append(animation)

    def remove_animation(self, animation: Animation) -> None:
        """Remove an animation from the scene."""
        for index, existing in enumerate(self.animations):
            if existing is animation:
                self.animations.pop(index)
                return

        raise ValueError("Animation does not belong to this scene.")

    def evaluate(self, context: EvaluationContext) -> EvaluatedScene:
        """Evaluate the complete scene without modifying its definition."""
        evaluated_objects: list[EvaluatedObject] = []

        animations_by_target: dict[UUID, list[Animation]] = {}

        for animation in self.animations:
            animations_by_target.setdefault(animation.target.id, []).append(animation)

        def collect(
            obj: SceneObject,
            parent_world_matrix: np.ndarray | None = None,
            parent_visible: bool = True,
        ) -> None:
            base_transform = EvaluatedTransform.from_transform(obj.transform)

            object_animations = animations_by_target.get(obj.id, [])

            evaluated_transform = _apply_transform_animations(
                base_transform,
                object_animations,
                context.time,
            )

            local_matrix = evaluated_transform.to_matrix()

            if parent_world_matrix is None:
                world_matrix = local_matrix
            else:
                world_matrix = parent_world_matrix @ local_matrix

            world_matrix = world_matrix.copy()
            world_matrix.setflags(write=False)

            effective_visibility = parent_visible and obj.visible

            animated_properties = tuple(
                AnimatedProperty(
                    property_path=animation.property_path.path,
                    value=_freeze_value(evaluate_animation(animation, context.time)),
                )
                for animation in object_animations
            )

            particle_system = obj.get_component(ParticleSystem)
            particle_system_states = (
                (
                    particle_system.evaluate(
                        context.time,
                        world_matrix=world_matrix,
                    ),
                )
                if particle_system is not None
                else ()
            )

            evaluated_geometries = list(obj.geometries)
            procedural_evaluator = getattr(obj, "evaluate_geometry", None)
            if callable(procedural_evaluator):
                animated_values = {item.property_path: item.value for item in animated_properties}
                generated = (
                    procedural_evaluator(context, bloom=float(animated_values["bloom"]))
                    if "bloom" in animated_values
                    else procedural_evaluator(context)
                )
                evaluated_geometries.extend(generated)

            evaluated_objects.append(
                EvaluatedObject(
                    id=obj.id,
                    name=obj.name,
                    parent_id=obj.parent.id if obj.parent else None,
                    transform=evaluated_transform,
                    world_matrix=world_matrix,
                    visible=effective_visibility,
                    geometries=tuple(evaluated_geometries),
                    animated_properties=animated_properties,
                    particle_system_states=particle_system_states,
                    particle_system_spaces=(
                        (particle_system.emitter.space.value,)
                        if particle_system is not None
                        else ()
                    ),
                )
            )

            for child in obj.children:
                collect(
                    child,
                    parent_world_matrix=world_matrix,
                    parent_visible=effective_visibility,
                )

        for obj in self.objects:
            collect(obj)

        return EvaluatedScene(
            time=context.time,
            frame=context.frame,
            fps=context.fps,
            objects=tuple(evaluated_objects),
        )
