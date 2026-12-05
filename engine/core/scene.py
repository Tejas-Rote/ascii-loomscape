from dataclasses import dataclass, field

from engine.core.scene_object import SceneObject
from engine.core.evaluated_scene import (
    EvaluatedObject,
    EvaluatedScene,
)
from engine.core.evaluation import EvaluationContext


@dataclass
class Scene:
    """
    Root container for all objects in a scene.
    """

    name: str = "Untitled Scene"

    objects: list[SceneObject] = field(default_factory=list)

    def add(self, obj: SceneObject) -> None:
        if obj.parent is not None:
            raise ValueError("Cannot add an object that already has a parent.")

        if obj in self.objects:
            raise ValueError("Object already belongs to this scene.")

        self.objects.append(obj)

    def remove(self, obj: SceneObject) -> None:
        if obj not in self.objects:
            raise ValueError("Object does not belong to this scene.")

        self.objects.remove(obj)

    def find_by_name(self, name: str) -> SceneObject | None:
        def search(objects: list[SceneObject]) -> SceneObject | None:
            for obj in objects:
                if obj.name == name:
                    return obj

                result = search(obj.children)
                if result is not None:
                    return result

            return None

        return search(self.objects)

    def evaluate(self, context: EvaluationContext) -> EvaluatedScene:
        """
        Evaluate the scene at a specific timestamp.

        The persistent scene definition is not modified.
        """

        evaluated_objects: list[EvaluatedObject] = []

        def collect(
            obj: SceneObject,
            parent_visible: bool = True,
        ) -> None:

            world_matrix = obj.world_matrix.copy()
            world_matrix.setflags(write=False)

            effective_visibility = parent_visible and obj.visible

            evaluated_objects.append(
                EvaluatedObject(
                    id=obj.id,
                    name=obj.name,
                    parent_id=obj.parent.id if obj.parent else None,
                    world_matrix=world_matrix,
                    visible=effective_visibility,
                )
            )

            for child in obj.children:
                collect(child, effective_visibility)

        for obj in self.objects:
            collect(obj)

        return EvaluatedScene(
            time=context.time,
            frame=context.frame,
            fps=context.fps,
            objects=tuple(evaluated_objects),
        )
