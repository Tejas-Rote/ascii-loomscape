from engine.core.camera import OrthographicCamera
from engine.core.evaluation import EvaluationContext
from engine.core.scene import Scene
from engine.core.scene_object import SceneObject
from engine.geometry.organic.surface import SurfacePatch
from engine.geometry.primitives.point import Point
from engine.rendering.ascii.renderer import ASCIIRenderer
from engine.rendering.config import RenderConfig, SamplingQuality


def test_surface_patch_renders():
    scene = Scene("Patch")
    obj = SceneObject("patch")
    obj.add_geometry(
        SurfacePatch((Point(-3, -2, 0), Point(3, -2, 1), Point(3, 2, 2), Point(-3, 2, 1)))
    )
    scene.add(obj)
    frame = ASCIIRenderer(
        RenderConfig(columns=40, rows=20, sampling_quality=SamplingQuality.PREVIEW)
    ).render(
        scene.evaluate(EvaluationContext.from_time(0)),
        OrthographicCamera(width=40, height=20, view_height=10),
    )
    assert any(c.character != " " for row in frame.cells for c in row)
