from engine.core.camera import OrthographicCamera
from engine.core.evaluation import EvaluationContext
from engine.core.scene import Scene
from engine.core.scene_object import SceneObject
from engine.geometry.curves import CubicBezier
from engine.geometry.primitives.point import Point
from engine.rendering import ASCIIRenderer, RenderConfig


def test_cubic_bezier_sampling_has_expected_endpoints() -> None:
    curve = CubicBezier(Point(-1, 0), Point(-0.5, 1), Point(0.5, 1), Point(1, 0))
    points = curve.sample(segments=8)
    assert len(points) == 9
    assert points[0] == curve.start
    assert points[-1] == curve.end


def test_cubic_bezier_is_rasterized() -> None:
    scene = Scene()
    obj = SceneObject(name="curve")
    obj.add_geometry(CubicBezier(Point(-1, 0), Point(-0.5, 1), Point(0.5, 1), Point(1, 0)))
    scene.add(obj)
    frame = ASCIIRenderer(RenderConfig(columns=24, rows=12)).render(
        scene.evaluate(EvaluationContext.from_time(0)),
        OrthographicCamera(width=24, height=12, view_height=4),
    )
    assert any(cell.opacity > 0 for row in frame.cells for cell in row)
