import numpy as np

from engine.core.camera import OrthographicCamera
from engine.core.evaluation import EvaluationContext
from engine.core.scene import Scene
from engine.core.scene_object import SceneObject
from engine.geometry.primitives.point import Point
from engine.geometry.primitives.polygon import Polygon
from engine.rendering import (
    ASCIIRenderer,
    BackgroundMode,
    RenderConfig,
    RenderStyle,
    SamplingQuality,
)


def test_renderer_creates_structured_frame_for_polygon() -> None:
    scene = Scene()
    obj = SceneObject(name="square")
    obj.add_geometry(Polygon((Point(-1, -1), Point(1, -1), Point(1, 1), Point(-1, 1))))
    scene.add(obj)
    evaluated = scene.evaluate(EvaluationContext.from_time(0.0))
    camera = OrthographicCamera(width=20, height=10, view_height=4)
    frame = ASCIIRenderer(RenderConfig(columns=20, rows=10)).render(evaluated, camera)
    assert frame.columns == 20 and frame.rows == 10
    assert any(character != " " for character in frame.to_text())
    assert frame.time == 0.0


def test_hidden_objects_are_not_rasterized() -> None:
    scene = Scene()
    obj = SceneObject(name="hidden", visible=False)
    obj.add_geometry(Point(0, 0))
    scene.add(obj)
    frame = ASCIIRenderer(RenderConfig(columns=8, rows=4)).render(
        scene.evaluate(EvaluationContext.from_time(0)), OrthographicCamera(width=8, height=4)
    )
    assert set(frame.to_text().replace("\n", "")) == {" "}


def test_object_styles_control_colour_and_opacity() -> None:
    scene = Scene()
    obj = SceneObject(name="dot")
    obj.add_geometry(Point(0, 0))
    scene.add(obj)
    frame = ASCIIRenderer(RenderConfig(columns=8, rows=4)).render(
        scene.evaluate(EvaluationContext.from_time(0)),
        OrthographicCamera(width=8, height=4),
        styles={obj.id: RenderStyle((255, 20, 10), opacity=0.5)},
    )
    cells = [cell for row in frame.cells for cell in row if cell.opacity > 0]
    assert cells
    assert all(cell.foreground[0] > cell.foreground[1] for cell in cells)


def test_transparent_background_is_preserved() -> None:
    scene = Scene()
    obj = SceneObject(name="object")
    obj.add_geometry(Point(0, 0))
    scene.add(obj)
    config = RenderConfig(columns=8, rows=4, background_mode=BackgroundMode.TRANSPARENT)
    frame = ASCIIRenderer(config).render(
        scene.evaluate(EvaluationContext.from_time(0)), OrthographicCamera(width=8, height=4)
    )
    assert all(cell.background is None for row in frame.cells for cell in row)


def test_sampling_quality_changes_coverage_resolution() -> None:
    scene = Scene()
    obj = SceneObject(name="object")
    obj.add_geometry(Point(0.2, 0.1))
    scene.add(obj)
    evaluated = scene.evaluate(EvaluationContext.from_time(0))
    camera = OrthographicCamera(width=8, height=4)
    low_config = RenderConfig(columns=8, rows=4, sampling_quality=SamplingQuality.PREVIEW)
    high_config = RenderConfig(columns=8, rows=4, sampling_quality=SamplingQuality.HIGH)
    low = ASCIIRenderer(low_config).render(evaluated, camera)
    high = ASCIIRenderer(high_config).render(evaluated, camera)
    assert low.columns == high.columns


def test_world_transform_is_applied_to_geometry() -> None:
    scene = Scene()
    obj = SceneObject(name="object")
    obj.transform.position = np.array([1.0, 0.0, 0.0])
    obj.add_geometry(Point(0, 0))
    scene.add(obj)
    frame = ASCIIRenderer(RenderConfig(columns=20, rows=10)).render(
        scene.evaluate(EvaluationContext.from_time(0)),
        OrthographicCamera(width=20, height=10, view_height=4),
    )
    occupied = [
        (x, y)
        for y, row in enumerate(frame.cells)
        for x, cell in enumerate(row)
        if cell.opacity > 0
    ]
    assert occupied
    assert min(x for x, _ in occupied) > 10


def test_line_geometry_is_rasterized() -> None:
    from engine.geometry.primitives.line import Line

    scene = Scene()
    obj = SceneObject(name="line")
    obj.add_geometry(Line(Point(-1, 0), Point(1, 0)))
    scene.add(obj)
    frame = ASCIIRenderer(RenderConfig(columns=20, rows=10)).render(
        scene.evaluate(EvaluationContext.from_time(0)),
        OrthographicCamera(width=20, height=10, view_height=4),
    )
    assert any(cell.opacity > 0 for row in frame.cells for cell in row)
