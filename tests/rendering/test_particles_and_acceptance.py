from dataclasses import replace

from engine.core.camera import OrthographicCamera
from engine.core.evaluation import EvaluationContext
from engine.rendering import ASCIIRenderer, RenderConfig, RenderStyle, SamplingQuality
from examples.particle_system.drifting_particles import create_firefly_meadow


def test_particle_system_space_is_preserved_in_evaluated_snapshot() -> None:
    scene = create_firefly_meadow()
    evaluated = scene.evaluate(EvaluationContext.from_time(2.0))
    left = evaluated.find_by_name("Left Fireflies")
    right = evaluated.find_by_name("Right Fireflies")
    assert left is not None and right is not None
    assert left.particle_system_spaces == ("local",)
    assert right.particle_system_spaces == ("world",)


def test_renderer_rasterizes_evaluated_particles() -> None:
    scene = create_firefly_meadow()
    evaluated = scene.evaluate(EvaluationContext.from_time(2.0))
    particle_objects = tuple(
        replace(obj, geometries=()) for obj in evaluated.objects if obj.particle_system_states
    )
    particle_only = replace(evaluated, objects=particle_objects)
    frame = ASCIIRenderer(
        RenderConfig(columns=80, rows=30, sampling_quality=SamplingQuality.PREVIEW)
    ).render(
        particle_only,
        OrthographicCamera(width=80, height=30, view_height=12.0),
        particle_style=RenderStyle((255, 220, 100), opacity=0.9),
    )
    assert any(cell.opacity > 0 for row in frame.cells for cell in row)


def test_rendering_same_timestamp_is_deterministic() -> None:
    scene = create_firefly_meadow()
    config = RenderConfig(columns=48, rows=18, sampling_quality=SamplingQuality.PREVIEW)
    renderer = ASCIIRenderer(config)
    camera = OrthographicCamera(width=48, height=18, view_height=12.0)
    at_two_a = renderer.render(scene.evaluate(EvaluationContext.from_time(2.0)), camera)
    at_one = renderer.render(scene.evaluate(EvaluationContext.from_time(1.0)), camera)
    at_two_b = renderer.render(scene.evaluate(EvaluationContext.from_time(2.0)), camera)
    assert at_two_a == at_two_b
    assert at_one == renderer.render(scene.evaluate(EvaluationContext.from_time(1.0)), camera)


def test_rendering_does_not_change_scene_definition() -> None:
    scene = create_firefly_meadow()
    before = len(scene.objects)
    evaluated = scene.evaluate(EvaluationContext.from_time(2.0))
    config = RenderConfig(columns=40, rows=16, sampling_quality=SamplingQuality.PREVIEW)
    ASCIIRenderer(config).render(
        evaluated, OrthographicCamera(width=40, height=16, view_height=12.0)
    )
    assert len(scene.objects) == before
