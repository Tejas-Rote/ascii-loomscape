from engine.animation.base import Animation, PropertyPath
from engine.animation.keyframe import Keyframe
from engine.animation.timeline import Timeline
from engine.core.evaluation import EvaluationContext
from engine.core.scene import Scene
from engine.geometry.organic.rose import Rose, RoseConfig


def make_scene():
    scene = Scene("Rose test")
    rose = Rose(config=RoseConfig(seed=9, petals_per_layer=(5, 7)), bloom=0)
    scene.add(rose)
    scene.add_animation(
        Animation(
            target=rose,
            property_path=PropertyPath("bloom"),
            timeline=Timeline([Keyframe(0, 0.0), Keyframe(4, 1.0)]),
        )
    )
    return scene, rose


def test_scene_evaluates_procedural_geometry():
    scene, rose = make_scene()
    evaluated = scene.evaluate(EvaluationContext.from_time(1)).find_by_id(rose.id)
    assert evaluated is not None and evaluated.geometries


def test_bloom_animation_changes_geometry_without_mutating_object():
    scene, rose = make_scene()
    closed = scene.evaluate(EvaluationContext.from_time(0)).find_by_id(rose.id)
    opened = scene.evaluate(EvaluationContext.from_time(4)).find_by_id(rose.id)
    assert closed is not None and opened is not None
    assert closed.geometries != opened.geometries
    assert rose.bloom == 0


def test_out_of_order_evaluation_is_deterministic():
    scene, rose = make_scene()
    a = scene.evaluate(EvaluationContext.from_time(3)).find_by_id(rose.id)
    scene.evaluate(EvaluationContext.from_time(0.5))
    b = scene.evaluate(EvaluationContext.from_time(3)).find_by_id(rose.id)
    assert a is not None and b is not None and a.geometries == b.geometries


def test_rose_camera_frames_stem_and_bloom_head():
    from examples.procedural_rose.blooming_rose import create_rose_camera

    camera = create_rose_camera()
    lower = camera.position[1] - camera.visible_height / 2
    upper = camera.position[1] + camera.visible_height / 2

    assert lower <= 0.0
    assert upper >= 18.0
