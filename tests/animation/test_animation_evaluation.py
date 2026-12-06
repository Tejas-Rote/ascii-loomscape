import pytest

from engine.animation.base import Animation, PropertyPath
from engine.animation.easing import EasingFunction, ease_in_quad
from engine.animation.evaluator import evaluate_animation
from engine.animation.keyframe import Keyframe
from engine.animation.timeline import Timeline
from engine.core.scene_object import SceneObject


def create_timeline():
    timeline = Timeline()
    timeline.add_keyframe(Keyframe(0.0, 0.0))
    timeline.add_keyframe(Keyframe(2.0, 10.0))
    timeline.add_keyframe(Keyframe(5.0, 20.0))
    return timeline


def create_animation(
    start_time: float = 0.0,
    easing: EasingFunction | None = None,
) -> Animation:
    target = SceneObject(name="Test")
    property_path = PropertyPath("transform.position")
    timeline = create_timeline()

    if easing is None:
        return Animation(
            target=target,
            property_path=property_path,
            timeline=timeline,
            start_time=start_time,
        )

    return Animation(
        target=target,
        property_path=property_path,
        timeline=timeline,
        start_time=start_time,
        easing=easing,
    )


def test_evaluate_at_animation_start():
    animation = create_animation()

    assert evaluate_animation(animation, 0.0) == 0.0


def test_evaluate_at_first_segment_midpoint():
    animation = create_animation()

    assert evaluate_animation(animation, 1.0) == 5.0


def test_evaluate_at_second_segment_midpoint():
    animation = create_animation()

    assert evaluate_animation(animation, 3.5) == 15.0


def test_evaluate_at_intermediate_keyframe():
    animation = create_animation()

    assert evaluate_animation(animation, 2.0) == 10.0


def test_evaluate_at_animation_end():
    animation = create_animation()

    assert evaluate_animation(animation, 5.0) == 20.0


def test_evaluate_before_animation_starts():
    animation = create_animation(start_time=3.0)

    assert evaluate_animation(animation, 1.0) == 0.0


def test_evaluate_after_animation_ends():
    animation = create_animation(start_time=3.0)

    assert evaluate_animation(animation, 10.0) == 20.0


def test_evaluate_with_delayed_start():
    animation = create_animation(start_time=3.0)

    assert evaluate_animation(animation, 4.0) == 5.0
    assert evaluate_animation(animation, 6.5) == 15.0


def test_evaluate_with_nonzero_first_keyframe_time():
    timeline = Timeline()
    timeline.add_keyframe(Keyframe(2.0, 10.0))
    timeline.add_keyframe(Keyframe(4.0, 30.0))

    animation = Animation(
        target=SceneObject(name="Test"),
        property_path=PropertyPath("transform.position"),
        timeline=timeline,
        start_time=5.0,
    )

    assert evaluate_animation(animation, 5.0) == 10.0
    assert evaluate_animation(animation, 6.0) == 20.0
    assert evaluate_animation(animation, 7.0) == 30.0


def test_evaluate_applies_easing_per_segment():
    animation = create_animation(easing=ease_in_quad)

    # First segment: progress = 0.5
    # ease_in_quad(0.5) = 0.25
    # Interpolation: 0 + (10 - 0) * 0.25 = 2.5
    assert evaluate_animation(animation, 1.0) == 2.5


def test_evaluate_rejects_non_finite_scene_time():
    animation = create_animation()

    with pytest.raises(ValueError):
        evaluate_animation(animation, float("nan"))

    with pytest.raises(ValueError):
        evaluate_animation(animation, float("inf"))


def test_evaluation_does_not_mutate_target():
    animation = create_animation()
    original_position = animation.target.transform.position.copy()

    evaluate_animation(animation, 2.5)

    assert (animation.target.transform.position == original_position).all()
