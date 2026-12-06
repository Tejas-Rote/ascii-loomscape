from dataclasses import FrozenInstanceError

import pytest

from engine.animation.base import Animation, PropertyPath
from engine.animation.easing import ease_in_quad
from engine.animation.keyframe import Keyframe
from engine.animation.timeline import Timeline
from engine.core.scene_object import SceneObject

# ---------------------------------------------------------
# PropertyPath tests
# ---------------------------------------------------------


def test_property_path_segments():
    path = PropertyPath("transform.position")

    assert path.segments == ("transform", "position")


def test_property_path_reads_nested_attribute():
    obj = SceneObject(name="Test")

    path = PropertyPath("transform.position")

    assert path.get_value(obj) is obj.transform.position


@pytest.mark.parametrize(
    "invalid_path",
    [
        "",
        ".transform",
        "transform.",
        "transform..position",
        "_private.value",
        "transform._private",
        "invalid-name",
    ],
)
def test_property_path_rejects_invalid_paths(invalid_path):
    with pytest.raises(ValueError):
        PropertyPath(invalid_path)


def test_property_path_rejects_missing_attribute():
    obj = SceneObject(name="Test")

    path = PropertyPath("transform.invalid_attribute")

    with pytest.raises(AttributeError):
        path.get_value(obj)


# ---------------------------------------------------------
# Animation test helpers
# ---------------------------------------------------------


def create_timeline():
    timeline = Timeline()

    timeline.add_keyframe(Keyframe(0.0, 0.0))
    timeline.add_keyframe(Keyframe(2.0, 10.0))
    timeline.add_keyframe(Keyframe(5.0, 20.0))

    return timeline


def create_animation(start_time=0.0):
    return Animation(
        target=SceneObject(name="Test"),
        property_path=PropertyPath("transform.position"),
        timeline=create_timeline(),
        start_time=start_time,
    )


# ---------------------------------------------------------
# Animation tests
# ---------------------------------------------------------


def test_animation_creation():
    animation = create_animation()

    assert animation.start_time == 0.0
    assert animation.duration == 5.0
    assert animation.end_time == 5.0


def test_animation_with_delayed_start():
    animation = create_animation(start_time=3.0)

    assert animation.start_time == 3.0
    assert animation.end_time == 8.0


def test_animation_rejects_negative_start_time():
    with pytest.raises(ValueError):
        create_animation(start_time=-1.0)


@pytest.mark.parametrize(
    "start_time",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
    ],
)
def test_animation_rejects_non_finite_start_time(start_time):
    with pytest.raises(ValueError):
        create_animation(start_time=start_time)


def test_animation_requires_at_least_two_keyframes():
    timeline = Timeline()
    timeline.add_keyframe(Keyframe(0.0, 0.0))

    with pytest.raises(ValueError):
        Animation(
            target=SceneObject(name="Test"),
            property_path=PropertyPath("transform.position"),
            timeline=timeline,
        )


def test_animation_progress():
    animation = create_animation(start_time=2.0)

    assert animation.progress(2.0) == 0.0
    assert animation.progress(4.5) == 0.5
    assert animation.progress(7.0) == 1.0


def test_animation_progress_clamps_outside_interval():
    animation = create_animation(start_time=2.0)

    assert animation.progress(0.0) == 0.0
    assert animation.progress(10.0) == 1.0


def test_animation_contains_time():
    animation = create_animation(start_time=2.0)

    assert animation.contains_time(2.0)
    assert animation.contains_time(4.0)
    assert animation.contains_time(7.0)

    assert not animation.contains_time(1.0)
    assert not animation.contains_time(8.0)


def test_animation_accepts_custom_easing():
    animation = Animation(
        target=SceneObject(name="Test"),
        property_path=PropertyPath("transform.position"),
        timeline=create_timeline(),
        easing=ease_in_quad,
    )

    assert animation.easing is ease_in_quad


def test_animation_is_immutable():
    animation = create_animation()

    with pytest.raises(FrozenInstanceError):
        setattr(animation, "start_time", 5.0)
