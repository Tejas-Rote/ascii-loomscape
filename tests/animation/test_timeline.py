import pytest

from engine.animation.keyframe import Keyframe
from engine.animation.timeline import Timeline


def test_timeline_starts_empty():
    timeline = Timeline()

    assert timeline.keyframes == []
    assert timeline.duration == 0.0
    assert timeline.start_time is None


def test_add_keyframe():
    timeline = Timeline()
    keyframe = Keyframe(time=2.0, value=10.0)

    timeline.add_keyframe(keyframe)

    assert timeline.keyframes == [keyframe]


def test_keyframes_are_sorted_by_time():
    timeline = Timeline()

    timeline.add_keyframe(Keyframe(time=5.0, value=50.0))
    timeline.add_keyframe(Keyframe(time=1.0, value=10.0))
    timeline.add_keyframe(Keyframe(time=3.0, value=30.0))

    assert [keyframe.time for keyframe in timeline.keyframes] == [
        1.0,
        3.0,
        5.0,
    ]


def test_timeline_rejects_duplicate_timestamps():
    timeline = Timeline()

    timeline.add_keyframe(Keyframe(time=2.0, value=10.0))

    with pytest.raises(ValueError):
        timeline.add_keyframe(Keyframe(time=2.0, value=20.0))


def test_remove_keyframe():
    timeline = Timeline()

    timeline.add_keyframe(Keyframe(time=1.0, value=10.0))
    timeline.add_keyframe(Keyframe(time=2.0, value=20.0))

    timeline.remove_keyframe(1.0)

    assert len(timeline.keyframes) == 1
    assert timeline.keyframes[0].time == 2.0


def test_remove_missing_keyframe():
    timeline = Timeline()

    with pytest.raises(ValueError):
        timeline.remove_keyframe(5.0)


def test_timeline_duration():
    timeline = Timeline()

    timeline.add_keyframe(Keyframe(time=2.0, value=10.0))
    timeline.add_keyframe(Keyframe(time=5.0, value=20.0))

    assert timeline.duration == 5.0


def test_timeline_start_time():
    timeline = Timeline()

    timeline.add_keyframe(Keyframe(time=5.0, value=20.0))
    timeline.add_keyframe(Keyframe(time=2.0, value=10.0))

    assert timeline.start_time == 2.0


def test_get_keyframe():
    timeline = Timeline()

    expected = Keyframe(time=2.0, value=10.0)
    timeline.add_keyframe(expected)

    assert timeline.get_keyframe(2.0) is expected
    assert timeline.get_keyframe(3.0) is None


def test_keyframe_at_zero_time():
    timeline = Timeline()
    timeline.add_keyframe(Keyframe(time=0.0, value=5.0))

    assert timeline.start_time == 0.0
    assert timeline.duration == 0.0
