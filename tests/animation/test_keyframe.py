from dataclasses import FrozenInstanceError

import pytest

from engine.animation.keyframe import Keyframe


def test_keyframe_creation():
    keyframe = Keyframe(time=2.0, value=10.0)

    assert keyframe.time == 2.0
    assert keyframe.value == 10.0


def test_keyframe_allows_zero_time():
    keyframe = Keyframe(time=0.0, value=5.0)

    assert keyframe.time == 0.0


def test_keyframe_rejects_negative_time():
    with pytest.raises(ValueError):
        Keyframe(time=-1.0, value=5.0)


def test_keyframe_is_immutable():
    keyframe = Keyframe(time=1.0, value=5.0)

    with pytest.raises(FrozenInstanceError):
        setattr(keyframe, "time", 3.0)
