import pytest

from engine.core.clock import SceneClock


def test_clock_initial_state():
    clock = SceneClock()

    assert clock.current_time == 0.0
    assert clock.playing is False


def test_seek():
    clock = SceneClock()

    clock.seek(5.0)

    assert clock.current_time == 5.0


def test_advance_while_playing():
    clock = SceneClock(
        playing=True,
        playback_speed=2.0,
    )

    clock.advance(1.0)

    assert clock.current_time == 2.0


def test_advance_while_paused():
    clock = SceneClock()

    clock.advance(5.0)

    assert clock.current_time == 0.0


def test_pause():
    clock = SceneClock(playing=True)

    clock.pause()

    assert clock.playing is False


def test_reset():
    clock = SceneClock(current_time=10.0)

    clock.reset()

    assert clock.current_time == 0.0


def test_negative_seek():
    clock = SceneClock()

    with pytest.raises(ValueError):
        clock.seek(-1.0)


def test_negative_delta_time():
    clock = SceneClock(playing=True)

    with pytest.raises(ValueError):
        clock.advance(-1.0)
