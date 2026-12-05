import pytest

from engine.core.evaluation import EvaluationContext


def test_evaluation_context():
    context = EvaluationContext.from_time(
        time=2.0,
        fps=30.0,
    )

    assert context.time == 2.0
    assert context.frame == 60
    assert context.fps == 30.0


def test_delta_time():
    context = EvaluationContext.from_time(1.0, fps=30.0)

    assert context.delta_time == pytest.approx(1.0 / 30.0)


def test_arbitrary_timestamp():
    context = EvaluationContext.from_time(2.5, fps=24.0)

    assert context.time == 2.5
    assert context.frame == 60


def test_invalid_time():
    with pytest.raises(ValueError):
        EvaluationContext.from_time(-1.0)


def test_invalid_fps():
    with pytest.raises(ValueError):
        EvaluationContext.from_time(1.0, fps=0.0)
