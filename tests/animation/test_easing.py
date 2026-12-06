import pytest

from engine.animation.easing import (
    ease_in_out_quad,
    ease_in_quad,
    ease_out_quad,
    linear,
)


@pytest.mark.parametrize(
    "function",
    [
        linear,
        ease_in_quad,
        ease_out_quad,
        ease_in_out_quad,
    ],
)
def test_easing_start_and_end(function):
    assert function(0.0) == 0.0
    assert function(1.0) == 1.0


def test_linear():
    assert linear(0.25) == 0.25
    assert linear(0.5) == 0.5
    assert linear(0.75) == 0.75


def test_ease_in_quad():
    assert ease_in_quad(0.5) == 0.25


def test_ease_out_quad():
    assert ease_out_quad(0.5) == 0.75


def test_ease_in_out_quad():
    assert ease_in_out_quad(0.25) == 0.125
    assert ease_in_out_quad(0.5) == 0.5
    assert ease_in_out_quad(0.75) == 0.875
