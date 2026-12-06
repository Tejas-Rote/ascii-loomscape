from collections.abc import Callable

EasingFunction = Callable[[float], float]


def linear(t: float) -> float:
    """Constant-speed progression."""
    return t


def ease_in_quad(t: float) -> float:
    """Quadratic acceleration."""
    return t * t


def ease_out_quad(t: float) -> float:
    """Quadratic deceleration."""
    return 1.0 - (1.0 - t) ** 2


def ease_in_out_quad(t: float) -> float:
    """Quadratic acceleration followed by deceleration."""
    if t < 0.5:
        return 2.0 * t * t

    return 1.0 - ((-2.0 * t + 2.0) ** 2) / 2.0
