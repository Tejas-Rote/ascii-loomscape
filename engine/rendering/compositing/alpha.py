from engine.rendering.config import RGB


def alpha_over(foreground: RGB, background: RGB, opacity: float) -> RGB:
    """Composite an RGB foreground over an RGB background."""
    alpha = min(max(opacity, 0.0), 1.0)
    return tuple(
        round(foreground[index] * alpha + background[index] * (1.0 - alpha)) for index in range(3)
    )  # type: ignore[return-value]
