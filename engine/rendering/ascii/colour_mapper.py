from engine.rendering.config import RGB


def map_colour(colour: RGB, brightness: float) -> RGB:
    """Apply scalar brightness to an RGB colour without changing glyph mapping."""
    factor = min(max(brightness, 0.0), 1.0)
    return tuple(round(channel * factor) for channel in colour)  # type: ignore[return-value]
