from __future__ import annotations

from dataclasses import dataclass, field

from engine.rendering.config import RGB


@dataclass(slots=True)
class Fragment:
    depth: float
    coverage: float
    colour: RGB
    opacity: float
    brightness: float


@dataclass(slots=True)
class CellAccumulator:
    fragments: list[Fragment] = field(default_factory=list)

    def add(self, fragment: Fragment) -> None:
        if fragment.coverage > 0.0 and fragment.opacity > 0.0:
            self.fragments.append(fragment)

    def resolve(self) -> tuple[float, RGB, float, float | None, float]:
        """Resolve layers to an unassociated RGB colour plus independent opacity."""
        # Composite back-to-front; larger Z is nearer and is applied last.
        fragments = sorted(self.fragments, key=lambda item: item.depth)
        alpha_out = 0.0
        opacity_out = 0.0
        colour_premultiplied = [0.0, 0.0, 0.0]
        brightness_premultiplied = 0.0
        nearest = max((fragment.depth for fragment in fragments), default=None)
        for fragment in fragments:
            alpha = min(1.0, fragment.coverage * fragment.opacity)
            transmittance = 1.0 - alpha
            opacity_out = fragment.opacity + opacity_out * (1.0 - fragment.opacity)
            for channel in range(3):
                colour_premultiplied[channel] = (
                    fragment.colour[channel] * alpha + colour_premultiplied[channel] * transmittance
                )
            brightness_premultiplied = (
                fragment.brightness * alpha + brightness_premultiplied * transmittance
            )
            alpha_out = alpha + alpha_out * transmittance
        if alpha_out <= 1e-12:
            return 0.0, (0, 0, 0), 0.0, nearest, 0.0
        colour = tuple(round(value / alpha_out) for value in colour_premultiplied)
        brightness = brightness_premultiplied / alpha_out
        return (
            min(alpha_out, 1.0),
            colour,  # type: ignore[arg-type]
            min(max(brightness, 0.0), 1.0),
            nearest,
            min(max(opacity_out, 0.0), 1.0),
        )
