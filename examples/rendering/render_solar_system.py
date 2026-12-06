"""Render the M1 solar-system example to terminal and PNG.

Run from the repository root:

    python -m examples.rendering.render_solar_system
"""

from pathlib import Path

from engine.core.camera import OrthographicCamera
from engine.core.evaluation import EvaluationContext
from engine.rendering import ASCIIRenderer, RenderConfig, RenderStyle, SamplingQuality
from engine.rendering.output import PNGOutput, TerminalOutput
from examples.solar_system import create_solar_system


def main() -> None:
    scene = create_solar_system()
    evaluated = scene.evaluate(EvaluationContext.from_time(1.5, fps=30))
    config = RenderConfig(
        columns=100,
        rows=36,
        character_aspect_ratio=0.58,
        glyph_palette="dense",
        sampling_quality=SamplingQuality.STANDARD,
        background_colour=(8, 12, 24),
    )
    camera = OrthographicCamera(width=100, height=36, view_height=34.0)
    styles = {
        obj.id: RenderStyle((255, 190, 70), brightness=1.0)
        for obj in evaluated.objects
        if obj.name == "Sun"
    }
    frame = ASCIIRenderer(config).render(evaluated, camera, styles=styles)
    print(TerminalOutput(colour=True).render(frame))
    destination = Path("output/solar-system.png")
    PNGOutput(config.font_path, config.font_size, config.line_spacing).save(frame, destination)
    print(f"\nSaved {destination}")


if __name__ == "__main__":
    main()
