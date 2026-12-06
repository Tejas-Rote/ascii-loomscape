from pathlib import Path

from engine.core.evaluation import EvaluationContext
from engine.rendering.ascii.renderer import ASCIIRenderer
from engine.rendering.config import (
    ColourMode,
    RenderConfig,
    SamplingQuality,
)
from engine.rendering.output import encode_mp4, export_png_sequence
from examples.procedural_rose.blooming_rose import (
    create_blooming_rose,
    create_rose_camera,
)


def main():
    fps = 30
    duration = 6.0

    scene, _ = create_blooming_rose()
    camera = create_rose_camera()

    config = RenderConfig(
        columns=120,
        rows=60,
        colour_mode=ColourMode.TRUECOLOUR,
        sampling_quality=SamplingQuality.STANDARD,
        glyph_palette="dense",
    )

    renderer = ASCIIRenderer(config)

    timestamps = [frame / fps for frame in range(int(duration * fps) + 1)]

    output_dir = Path("outputs/rose_animation")
    frames_dir = output_dir / "frames"

    print(f"Rendering {len(timestamps)} frames...")

    export_png_sequence(
        renderer,
        camera,
        lambda t: scene.evaluate(EvaluationContext.from_time(t, fps=fps)),
        timestamps,
        frames_dir,
        prefix="rose",
    )

    video_path = output_dir / "rose-bloom.mp4"

    print("Encoding MP4...")

    encode_mp4(
        frames_dir / "rose_%06d.png",
        video_path,
        fps=fps,
    )

    print(f"Animation saved to: {video_path}")


if __name__ == "__main__":
    main()
