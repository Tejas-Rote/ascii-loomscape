from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path

from engine.core.camera import OrthographicCamera
from engine.core.evaluated_scene import EvaluatedScene
from engine.rendering.ascii.renderer import ASCIIRenderer
from engine.rendering.output.png import PNGOutput


def export_png_sequence(
    renderer: ASCIIRenderer,
    camera: OrthographicCamera,
    evaluate_at: Callable[[float], EvaluatedScene],
    timestamps: Iterable[float],
    output_dir: str | Path,
    *,
    prefix: str = "frame",
    png: PNGOutput | None = None,
) -> list[Path]:
    """Evaluate and export arbitrary timestamps as numbered PNG frames."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    backend = png or PNGOutput(
        renderer.config.font_path, renderer.config.font_size, renderer.config.line_spacing
    )
    paths: list[Path] = []
    for index, timestamp in enumerate(timestamps):
        if timestamp < 0:
            raise ValueError("timestamps must be non-negative")
        frame = renderer.render(evaluate_at(float(timestamp)), camera)
        path = destination / f"{prefix}_{index:06d}.png"
        backend.save(frame, path)
        paths.append(path)
    return paths


def encode_mp4(frame_pattern: str | Path, output_path: str | Path, fps: int = 30) -> Path:
    """Encode a numbered PNG sequence using an installed FFmpeg executable."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frame_pattern),
            "-pix_fmt",
            "yuv420p",
            str(destination),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return destination
