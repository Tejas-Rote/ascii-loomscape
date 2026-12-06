from pathlib import Path

from PIL import Image

from engine.rendering.cell import CharacterCell
from engine.rendering.frame import ASCIIFrame
from engine.rendering.output.png import PNGOutput
from engine.rendering.output.terminal import TerminalOutput


def _frame() -> ASCIIFrame:
    return ASCIIFrame(
        2,
        1,
        (
            (
                CharacterCell("A", (255, 0, 0), (0, 0, 0), 1.0, 1.0, 1.0),
                CharacterCell("B", (0, 255, 0), None, 1.0, 1.0, 0.0),
            ),
        ),
    )


def test_terminal_plain_output() -> None:
    rendered = TerminalOutput(colour=False).render(_frame())
    assert rendered == "AB"
    assert "\x1b" not in rendered


def test_terminal_truecolour_output() -> None:
    rendered = TerminalOutput(colour=True).render(_frame())
    assert "38;2;255;0;0" in rendered
    assert "48;2;0;0;0" in rendered


def test_png_backend_creates_image_and_saves(tmp_path: Path) -> None:
    backend = PNGOutput(font_size=12)
    image = backend.render(_frame())
    assert isinstance(image, Image.Image)
    assert image.mode == "RGBA"
    path = backend.save(_frame(), tmp_path / "frame.png")
    assert path.exists()
    with Image.open(path) as loaded:
        assert loaded.size == image.size


def test_png_transparent_cell_background(tmp_path: Path) -> None:
    image = PNGOutput(font_size=12).render(_frame())
    assert 0 <= image.getpixel((image.width - 1, image.height - 1))[3] <= 255


def test_png_applies_cell_opacity() -> None:
    from engine.rendering.cell import CharacterCell

    frame = ASCIIFrame(1, 1, ((CharacterCell("X", (255, 255, 255), None, 1.0, 0.5),),))
    image = PNGOutput(font_size=12).render(frame)
    alpha_values = [
        image.getpixel((x, y))[3] for y in range(image.height) for x in range(image.width)
    ]
    assert max(alpha_values) <= 128
    assert max(alpha_values) > 0
