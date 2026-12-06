from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from engine.rendering.frame import ASCIIFrame


def _load_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path:
        return ImageFont.truetype(font_path, size=size)
    try:
        return ImageFont.truetype("DejaVuSansMono.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


class PNGOutput:
    """Render structured character frames into raster PNG images."""

    def __init__(
        self, font_path: str | None = None, font_size: int = 16, line_spacing: float = 1.0
    ) -> None:
        if font_size <= 0 or line_spacing <= 0:
            raise ValueError("font_size and line_spacing must be positive")
        self.font = _load_font(font_path, font_size)
        self.line_spacing = line_spacing
        bbox = self.font.getbbox("M")
        self.cell_width = max(1, bbox[2] - bbox[0])
        self.cell_height = max(1, round((bbox[3] - bbox[1]) * line_spacing))

    def render(self, frame: ASCIIFrame) -> Image.Image:
        transparent = any(cell.background is None for row in frame.cells for cell in row)
        image = Image.new(
            "RGBA",
            (frame.columns * self.cell_width, frame.rows * self.cell_height),
            (0, 0, 0, 0) if transparent else (0, 0, 0, 255),
        )
        draw = ImageDraw.Draw(image)
        for row_index, row in enumerate(frame.cells):
            for column_index, cell in enumerate(row):
                x = column_index * self.cell_width
                y = row_index * self.cell_height
                if cell.background is not None:
                    draw.rectangle(
                        (x, y, x + self.cell_width - 1, y + self.cell_height - 1),
                        fill=(*cell.background, 255),
                    )
                if cell.character != " " and cell.opacity > 0:
                    bbox = draw.textbbox((0, 0), cell.character, font=self.font)
                    text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    tx = x + (self.cell_width - text_width) // 2 - bbox[0]
                    ty = y + (self.cell_height - text_height) // 2 - bbox[1]
                    draw.text(
                        (tx, ty),
                        cell.character,
                        font=self.font,
                        fill=(*cell.foreground, round(255 * cell.opacity)),
                    )
        return image

    def save(self, frame: ASCIIFrame, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.render(frame).save(destination, format="PNG")
        return destination
