from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from math import isfinite
from typing import Any, cast

RGB = tuple[int, int, int]


class BackgroundMode(StrEnum):
    SOLID = "solid"
    TRANSPARENT = "transparent"
    SCENE = "scene"


class ColourMode(StrEnum):
    MONOCHROME = "monochrome"
    TRUECOLOUR = "truecolour"


class SamplingQuality(StrEnum):
    PREVIEW = "preview"
    STANDARD = "standard"
    HIGH = "high"


@dataclass(frozen=True, slots=True)
class ResolutionConfig:
    columns: int | None
    rows: int | None
    character_aspect_ratio: float


@dataclass(frozen=True, slots=True)
class GlyphConfig:
    palette: str


@dataclass(frozen=True, slots=True)
class ColourConfig:
    mode: ColourMode
    foreground: RGB


@dataclass(frozen=True, slots=True)
class BackgroundConfig:
    mode: BackgroundMode
    colour: RGB


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    quality: SamplingQuality
    samples_per_axis: int | None


@dataclass(frozen=True, slots=True)
class OutputConfig:
    font_path: str | None
    font_size: int
    line_spacing: float


@dataclass(frozen=True, slots=True)
class RenderConfig:
    """Configuration shared by the ASCII renderer and its output backends.

    ``columns`` and ``rows`` override the camera's viewport dimensions. When
    omitted, the camera dimensions are used. ``character_aspect_ratio`` is
    the rendered glyph cell width divided by its height.
    """

    columns: int | None = None
    rows: int | None = None
    character_aspect_ratio: float = 0.60
    glyph_palette: str = "standard"
    colour_mode: ColourMode = ColourMode.TRUECOLOUR
    background_mode: BackgroundMode = BackgroundMode.SOLID
    background_colour: RGB = (0, 0, 0)
    foreground_colour: RGB = (235, 235, 235)
    sampling_quality: SamplingQuality = SamplingQuality.STANDARD
    samples_per_axis: int | None = None
    font_path: str | None = None
    font_size: int = 16
    line_spacing: float = 1.0

    def __post_init__(self) -> None:
        if self.columns is not None and (not isinstance(self.columns, int) or self.columns <= 0):
            raise ValueError("columns must be a positive integer")
        if self.rows is not None and (not isinstance(self.rows, int) or self.rows <= 0):
            raise ValueError("rows must be a positive integer")
        if not isfinite(self.character_aspect_ratio) or self.character_aspect_ratio <= 0:
            raise ValueError("character_aspect_ratio must be finite and positive")
        if not isinstance(self.font_size, int) or self.font_size <= 0:
            raise ValueError("font_size must be a positive integer")
        if not isfinite(self.line_spacing) or self.line_spacing <= 0:
            raise ValueError("line_spacing must be finite and positive")
        if self.samples_per_axis is not None and (
            not isinstance(self.samples_per_axis, int) or self.samples_per_axis <= 0
        ):
            raise ValueError("samples_per_axis must be a positive integer")
        if not isinstance(self.colour_mode, ColourMode):
            raise TypeError("colour_mode must be a ColourMode")
        if not isinstance(self.background_mode, BackgroundMode):
            raise TypeError("background_mode must be a BackgroundMode")
        if not isinstance(self.sampling_quality, SamplingQuality):
            raise TypeError("sampling_quality must be a SamplingQuality")
        if not self.glyph_palette:
            raise ValueError("glyph_palette cannot be empty")
        for name, colour in (
            ("background_colour", self.background_colour),
            ("foreground_colour", self.foreground_colour),
        ):
            if len(colour) != 3 or any(not 0 <= channel <= 255 for channel in colour):
                raise ValueError(f"{name} must be an RGB tuple in the range 0..255")

    def resolve_dimensions(self, camera_width: int, camera_height: int) -> tuple[int, int]:
        return self.columns or camera_width, self.rows or camera_height

    @property
    def resolution(self) -> ResolutionConfig:
        return ResolutionConfig(self.columns, self.rows, self.character_aspect_ratio)

    @property
    def glyphs(self) -> GlyphConfig:
        return GlyphConfig(self.glyph_palette)

    @property
    def colour(self) -> ColourConfig:
        return ColourConfig(self.colour_mode, self.foreground_colour)

    @property
    def background(self) -> BackgroundConfig:
        return BackgroundConfig(self.background_mode, self.background_colour)

    @property
    def sampling(self) -> SamplingConfig:
        return SamplingConfig(self.sampling_quality, self.samples_per_axis)

    @property
    def output(self) -> OutputConfig:
        return OutputConfig(self.font_path, self.font_size, self.line_spacing)

    def to_dict(self) -> dict[str, object]:
        """Return a nested mapping suitable for YAML serialization."""
        return {
            "resolution": asdict(self.resolution),
            "glyphs": asdict(self.glyphs),
            "colour": {"mode": self.colour_mode.value, "foreground": self.foreground_colour},
            "background": {"mode": self.background_mode.value, "colour": self.background_colour},
            "sampling": {
                "quality": self.sampling_quality.value,
                "samples_per_axis": self.samples_per_axis,
            },
            "output": asdict(self.output),
        }

    @classmethod
    def from_mapping(cls, values: dict[str, object]) -> RenderConfig:
        """Build a configuration from the nested mapping used by YAML scenes."""
        resolution = cast(dict[str, Any], values.get("resolution", {}))
        glyphs = cast(dict[str, Any], values.get("glyphs", {}))
        colour = cast(dict[str, Any], values.get("colour", {}))
        background = cast(dict[str, Any], values.get("background", {}))
        sampling = cast(dict[str, Any], values.get("sampling", {}))
        output = cast(dict[str, Any], values.get("output", {}))
        sections = (resolution, glyphs, colour, background, sampling, output)
        if any(not isinstance(section, dict) for section in sections):
            raise TypeError("RenderConfig sections must be mappings")
        return cls(
            columns=resolution.get("columns"),
            rows=resolution.get("rows"),
            character_aspect_ratio=resolution.get("character_aspect_ratio", 0.60),
            glyph_palette=glyphs.get("palette", "standard"),
            colour_mode=ColourMode(colour.get("mode", "truecolour")),
            foreground_colour=tuple(colour.get("foreground", (235, 235, 235))),
            background_mode=BackgroundMode(background.get("mode", "solid")),
            background_colour=tuple(background.get("colour", (0, 0, 0))),
            sampling_quality=SamplingQuality(sampling.get("quality", "standard")),
            samples_per_axis=sampling.get("samples_per_axis"),
            font_path=output.get("font_path"),
            font_size=output.get("font_size", 16),
            line_spacing=output.get("line_spacing", 1.0),
        )

    @property
    def sample_count(self) -> int:
        if self.samples_per_axis is not None:
            return self.samples_per_axis
        return {
            SamplingQuality.PREVIEW: 1,
            SamplingQuality.STANDARD: 2,
            SamplingQuality.HIGH: 4,
        }[self.sampling_quality]
