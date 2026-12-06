import pytest

from engine.rendering.cell import CharacterCell
from engine.rendering.config import BackgroundMode, RenderConfig, SamplingQuality
from engine.rendering.frame import ASCIIFrame


def test_render_config_resolves_hybrid_dimensions() -> None:
    assert RenderConfig().resolve_dimensions(80, 24) == (80, 24)
    assert RenderConfig(columns=120).resolve_dimensions(80, 24) == (120, 24)
    assert RenderConfig(columns=120, rows=40).resolve_dimensions(80, 24) == (120, 40)


def test_quality_profiles_resolve_sample_count() -> None:
    assert RenderConfig(sampling_quality=SamplingQuality.PREVIEW).sample_count == 1
    assert RenderConfig(sampling_quality=SamplingQuality.STANDARD).sample_count == 2
    assert RenderConfig(sampling_quality=SamplingQuality.HIGH).sample_count == 4
    assert RenderConfig(samples_per_axis=3).sample_count == 3


def test_invalid_config_is_rejected() -> None:
    with pytest.raises(ValueError):
        RenderConfig(columns=0)
    with pytest.raises(ValueError):
        RenderConfig(character_aspect_ratio=0)
    with pytest.raises(ValueError):
        RenderConfig(background_colour=(256, 0, 0))


def test_frame_validates_grid_dimensions() -> None:
    cell = CharacterCell()
    frame = ASCIIFrame(2, 1, ((cell, cell),))
    assert frame.to_text() == "  "
    with pytest.raises(ValueError):
        ASCIIFrame(2, 1, ((cell,),))


def test_background_mode_is_explicit() -> None:
    assert RenderConfig().background_mode is BackgroundMode.SOLID


def test_render_config_nested_mapping_round_trip() -> None:
    original = RenderConfig(columns=100, rows=40, glyph_palette="dense")
    restored = RenderConfig.from_mapping(original.to_dict())
    assert restored == original
    assert restored.resolution.columns == 100
    assert restored.glyphs.palette == "dense"
