from __future__ import annotations

from uuid import UUID

import numpy as np

from engine.core.camera import OrthographicCamera
from engine.core.evaluated_scene import EvaluatedScene
from engine.rendering.cell import CharacterCell
from engine.rendering.compositing.accumulator import CellAccumulator
from engine.rendering.config import BackgroundMode, ColourMode, RenderConfig
from engine.rendering.frame import ASCIIFrame
from engine.rendering.glyphs.builtins import get_palette
from engine.rendering.palettes.colour import RenderStyle
from engine.rendering.rasterizer import rasterize_geometry, rasterize_particle


class ASCIIRenderer:
    """Render evaluated 2.5D scenes into a structured character grid."""

    def __init__(self, config: RenderConfig | None = None) -> None:
        self.config = config or RenderConfig()
        self.palette = get_palette(self.config.glyph_palette)

    def render(
        self,
        scene: EvaluatedScene,
        camera: OrthographicCamera,
        *,
        styles: dict[UUID, RenderStyle] | None = None,
        particle_style: RenderStyle | None = None,
    ) -> ASCIIFrame:
        config = self.config
        columns, rows = config.resolve_dimensions(camera.width, camera.height)
        accumulators = [[CellAccumulator() for _ in range(columns)] for _ in range(rows)]
        styles = styles or {}
        default_style = RenderStyle(config.foreground_colour)

        for obj in scene.objects:
            if not obj.visible:
                continue
            style = styles.get(obj.id, default_style)
            matrix = np.asarray(obj.world_matrix, dtype=np.float64)
            for geometry in obj.geometries:
                rasterize_geometry(
                    geometry, matrix, camera, config, columns, rows, style, accumulators
                )
            for state_index, system_state in enumerate(obj.particle_system_states):
                space = (
                    obj.particle_system_spaces[state_index]
                    if state_index < len(obj.particle_system_spaces)
                    else "world"
                )
                for particle in system_state.particles:
                    pstyle = particle_style or style
                    rasterize_particle(
                        np.asarray(particle.position),
                        particle.size,
                        particle.opacity,
                        matrix,
                        camera,
                        config,
                        columns,
                        rows,
                        pstyle,
                        accumulators,
                        apply_transform=space == "local",
                    )

        transparent = config.background_mode in (BackgroundMode.TRANSPARENT, BackgroundMode.SCENE)
        cells: list[tuple[CharacterCell, ...]] = []
        for row in accumulators:
            output_row: list[CharacterCell] = []
            for accumulator in row:
                coverage, colour, brightness, depth, opacity = accumulator.resolve()
                glyph_coverage = min(1.0, coverage * brightness)
                character = self.palette.map_coverage(glyph_coverage) if coverage else " "
                foreground = (
                    colour
                    if config.colour_mode is ColourMode.TRUECOLOUR
                    else config.foreground_colour
                )
                output_row.append(
                    CharacterCell(
                        character=character,
                        foreground=foreground,
                        background=None if transparent else config.background_colour,
                        brightness=glyph_coverage,
                        opacity=opacity,
                        depth=depth,
                    )
                )
            cells.append(tuple(output_row))
        return ASCIIFrame(columns, rows, tuple(cells), time=scene.time, frame=scene.frame)
