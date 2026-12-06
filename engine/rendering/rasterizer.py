from __future__ import annotations

import numpy as np

from engine.core.camera import OrthographicCamera
from engine.geometry.curves.bezier import CubicBezier
from engine.geometry.organic.surface import SurfacePatch
from engine.geometry.primitives.line import Line
from engine.geometry.primitives.point import Point
from engine.geometry.primitives.polygon import Polygon
from engine.rendering.compositing.accumulator import CellAccumulator, Fragment
from engine.rendering.config import RenderConfig
from engine.rendering.palettes.colour import RenderStyle


def _project(
    point: np.ndarray,
    world_matrix: np.ndarray,
    camera: OrthographicCamera,
    columns: int,
    rows: int,
    cell_aspect: float,
) -> tuple[float, float, float]:
    world = world_matrix @ np.array([point[0], point[1], point[2], 1.0], dtype=np.float64)
    relative = world[:3] - camera.position
    visible_height = camera.view_height / camera.zoom
    visible_width = visible_height * (columns / rows) * cell_aspect
    x = (relative[0] / visible_width + 0.5) * columns
    y = (0.5 - relative[1] / visible_height) * rows
    return float(x), float(y), float(relative[2])


def _point_in_polygon(x: float, y: float, vertices: list[tuple[float, float, float]]) -> bool:
    inside = False
    previous = vertices[-1]
    for current in vertices:
        x1, y1, _ = current
        x2, y2, _ = previous
        if (y1 > y) != (y2 > y):
            crossing_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < crossing_x:
                inside = not inside
        previous = current
    return inside


def _distance_to_segment(
    x: float,
    y: float,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    denominator = dx * dx + dy * dy
    if denominator <= 1e-12:
        return float(np.hypot(x - start[0], y - start[1]))
    t = min(1.0, max(0.0, ((x - start[0]) * dx + (y - start[1]) * dy) / denominator))
    return float(np.hypot(x - (start[0] + t * dx), y - (start[1] + t * dy)))


def rasterize_geometry(
    geometry: Point | Line | Polygon | CubicBezier | SurfacePatch,
    world_matrix: np.ndarray,
    camera: OrthographicCamera,
    config: RenderConfig,
    columns: int,
    rows: int,
    style: RenderStyle,
    accumulators: list[list[CellAccumulator]],
) -> None:
    """Rasterize one supported primitive into per-cell fragment accumulators."""
    if isinstance(geometry, Point):
        local_vertices = [geometry.coordinates]
    elif isinstance(geometry, Line):
        local_vertices = [geometry.start.coordinates, geometry.end.coordinates]
    elif isinstance(geometry, (Polygon, SurfacePatch)):
        local_vertices = [vertex.coordinates for vertex in geometry.vertices]
    elif isinstance(geometry, CubicBezier):
        local_vertices = [vertex.coordinates for vertex in geometry.sample()]
    else:
        return

    projected = [
        _project(vertex, world_matrix, camera, columns, rows, config.character_aspect_ratio)
        for vertex in local_vertices
    ]
    depth = float(np.mean([vertex[2] for vertex in projected]))
    if isinstance(geometry, SurfacePatch) and geometry.style is not None:
        style = geometry.style
    samples = config.sample_count
    radius = 0.48

    # Restrict sampling to the projected geometry bounds. Petal surfaces consist
    # of many small patches; scanning the entire frame for every patch is wasteful.
    margin = 1.0
    min_column = max(0, int(np.floor(min(vertex[0] for vertex in projected) - margin)))
    max_column = min(columns, int(np.ceil(max(vertex[0] for vertex in projected) + margin)))
    min_row = max(0, int(np.floor(min(vertex[1] for vertex in projected) - margin)))
    max_row = min(rows, int(np.ceil(max(vertex[1] for vertex in projected) + margin)))

    for row in range(min_row, max_row):
        for column in range(min_column, max_column):
            hits = 0
            for sy in range(samples):
                y = row + (sy + 0.5) / samples
                for sx in range(samples):
                    x = column + (sx + 0.5) / samples
                    if isinstance(geometry, Point):
                        hit = np.hypot(x - projected[0][0], y - projected[0][1]) <= radius
                    elif isinstance(geometry, (Line, CubicBezier)):
                        hit = any(
                            _distance_to_segment(x, y, projected[index], projected[index + 1])
                            <= 0.28
                            for index in range(len(projected) - 1)
                        )
                    else:
                        hit = _point_in_polygon(x, y, projected)
                    hits += int(hit)
            coverage = hits / (samples * samples)
            if coverage:
                accumulators[row][column].add(
                    Fragment(depth, coverage, style.colour, style.opacity, style.brightness)
                )


def rasterize_particle(
    position: np.ndarray,
    size: float,
    opacity: float,
    world_matrix: np.ndarray,
    camera: OrthographicCamera,
    config: RenderConfig,
    columns: int,
    rows: int,
    style: RenderStyle,
    accumulators: list[list[CellAccumulator]],
    *,
    apply_transform: bool,
) -> None:
    point = np.asarray(position, dtype=np.float64)
    matrix = world_matrix if apply_transform else np.eye(4, dtype=np.float64)
    x0, y0, depth = _project(point, matrix, camera, columns, rows, config.character_aspect_ratio)
    # Particle size is expressed in approximate character-cell diameters.
    radius = max(0.12, float(size) * 0.5)
    samples = config.sample_count
    min_x = max(0, int(np.floor(x0 - radius - 1)))
    max_x = min(columns, int(np.ceil(x0 + radius + 1)))
    min_y = max(0, int(np.floor(y0 - radius - 1)))
    max_y = min(rows, int(np.ceil(y0 + radius + 1)))
    for row in range(min_y, max_y):
        for column in range(min_x, max_x):
            hits = 0
            for sy in range(samples):
                y = row + (sy + 0.5) / samples
                for sx in range(samples):
                    x = column + (sx + 0.5) / samples
                    hits += int((x - x0) ** 2 + (y - y0) ** 2 <= radius**2)
            coverage = hits / (samples * samples)
            if coverage:
                accumulators[row][column].add(
                    Fragment(
                        depth,
                        coverage,
                        style.colour,
                        style.opacity * opacity,
                        style.brightness,
                    )
                )
