# M3 — ASCII Renderer

## Included

- Immutable `CharacterCell` and `ASCIIFrame` data models.
- Central `RenderConfig` with nested mapping serialization for resolution, glyphs, colour, background, sampling, and output settings.
- Hybrid explicit/camera-derived resolution and configurable character-cell aspect ratio.
- Minimal, Standard, Dense, and Extended glyph palettes plus custom coverage-calibrated palettes.
- Separate glyph and colour resolution; monochrome and RGB frame modes.
- CPU multi-sample rasterization for points, lines, polygons, cubic Bézier curves, and evaluated particles.
- Depth-aware, back-to-front alpha compositing with larger Z treated as nearer.
- Solid, transparent, and scene-geometry background modes.
- Terminal plain-text/ANSI 24-bit output and Pillow PNG output.
- PNG sequence export and FFmpeg MP4 encoding helper.
- Solar-system rendering example and renderer acceptance tests.

## Integration

`Scene.evaluate()` continues to produce the source snapshot. It now also records particle-system coordinate spaces alongside evaluated particle states so the renderer can correctly distinguish local and world particle positions. Existing camera width/height semantics are unchanged; render-grid resolution is configured independently.

## Validation performed in the package-building environment

- Full test suite: **634 passed**.
- Python bytecode compilation: successful.
- Solar-system rendering example: executed and produced a PNG during development; generated output is not included in this package.
- PNG sequence and FFmpeg MP4 smoke test: successful (three frames encoded).
- Ruff is part of the project's dev dependencies. Ruff was unavailable in the package-building environment, so lint and format checks remain to be run in the user's development environment.

## Deferred

Sampling caches, parallel frame scheduling, automatic font calibration, custom geometry adapters, GIF output, GPU acceleration, and loop-boundary validation remain outside this milestone.
