# M3 — ASCII Renderer Architecture

## Responsibilities

The renderer consumes an immutable `EvaluatedScene` and an `OrthographicCamera`. It does not evaluate animations, advance simulations, or mutate scene objects. It returns an immutable `ASCIIFrame`, which is the common interchange format for output backends.

## Pipeline

1. Resolve output columns and rows from `RenderConfig` or camera dimensions.
2. Transform local geometry by each evaluated object's world matrix.
3. Project world coordinates through the orthographic camera, including character-cell aspect compensation.
4. Sample each character cell according to the selected sampling quality.
5. Accumulate geometry and particle fragments with depth, coverage, colour, opacity, and brightness.
6. Composite fragments back-to-front; larger Z is nearer to the camera.
7. Map the resolved coverage/brightness to a glyph palette.
8. Produce `ASCIIFrame` cells with character, foreground, background, brightness, opacity, and nearest contributing depth.
9. Send the frame to terminal or PNG output. PNG sequences can be encoded to MP4 with FFmpeg.

## Supported geometry and particles

M3 rasterizes `Point`, `Line`, `Polygon`, and sampled `CubicBezier` geometry. Geometry is transformed from object-local to world space using the evaluated world matrix. Particle systems are read from `EvaluatedObject.particle_system_states`; the evaluated snapshot carries each system's local/world space so local particles receive the emitter world transform and world particles do not.

The initial rasterizer is a CPU reference implementation. Unsupported custom `Geometry` subclasses are skipped until a rasterization adapter is added. Curves are sampled into line segments before cell coverage tests.

## Character grid and resolution

`RenderConfig` supports explicit `columns` and `rows`; omitted values fall back to the camera viewport dimensions. The camera's world-space horizontal extent accounts for the configured character-cell width/height ratio. Configuration can be converted to and from a nested mapping with `to_dict()` and `from_mapping()`, suitable for YAML serialization.

Sampling quality presets are Preview (1×1 sample per cell), Standard (2×2), and High (4×4). `samples_per_axis` overrides the preset.

## Glyphs and colour

Glyph selection is independent of colour assignment. Built-in palettes are Minimal, Standard, Dense, and Extended. `GlyphPalette` also supports custom glyphs with explicit coverage values. Built-in coverage values are normalized defaults, not font-measured calibration; users can supply a custom palette calibrated for their chosen font.

The frame stores RGB foreground and optional background colours per cell. `ColourMode.MONOCHROME` uses the configured monochrome foreground; `TRUECOLOUR` preserves resolved RGB. Terminal output emits ANSI 24-bit colour or plain text. PNG output uses Pillow and a configurable monospaced font.

## Background and compositing

- Solid: each cell receives the configured background colour.
- Transparent: cells have no background colour; PNG retains transparency.
- Scene: empty cells remain transparent and visible scene geometry supplies the content.

Fragments are composited back-to-front using alpha blending. Larger Z values are considered nearer. The output cell retains the nearest contributing depth. Geometry coverage and particle coverage are sampled at sub-cell locations, then resolved to one glyph and colour per cell.

## Output and deterministic evaluation

`TerminalOutput` serializes and plays frames. `PNGOutput` renders stills. `export_png_sequence()` evaluates requested timestamps independently and saves numbered PNGs. `encode_mp4()` invokes an installed FFmpeg executable. The renderer is stateless between calls, so callers can render timestamps out of order; no previous frame is required.

## Current limitations

- CPU rasterization is a correctness-oriented first implementation; it is not yet optimized for large scenes or real-time high-resolution playback.
- Geometry sampling caches and a parallel frame scheduler are deferred optimizations.
- Built-in glyph ramps use normalized generic coverage; font-specific calibration is available through custom palettes but is not automatically measured.
- Scene-driven backgrounds currently mean scene geometry is rendered over a transparent empty canvas; there is no separate texture/environment background renderer yet.
- MP4 encoding requires FFmpeg to be installed separately.
- No GIF exporter, loop-boundary validator, GPU path, or general-purpose custom-geometry adapter is included in M3.
