# M3 — ASCII Renderer File Manifest

All paths are relative to the repository root. Extract this ZIP into the existing `ascii-loomscape` project and allow files to merge/overwrite.

## Updated files

- `README.md`
- `pyproject.toml` — adds Pillow as the PNG backend dependency
- `MILESTONE_NOTES.md`
- `engine/core/evaluated_scene.py` — snapshots particle coordinate-space metadata
- `engine/core/scene.py` — captures particle coordinate-space metadata during evaluation
- `engine/geometry/curves/__init__.py` — exports cubic Bézier geometry

## New geometry

- `engine/geometry/curves/bezier.py`

## New rendering engine

- `engine/rendering/__init__.py`
- `engine/rendering/config.py`
- `engine/rendering/cell.py`
- `engine/rendering/frame.py`
- `engine/rendering/rasterizer.py`
- `engine/rendering/ascii/__init__.py`
- `engine/rendering/ascii/renderer.py`
- `engine/rendering/ascii/glyph_mapper.py`
- `engine/rendering/ascii/colour_mapper.py`
- `engine/rendering/glyphs/__init__.py`
- `engine/rendering/glyphs/glyph.py`
- `engine/rendering/glyphs/palette.py`
- `engine/rendering/glyphs/builtins.py`
- `engine/rendering/palettes/__init__.py`
- `engine/rendering/palettes/colour.py`
- `engine/rendering/compositing/__init__.py`
- `engine/rendering/compositing/alpha.py`
- `engine/rendering/compositing/depth.py`
- `engine/rendering/compositing/accumulator.py`
- `engine/rendering/output/__init__.py`
- `engine/rendering/output/terminal.py`
- `engine/rendering/output/png.py`
- `engine/rendering/output/export.py`

## New examples, tests and documentation

- `examples/rendering/__init__.py`
- `examples/rendering/render_solar_system.py`
- `tests/rendering/test_frame_and_config.py`
- `tests/rendering/test_glyphs.py`
- `tests/rendering/test_compositing.py`
- `tests/rendering/test_curves.py`
- `tests/rendering/test_renderer.py`
- `tests/rendering/test_particles_and_acceptance.py`
- `tests/rendering/test_output.py`
- `docs/architecture/ascii-renderer.md`

## Package notes

- `MILESTONE_NOTES.md` records implementation scope and validation.
- `pyproject.toml` now includes `Pillow>=10.0` as a runtime dependency.
- MP4 encoding invokes a separately installed `ffmpeg` executable.
