# M4 Visual Fix — File Manifest

This is a focused patch for the M4 procedural rose.

## Included files

- `engine/rendering/rasterizer.py`
  - Rasterization now samples only the projected bounding rectangle of each geometry primitive instead of scanning the entire character grid for every patch.
- `examples/procedural_rose/blooming_rose.py`
  - Adds `create_rose_camera()`.
  - Reframes the rose around its full vertical extent so the flower head is no longer clipped.
- `tests/core/test_procedural_rose_scene.py`
  - Adds a camera-framing regression test.

## Integration

Extract this ZIP from the repository root, preserving paths.

## Validation performed against the supplied M4 source

- Full test suite: 656 passed.
- Ruff is not available in the packaging environment; run Ruff in your project environment.
