# ASCII Loomscape

A modular, procedural graphics engine for designing, animating, rendering, and exporting visual compositions using high-detail ASCII.

## Vision

Build a creative engine that combines procedural geometry, animation, simulation, and an expressive ASCII rendering pipeline. The engine prioritizes dense spatial character coverage, fine visual detail, deterministic animation, and seamless looping.

## V1 Direction

- ASCII-only rendering, with monochrome and ANSI-coloured output.
- 2.5D scenes using orthographic projection and continuous depth.
- Hybrid scene graph + evaluation systems architecture.
- Vector-first and procedural geometry.
- Reusable appearance profiles rather than a heavyweight material system.
- Deterministic frame evaluation at arbitrary timestamps.
- Terminal preview, PNG export, PNG sequences, and MP4 production.

Other rendering styles and a visual editor/control hub are intentionally deferred until the core engine is producing compelling artwork.

## Project Status

Architecture and repository foundation. See [the V1 architecture blueprint](docs/architecture/v1-architecture.md) for the current design direction and [the roadmap](docs/roadmap/README.md) for planned milestones.

## ASCII Renderer (M3)

The renderer consumes an evaluated scene and produces a shared `ASCIIFrame` for terminal or PNG output.

```python
from engine.core.camera import OrthographicCamera
from engine.core.evaluation import EvaluationContext
from engine.rendering import ASCIIRenderer, RenderConfig
from engine.rendering.output import PNGOutput, TerminalOutput

# scene is an existing engine.core.scene.Scene
snapshot = scene.evaluate(EvaluationContext.from_time(1.0, fps=30))
config = RenderConfig(columns=120, rows=40, glyph_palette="dense")
frame = ASCIIRenderer(config).render(
    snapshot,
    OrthographicCamera(width=120, height=40, view_height=24),
)
print(TerminalOutput(colour=True).render(frame))
PNGOutput(font_size=16).save(frame, "output/frame.png")
```

See [the M3 renderer architecture](docs/architecture/ascii-renderer.md) for supported geometry, sampling, compositing, configuration, and current limitations.
