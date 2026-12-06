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

## Particle simulation

The particle simulation API is available through `engine.simulation`. See the
[Particle Simulation API guide](docs/simulation/particle-system.md) for a quick
start, integrator selection guidance, deterministic evaluation semantics, and
lifecycle boundaries. Run the public API example with:

```bash
python -m examples.particle_system.api_quickstart
```
