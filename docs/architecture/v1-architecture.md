# ASCII Loomscape — V1 Architecture Blueprint

> Status: Architecture in progress. This document records the current agreed direction; unresolved details remain proposals.

## Product direction

ASCII Loomscape is a modular creative engine for designing, animating, rendering, and exporting procedural visual compositions using high-detail ASCII.

V1 focuses exclusively on ASCII rendering:
- Monochrome and ANSI-coloured output.
- High spatial character coverage and configurable grid resolution.
- Multiple glyph palettes, with glyph selection calibrated to the output font.
- Terminal preview, PNG images, PNG sequences, and MP4 export.

Other rendering styles and a visual editor/control hub are deferred.

## Architectural principles

1. Scene definitions are independent of rendering.
2. Use a lightweight hybrid scene graph + systems architecture, not a full ECS.
3. Evaluation is deterministic and supports arbitrary timestamps.
4. Procedural objects may use specialized internal geometry-generation algorithms.
5. Keep geometry, appearance, animation, rendering, and export concerns separate.
6. Prefer progressive complexity: simple scenes should not require knowledge of the entire engine.

## Core architecture

### Authoring
- Python API for complex procedural logic and custom behaviours.
- YAML for scene composition and parameter configuration.
- A unified scene model is the source of truth.
- YAML is configuration, not a general-purpose programming language.

### Scene and core
- Lightweight scene graph for hierarchy and composition.
- Objects expose common interfaces; specialized internals remain encapsulated.
- Separate persistent scene definition from evaluated scene state at time t.
- Global scene clock with local animation offsets, speeds, durations, and looping rules.
- Orthographic camera for V1, with position, zoom, and viewport.
- 2.5D coordinates: X/Y position plus continuous Z-depth.

### Depth and camera
- Continuous numeric depth internally.
- Named layers are authoring conveniences with default depth ranges, not rigid constraints.
- Depth informs ordering, occlusion, parallax, and depth-aware rendering.
- Automatic depth-based parallax with per-object overrides.
- Perspective projection is deferred.

### Geometry
- Vector-first geometry: points, lines, curves, polygons, and parametric shapes.
- Procedural objects encapsulate generation and may expose generated geometry without making every branch, leaf, or particle a scene-graph node.
- Geometry lifecycle modes:
  - Static: generate once and reuse.
  - Transform-driven: generate once, animate transforms.
  - Dynamic: deform or regenerate as time evolves.
- Geometry is sampled/rasterized into the character grid during rendering.

### Animation and simulation
Three animation categories:
1. Timeline-based: keyframes, interpolation, easing, custom animatable parameters.
2. Procedural: sine, noise, sway, pulse, orbit, wave, drift.
3. Simulation-based: particles, gravity, wind, collisions, and forces.

Systems remain independent and produce property/geometry changes. The engine resolves changes using explicit evaluation order and composition rules. A global clock is authoritative; local timing controls are supported.

### Looping
- Engine-assisted seamless looping.
- Configurable scene loop duration.
- Periodic animation helpers and cyclic timelines.
- Simulation strategies for periodic or precomputed states where feasible.
- Loop validation for boundary discontinuities.
- A seamless loop ideally satisfies S(0)=S(T), and preferably S'(0)=S'(T).

### Appearance profiles
Use lightweight reusable appearance profiles rather than a heavyweight material system.
Profiles may include:
- Base colour
- Brightness
- Opacity
- Emission
- Optional procedural texture/surface variation

Objects can reference profiles and override individual properties. Geometry, appearance profiles, and rendering palettes are separate concepts.

### ASCII rendering
Conceptual pipeline:

Evaluated Scene → Geometry Projection & Sampling → Cell Attribute Calculation → Glyph Selection → Colour Assignment & Compositing → Structured ASCII Frame → Output

The structured character grid stores per-cell information such as:
- Character
- Foreground colour
- Background colour
- Brightness
- Opacity/coverage
- Depth

Keep these concerns distinct:
- Glyph palette: available glyphs and measured visual properties.
- Density mapping: map coverage/brightness/texture to glyph choice.
- Colour mapping: assign foreground/background colours.
- Output mode: monochrome or ANSI-coloured ASCII.

Spatial density means fine-grained sampling and high character-cell coverage, not merely a long list of glyphs. Grid dimensions should be configurable independently of glyph palette size. Calibrate glyph coverage for the selected font.

### Compositing and environment
- Depth-aware visibility and occlusion.
- Basic opacity and alpha compositing.
- Opaque and translucent objects.
- Lightweight ambient/directional lighting and atmospheric effects such as fog.
- Avoid complex PBR, shaders, and physically realistic light simulation in V1.

### Frame production and export
All output targets consume the same structured ASCII frame:
- Terminal preview.
- PNG stills.
- PNG frame sequences.
- MP4 video.

GIF is deferred.

Frame evaluation:
- Any timestamp can be evaluated independently.
- Same scene, timestamp, and random seed should produce the same result.
- Simulation systems must use analytical, checkpointed, or precomputed strategies where required for deterministic arbitrary-time evaluation.
- Cache reusable geometry and intermediate results.
- Independent frames can be rendered in parallel.
- Preview and final export may use different quality settings.

## Proposed subsystem boundaries

| Subsystem | Responsibility |
|---|---|
| Core | Scene, objects, transforms, camera, clock, evaluation context |
| Geometry | Primitives, curves, organic and procedural geometry |
| Animation | Timeline, keyframes, interpolation, behaviours, looping |
| Simulation | Particles, forces, physics, noise |
| Environment | Lighting, atmosphere, weather, terrain |
| Appearance | Reusable appearance profiles |
| Rendering | ASCII projection, sampling, glyphs, palettes, compositing |
| Pipeline | Frame rendering, caching, scheduling, export |
| Authoring | Python API, YAML configuration, presets |

## V1 milestones

- M0 — Engine foundation
- M1 — Animated geometric scene
- M2 — Particle animation
- M3 — ASCII renderer
- M4 — Procedural rose
- M5 — 2.5D landscape
- M6 — Production export

## Explicitly deferred

- Full 3D modelling
- Complex fluid simulation
- Rigid-body physics
- Pixel art, raster, dithering, pointillism, and hybrid renderers
- Node-based editor or full visual editor
- AI-generated scenes
- Real-time collaborative editing
- Advanced GPU shader architecture
- GIF export in the initial production milestone

## Candidate technology stack (not yet committed)

- Python
- NumPy
- SciPy where useful
- Pydantic + YAML
- Pillow
- Pygame for preview
- FFmpeg
- pytest
- Python multiprocessing

Technology choices should be validated against actual workloads before being treated as binding decisions.
