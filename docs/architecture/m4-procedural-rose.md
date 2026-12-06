# M4 — Procedural Rose

The rose is a reusable `SceneObject` subclass configured by immutable `RoseConfig`.
It produces a natural three-quarter-view flower from seeded concentric petal
layers, a curved stem, leaves and sepals. Petals and leaves are tessellated into
`SurfacePatch` polygons. Each patch can carry its own `RenderStyle`.

`SurfacePatch` is a targeted 2.5D extension: its polygon vertices may vary in Z.
It is not a general mesh or full 3D modelling system. The existing rasterizer
projects its vertices and uses the existing depth-aware cell compositing.

Animate `Rose.bloom` from 0 (closed bud) to 1 (full bloom) with the existing
property animation system. `Scene.evaluate` supplies the evaluated bloom value
to `Rose.evaluate_geometry` without mutating the scene object. Geometry
generation is deterministic for a fixed seed and configuration, including
out-of-order timestamp evaluation.

M4 covers bud-to-full-bloom only. Wilting, falling petals, perspective cameras,
general mesh infrastructure and GPU rendering remain deferred.
