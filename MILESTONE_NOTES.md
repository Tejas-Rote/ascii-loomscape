# M2.8 — Particle System API Polish & Acceptance

## Goal

Stabilize the particle simulation's public entry point, clarify its evaluation
contract, and prevent an invalid integrator/force-field combination from
silently producing inaccurate results.

## Delivered

- Added a curated public API in `engine.simulation` for particles, emitters,
  coordinate spaces, stores, evaluated states, forces, integrators, and systems.
- Added `Force.is_constant` capability metadata. Custom forces default to
  non-constant; `Gravity` is constant; `Wind` reports constant only when its
  configured variation is disabled or its strength is zero.
- Added `ForceField.is_constant` aggregation.
- Made `AnalyticalIntegrator` reject force fields that vary with particle state
  or scene time, with guidance to use `FixedStepIntegrator`.
- Preserved analytical integration for empty fields, gravity, and explicitly
  constant wind configurations.
- Added a public API quick-start example and API documentation.
- Added acceptance tests for public imports, public construction/evaluation,
  constant-force classification, and analytical-integrator validation.

## Evaluation contract

- `ParticleSystem.evaluate(scene_time)` is stateless and evaluates from
  deterministic emitter output plus explicitly stored particles.
- `ParticleSystem.emit_until(scene_time)` explicitly materializes emitted
  particles in the persistent store; repeated calls avoid duplicate IDs.
- Particle lifetime uses `[birth_time, birth_time + lifetime)`: included at
  birth, excluded at exact expiration.
- Analytical integration is valid only for constant acceleration. Varying
  time- or position-dependent forces require fixed-step integration.

## Validation

- Full test suite: 610 passed.
- Public API quick-start executed successfully.
- Firefly meadow example executed successfully.
- Ruff is not installed in the package-building environment; run Ruff locally.

## Scope

This milestone does not add a renderer, particle appearance profiles, GPU
simulation, collision handling, or transform-history integration for moving
local-space emitters.
