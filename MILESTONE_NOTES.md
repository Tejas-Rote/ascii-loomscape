# M2.7.4 — Particle Scene Demonstration

## Goal

Provide an end-to-end example that combines the particle simulation system with
the scene graph and animation system.

## Delivered

- `create_firefly_meadow()` builds a deterministic procedural scene.
- The scene contains a simple ground polygon and two particle-emitter objects.
- The left emitter uses local-space particles and an animated scene-object transform.
- The right emitter uses world-space particles.
- Both systems combine gravity and deterministic time-/position-varying wind.
- Both systems use fixed-step integration for the time-varying force field.
- Particle lifetime, position, velocity, and size variation are exercised.
- `evaluate_firefly_meadow()` provides a convenient timestamp-based evaluation helper.
- A runnable terminal demonstration prints active particle counts and sample positions.
- Integration tests cover scene composition, coordinate-space configuration, animated
  transforms, active particle evaluation, deterministic out-of-order evaluation,
  appearance variation, and non-mutation of persistent particle stores.

## Important scope note

The local-space particle system uses the emitter object's evaluated world transform
as constant over each particle's simulated lifetime. This is the current M2.7.2
coordinate-space behavior; the example does not claim to implement transform-history
integration for moving emitters.

The example produces evaluated particle data only. It does not render ASCII or export
an animation; those capabilities belong to later milestones.
