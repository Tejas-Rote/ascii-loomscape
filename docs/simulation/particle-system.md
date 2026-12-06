# Particle Simulation API

The particle simulation API is available from the `engine.simulation` package.
The public imports below are the recommended entry point; internal module paths
remain implementation details unless you are extending the engine.

## Quick start

```python
from engine.simulation import (
    FixedStepIntegrator,
    ForceField,
    Gravity,
    ParticleEmitter,
    ParticleSystem,
    Wind,
)

emitter = ParticleEmitter(
    emission_rate=8.0,
    lifetime=3.0,
    position=(0.0, 0.0, 0.0),
    velocity=(0.0, 1.0, 0.0),
    seed=42,
)

system = ParticleSystem(
    emitter=emitter,
    force_field=ForceField(
        forces=[
            Gravity(acceleration_vector=(0.0, -0.25, 0.0)),
            Wind(strength=0.15),
        ]
    ),
    integrator=FixedStepIntegrator(time_step=1.0 / 60.0),
)

state = system.evaluate(1.5)
for particle in state.particles:
    print(particle.position, particle.normalized_age)
```

## Core concepts

- **Particle** stores immutable initial conditions and per-particle properties.
- **ParticleEmitter** deterministically generates particles from its configuration
  and seed. Emission includes a particle born exactly at the requested timestamp.
  `stop_time` is exclusive.
- **ParticleStore** stores explicitly managed particle instances. Expired particles
  remain stored until removed or the store is cleared.
- **ForceField** combines registered `Force` implementations in registration order.
- **AnalyticalIntegrator** evaluates closed-form motion under constant acceleration.
- **FixedStepIntegrator** evaluates time- or position-dependent forces with
  deterministic semi-implicit Euler steps.
- **ParticleSystem** coordinates those pieces and returns an immutable
  `ParticleSystemState` snapshot.
- **ParticleSpace** selects local or world coordinates for emitted particles.

## Choosing an integrator

Use `AnalyticalIntegrator` when every force in the field is constant with respect
to both particle state and scene time. `Gravity` is constant. `Wind` is constant
only when its temporal and spatial variation amplitudes are both zero (or its
strength is zero). The analytical integrator rejects varying force fields instead
of silently sampling them once and producing an inaccurate trajectory.

Use `FixedStepIntegrator` for varying forces such as the default `Wind`
configuration. Smaller `time_step` values generally improve numerical accuracy
at the cost of more computation.

Custom `Force` subclasses are considered non-constant by default. A custom force
may override the `is_constant` property only if its acceleration is independent
of particle state and scene time.

## Evaluation and mutation

`ParticleSystem.evaluate(scene_time)` is a stateless evaluation operation. It
regenerates deterministic emitter output and combines it with explicitly stored
particles in a temporary evaluation store. It does not modify `particle_store`.
This supports arbitrary timestamp evaluation and out-of-order rendering.

`ParticleSystem.emit_until(scene_time)` is an explicit mutation operation. It
materializes emitted particles in the persistent `particle_store` and returns the
emitter's generated particles. Repeated calls do not add duplicate IDs.

For scene-attached systems, `Scene.evaluate()` evaluates the system and includes
its `ParticleSystemState` in the owning `EvaluatedObject`. Local-space particles
are integrated in local coordinates; world-space forces are converted through
the evaluated object transform. The current local-space simulation model treats
the supplied emitter transform as constant over each particle's simulated
lifetime.

## Lifecycle boundaries

A particle is alive on the half-open interval
`[birth_time, birth_time + lifetime)`. It is included at birth and excluded at
its exact expiration time. `ParticleSystemState.time` records the absolute scene
timestamp used for evaluation.
