"""Minimal example using the supported public particle simulation API."""

from engine.simulation import (
    FixedStepIntegrator,
    ForceField,
    Gravity,
    ParticleEmitter,
    ParticleSystem,
    Wind,
)


def create_quickstart_system() -> ParticleSystem:
    """Create a deterministic particle system with gravity and varying wind."""
    return ParticleSystem(
        emitter=ParticleEmitter(
            emission_rate=8.0,
            lifetime=3.0,
            position=(0.0, 0.0, 0.0),
            velocity=(0.0, 1.0, 0.0),
            seed=42,
        ),
        force_field=ForceField(
            forces=[
                Gravity(acceleration_vector=(0.0, -0.25, 0.0)),
                Wind(strength=0.15),
            ]
        ),
        integrator=FixedStepIntegrator(time_step=1.0 / 60.0),
    )


def main() -> None:
    state = create_quickstart_system().evaluate(1.5)
    print(f"Active particles at {state.time:.2f}s: {len(state.particles)}")
    for particle in state.particles[:5]:
        print(f"position={particle.position}, normalized_age={particle.normalized_age:.2f}")


if __name__ == "__main__":
    main()
