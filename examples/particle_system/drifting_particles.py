"""A deterministic firefly-meadow particle scene.

Run from the repository root with:

    python -m examples.particle_system.drifting_particles

The example builds a scene only; it does not depend on a renderer.
"""

from __future__ import annotations

from engine.animation.base import Animation, PropertyPath
from engine.animation.keyframe import Keyframe
from engine.animation.timeline import Timeline
from engine.core.evaluation import EvaluationContext
from engine.core.scene import Scene
from engine.core.scene_object import SceneObject
from engine.geometry.primitives.point import Point
from engine.geometry.primitives.polygon import Polygon
from engine.simulation.emitter import ParticleEmitter
from engine.simulation.forces.field import ForceField
from engine.simulation.forces.gravity import Gravity
from engine.simulation.forces.wind import Wind
from engine.simulation.integration.fixed_step import FixedStepIntegrator
from engine.simulation.particle_system import ParticleSystem
from engine.simulation.space import ParticleSpace


def _make_firefly_system(
    *,
    seed: int,
    emission_rate: float,
    space: ParticleSpace,
) -> ParticleSystem:
    """Create a gently drifting, deterministic firefly particle system."""
    emitter = ParticleEmitter(
        emission_rate=emission_rate,
        lifetime=4.5,
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.34, 0.0),
        position_spread=(0.35, 0.18, 0.0),
        velocity_spread=(0.12, 0.10, 0.0),
        lifetime_variation=0.5,
        size=0.8,
        size_variation=0.25,
        opacity=0.9,
        seed=seed,
        space=space,
    )

    forces = ForceField(
        forces=[
            Gravity(acceleration_vector=(0.0, -0.10, 0.0)),
            Wind(
                direction=(1.0, 0.25, 0.0),
                strength=0.055,
                temporal_amplitude=0.35,
                temporal_frequency=0.18,
                spatial_amplitude=0.12,
                spatial_frequency=0.08,
            ),
        ]
    )

    return ParticleSystem(
        emitter=emitter,
        force_field=forces,
        integrator=FixedStepIntegrator(time_step=1.0 / 60.0),
    )


def create_firefly_meadow() -> Scene:
    """Build a small meadow with local- and world-space firefly emitters."""
    scene = Scene(name="Firefly Meadow")

    ground = SceneObject(name="Meadow Ground")
    ground.add_geometry(
        Polygon(
            vertices=(
                Point(-12.0, -2.0),
                Point(12.0, -2.0),
                Point(12.0, -1.6),
                Point(-12.0, -1.6),
            )
        )
    )
    scene.add(ground)

    left_emitter = SceneObject(name="Left Fireflies")
    left_emitter.transform.set_position(-4.5, -0.5, 0.0)
    left_emitter.transform.rotation = 0.08
    left_emitter.add_component(
        _make_firefly_system(
            seed=31,
            emission_rate=4.0,
            space=ParticleSpace.LOCAL,
        )
    )
    scene.add(left_emitter)

    # The local-space swarm follows this animated scene object. The current
    # integration model uses its evaluated transform as constant over each
    # particle's simulated lifetime.
    drift = Timeline(
        keyframes=[
            Keyframe(time=0.0, value=(-4.5, -0.5, 0.0)),
            Keyframe(time=2.0, value=(-3.5, 0.0, 0.0)),
            Keyframe(time=4.0, value=(-4.0, -0.25, 0.0)),
        ]
    )
    scene.add_animation(
        Animation(
            target=left_emitter,
            property_path=PropertyPath("transform.position"),
            timeline=drift,
        )
    )

    right_emitter = SceneObject(name="Right Fireflies")
    right_emitter.transform.set_position(4.0, -0.4, 0.0)
    right_emitter.add_component(
        _make_firefly_system(
            seed=73,
            emission_rate=3.0,
            space=ParticleSpace.WORLD,
        )
    )
    scene.add(right_emitter)

    return scene


def evaluate_firefly_meadow(scene_time: float = 2.0):
    """Convenience helper returning the evaluated scene at ``scene_time``."""
    scene = create_firefly_meadow()
    return scene.evaluate(EvaluationContext.from_time(scene_time, fps=30))


def main() -> None:
    evaluated = evaluate_firefly_meadow()

    print(f"Scene: Firefly Meadow | t={evaluated.time:.2f}s")
    for obj in evaluated.objects:
        if not obj.particle_system_states:
            continue

        state = obj.particle_system_states[0]
        print(f"- {obj.name}: {len(state.particles)} active particles")
        for particle in state.particles[:3]:
            x, y, z = particle.position
            print(f"    ({x: .2f}, {y: .2f}, {z: .2f})")


if __name__ == "__main__":
    main()
