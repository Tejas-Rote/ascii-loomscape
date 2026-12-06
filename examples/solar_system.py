from math import cos, pi, sin

from engine.animation.base import Animation, PropertyPath
from engine.animation.keyframe import Keyframe
from engine.animation.timeline import Timeline
from engine.core.scene import Scene
from engine.core.scene_object import SceneObject
from engine.geometry.primitives.line import Line
from engine.geometry.primitives.point import Point
from engine.geometry.primitives.polygon import Polygon


def make_circle(radius: float, segments: int = 32) -> Polygon:
    """Create a regular polygon approximating a circle."""
    vertices = tuple(
        Point(
            x=radius * cos(2.0 * pi * index / segments),
            y=radius * sin(2.0 * pi * index / segments),
        )
        for index in range(segments)
    )

    return Polygon(vertices=vertices)


def make_orbit(radius: float, segments: int = 64) -> tuple[Line, ...]:
    """Create line segments approximating a circular orbit."""
    points = tuple(
        Point(
            x=radius * cos(2.0 * pi * index / segments),
            y=radius * sin(2.0 * pi * index / segments),
        )
        for index in range(segments)
    )

    return tuple(
        Line(
            start=points[index],
            end=points[(index + 1) % segments],
        )
        for index in range(segments)
    )


def make_rotation_animation(
    target: SceneObject,
    duration: float,
) -> Animation:
    """Create a continuous rotation animation for an object's Z rotation."""
    timeline = Timeline()
    timeline.add_keyframe(Keyframe(0.0, 0.0))
    timeline.add_keyframe(Keyframe(duration, 2.0 * pi))

    return Animation(
        target=target,
        property_path=PropertyPath("transform.rotation"),
        timeline=timeline,
    )


def create_solar_system() -> Scene:
    """Build a small hierarchical animated solar system."""

    scene = Scene(name="Solar System")

    root = SceneObject(name="Solar System Root")

    # Sun
    sun = SceneObject(name="Sun")
    sun.add_geometry(make_circle(radius=3.0, segments=32))
    root.add_child(sun)

    # Planet orbit
    planet_orbit = SceneObject(name="Planet Orbit")
    for segment in make_orbit(radius=12.0):
        planet_orbit.add_geometry(segment)
    root.add_child(planet_orbit)

    # Planet is offset from the orbit pivot.
    planet = SceneObject(name="Planet")
    planet.transform.set_position(12.0, 0.0)
    planet.add_geometry(make_circle(radius=1.2, segments=24))
    planet_orbit.add_child(planet)

    # Moon orbit pivot is attached to the planet.
    moon_orbit = SceneObject(name="Moon Orbit")
    planet.add_child(moon_orbit)

    # Moon is offset from its own orbit pivot.
    moon = SceneObject(name="Moon")
    moon.transform.set_position(3.0, 0.0)
    moon.add_geometry(make_circle(radius=0.45, segments=16))
    moon_orbit.add_child(moon)

    # Register the root with the scene.
    scene.add(root)

    # Planet completes one revolution every 8 seconds.
    scene.add_animation(
        make_rotation_animation(
            target=planet_orbit,
            duration=8.0,
        )
    )

    # Moon completes one revolution every 2 seconds.
    scene.add_animation(
        make_rotation_animation(
            target=moon_orbit,
            duration=2.0,
        )
    )

    return scene


if __name__ == "__main__":
    from engine.core.evaluation import EvaluationContext

    solar_system = create_solar_system()

    for timestamp in (0.0, 1.0, 2.0, 4.0, 8.0):
        evaluated = solar_system.evaluate(EvaluationContext.from_time(timestamp))

        planet = evaluated.find_by_name("Planet")
        moon = evaluated.find_by_name("Moon")

        if planet is None or moon is None:
            raise RuntimeError("Solar system objects were not found.")

        planet_position = planet.world_matrix[:3, 3]
        moon_position = moon.world_matrix[:3, 3]

        print(f"\nTime: {timestamp:.1f}s")
        print(f"Planet position: {planet_position}")
        print(f"Moon position:   {moon_position}")
