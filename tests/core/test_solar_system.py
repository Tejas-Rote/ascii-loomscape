import numpy as np

from engine.core.evaluation import EvaluationContext
from examples.solar_system import create_solar_system


def test_solar_system_creation():
    scene = create_solar_system()

    assert scene.name == "Solar System"
    assert len(scene.objects) == 1


def test_solar_system_hierarchy():
    scene = create_solar_system()

    root = scene.find_by_name("Solar System Root")
    sun = scene.find_by_name("Sun")
    orbit = scene.find_by_name("Planet Orbit")
    planet = scene.find_by_name("Planet")
    moon_orbit = scene.find_by_name("Moon Orbit")
    moon = scene.find_by_name("Moon")

    assert root is not None
    assert sun is not None
    assert orbit is not None
    assert planet is not None
    assert moon_orbit is not None
    assert moon is not None

    assert sun.parent is root
    assert orbit.parent is root
    assert planet.parent is orbit
    assert moon_orbit.parent is planet
    assert moon.parent is moon_orbit


def test_solar_system_contains_geometry():
    scene = create_solar_system()

    sun = scene.find_by_name("Sun")
    planet = scene.find_by_name("Planet")
    moon = scene.find_by_name("Moon")
    orbit = scene.find_by_name("Planet Orbit")

    assert sun is not None
    assert planet is not None
    assert moon is not None
    assert orbit is not None

    assert len(sun.geometries) == 1
    assert len(planet.geometries) == 1
    assert len(moon.geometries) == 1
    assert len(orbit.geometries) == 64


def test_solar_system_has_two_animations():
    scene = create_solar_system()

    assert len(scene.animations) == 2


def test_planet_orbits_at_initial_position():
    scene = create_solar_system()

    evaluated = scene.evaluate(EvaluationContext.from_time(0.0))
    planet = evaluated.find_by_name("Planet")

    assert planet is not None

    np.testing.assert_allclose(
        planet.world_matrix[:3, 3],
        [12.0, 0.0, 0.0],
    )


def test_planet_completes_quarter_orbit():
    scene = create_solar_system()

    evaluated = scene.evaluate(EvaluationContext.from_time(2.0))
    planet = evaluated.find_by_name("Planet")

    assert planet is not None

    np.testing.assert_allclose(
        planet.world_matrix[:3, 3],
        [0.0, 12.0, 0.0],
        atol=1e-10,
    )


def test_planet_completes_half_orbit():
    scene = create_solar_system()

    evaluated = scene.evaluate(EvaluationContext.from_time(4.0))
    planet = evaluated.find_by_name("Planet")

    assert planet is not None

    np.testing.assert_allclose(
        planet.world_matrix[:3, 3],
        [-12.0, 0.0, 0.0],
        atol=1e-10,
    )


def test_planet_returns_to_initial_position_after_one_orbit():
    scene = create_solar_system()

    evaluated = scene.evaluate(EvaluationContext.from_time(8.0))
    planet = evaluated.find_by_name("Planet")

    assert planet is not None

    np.testing.assert_allclose(
        planet.world_matrix[:3, 3],
        [12.0, 0.0, 0.0],
        atol=1e-10,
    )


def test_moon_orbits_relative_to_planet():
    scene = create_solar_system()

    evaluated = scene.evaluate(EvaluationContext.from_time(1.0))

    planet = evaluated.find_by_name("Planet")
    moon = evaluated.find_by_name("Moon")

    assert planet is not None
    assert moon is not None

    # Planet has completed 1/8 of its orbit.
    # Moon has completed half of its own orbit.
    expected_planet = np.array(
        [
            12.0 * np.cos(np.pi / 4.0),
            12.0 * np.sin(np.pi / 4.0),
            0.0,
        ]
    )

    expected_moon_offset = np.array(
        [
            -3.0 * np.cos(np.pi / 4.0),
            -3.0 * np.sin(np.pi / 4.0),
            0.0,
        ]
    )

    np.testing.assert_allclose(
        planet.world_matrix[:3, 3],
        expected_planet,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        moon.world_matrix[:3, 3],
        expected_planet + expected_moon_offset,
        atol=1e-10,
    )


def test_solar_system_evaluation_is_deterministic():
    scene = create_solar_system()

    first = scene.evaluate(EvaluationContext.from_time(3.5))
    second = scene.evaluate(EvaluationContext.from_time(6.0))
    repeated = scene.evaluate(EvaluationContext.from_time(3.5))

    first_planet = first.find_by_name("Planet")
    repeated_planet = repeated.find_by_name("Planet")
    second_planet = second.find_by_name("Planet")

    assert first_planet is not None
    assert repeated_planet is not None
    assert second_planet is not None

    np.testing.assert_allclose(
        first_planet.world_matrix,
        repeated_planet.world_matrix,
    )

    assert not np.allclose(
        first_planet.world_matrix,
        second_planet.world_matrix,
    )


def test_solar_system_evaluation_does_not_mutate_scene():
    scene = create_solar_system()

    planet = scene.find_by_name("Planet")
    orbit = scene.find_by_name("Planet Orbit")

    assert planet is not None
    assert orbit is not None

    original_position = planet.transform.position.copy()
    original_rotation = orbit.transform.rotation

    scene.evaluate(EvaluationContext.from_time(3.0))

    np.testing.assert_array_equal(
        planet.transform.position,
        original_position,
    )

    assert orbit.transform.rotation == original_rotation
