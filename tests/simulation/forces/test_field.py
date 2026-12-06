import numpy as np
import pytest

from engine.simulation.forces.base import Force
from engine.simulation.forces.field import ForceField
from engine.simulation.forces.gravity import Gravity
from engine.simulation.forces.wind import Wind
from engine.simulation.particle import Particle


@pytest.fixture
def particle():
    return Particle(
        position=(1.0, 2.0, 3.0),
        velocity=(0.0, 0.0, 0.0),
        birth_time=0.0,
        lifetime=10.0,
    )


def test_empty_force_field_returns_zero_acceleration(particle):
    field = ForceField()

    result = field.acceleration(particle, 0.0)

    np.testing.assert_array_equal(result, [0.0, 0.0, 0.0])


def test_force_field_combines_gravity_and_wind(particle):
    gravity = Gravity()
    wind = Wind(
        direction=(1.0, 0.0, 0.0),
        strength=2.0,
        temporal_amplitude=0.0,
        spatial_amplitude=0.0,
    )

    field = ForceField(forces=[gravity, wind])

    result = field.acceleration(particle, 0.0)

    np.testing.assert_allclose(result, [2.0, -9.81, 0.0])


def test_force_field_preserves_registration_order():
    gravity = Gravity()
    wind = Wind()

    field = ForceField(forces=[gravity, wind])

    assert list(field) == [gravity, wind]


def test_force_field_adds_force():
    field = ForceField()
    gravity = Gravity()

    field.add(gravity)

    assert len(field) == 1
    assert list(field) == [gravity]


def test_force_field_rejects_duplicate_instance():
    gravity = Gravity()
    field = ForceField(forces=[gravity])

    with pytest.raises(ValueError):
        field.add(gravity)


def test_force_field_allows_distinct_instances_of_same_type():
    first = Gravity()
    second = Gravity()

    field = ForceField(forces=[first, second])

    assert len(field) == 2


def test_force_field_rejects_non_force_objects():
    field = ForceField()

    with pytest.raises(TypeError):
        field.add("gravity")  # type: ignore[arg-type]


def test_force_field_removes_force():
    gravity = Gravity()
    field = ForceField(forces=[gravity])

    result = field.remove(gravity)

    assert result is True
    assert len(field) == 0


def test_force_field_returns_false_when_removing_missing_force():
    field = ForceField()

    result = field.remove(Gravity())

    assert result is False


def test_force_field_clear():
    field = ForceField(forces=[Gravity(), Wind()])

    field.clear()

    assert len(field) == 0


def test_force_field_returns_independent_acceleration(particle):
    field = ForceField(forces=[Gravity()])

    first = field.acceleration(particle, 0.0)
    first[1] = 100.0

    second = field.acceleration(particle, 0.0)

    np.testing.assert_allclose(second, [0.0, -9.81, 0.0])


def test_force_field_is_deterministic(particle):
    field = ForceField(forces=[Gravity(), Wind()])

    first = field.acceleration(particle, 3.5)
    second = field.acceleration(particle, 3.5)

    np.testing.assert_array_equal(first, second)


def test_force_field_supports_out_of_order_evaluation(particle):
    field = ForceField(forces=[Gravity(), Wind()])

    first = field.acceleration(particle, 5.0)
    field.acceleration(particle, 2.0)
    third = field.acceleration(particle, 5.0)

    np.testing.assert_array_equal(first, third)


def test_force_field_rejects_invalid_scene_time(particle):
    field = ForceField(forces=[Gravity()])

    with pytest.raises(ValueError):
        field.acceleration(particle, -1.0)


class InvalidForce(Force):
    def acceleration(self, particle, scene_time):
        return np.array([1.0, 2.0])


def test_force_field_rejects_invalid_force_output(particle):
    field = ForceField(forces=[InvalidForce()])

    with pytest.raises(ValueError):
        field.acceleration(particle, 0.0)


class NonFiniteForce(Force):
    def acceleration(self, particle, scene_time):
        return np.array([1.0, np.nan, 3.0])


def test_force_field_rejects_non_finite_force_output(particle):
    field = ForceField(forces=[NonFiniteForce()])

    with pytest.raises(ValueError):
        field.acceleration(particle, 0.0)


def test_empty_force_field_is_constant():
    assert ForceField().is_constant


def test_force_field_with_gravity_is_constant():
    assert ForceField(forces=[Gravity()]).is_constant


def test_force_field_with_default_wind_is_not_constant():
    assert not ForceField(forces=[Wind()]).is_constant


def test_force_field_with_non_varying_wind_is_constant():
    wind = Wind(temporal_amplitude=0.0, spatial_amplitude=0.0)
    assert ForceField(forces=[wind]).is_constant


def test_zero_strength_wind_is_constant():
    assert ForceField(forces=[Wind(strength=0.0)]).is_constant
