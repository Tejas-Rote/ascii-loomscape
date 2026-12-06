from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from engine.core.evaluated_transform import EvaluatedTransform
from engine.core.transform import Transform


def test_create_evaluated_transform():
    transform = EvaluatedTransform(
        position=np.array([1.0, 2.0, 3.0]),
        rotation=0.5,
        scale=np.array([2.0, 2.0, 2.0]),
    )

    np.testing.assert_array_equal(
        transform.position,
        [1.0, 2.0, 3.0],
    )
    assert transform.rotation == 0.5
    np.testing.assert_array_equal(
        transform.scale,
        [2.0, 2.0, 2.0],
    )


def test_create_from_existing_transform():
    original = Transform()
    original.set_position(2.0, 3.0, 4.0)
    original.rotation = 0.5
    original.scale = np.array([2.0, 3.0, 1.0])

    evaluated = EvaluatedTransform.from_transform(original)

    np.testing.assert_array_equal(
        evaluated.position,
        original.position,
    )
    assert evaluated.rotation == original.rotation
    np.testing.assert_array_equal(
        evaluated.scale,
        original.scale,
    )


def test_evaluated_transform_does_not_share_mutable_arrays():
    original = Transform()
    evaluated = EvaluatedTransform.from_transform(original)

    original.position[0] = 100.0

    assert evaluated.position[0] == 0.0


def test_evaluated_transform_vectors_are_read_only():
    evaluated = EvaluatedTransform.from_transform(Transform())

    assert not evaluated.position.flags.writeable
    assert not evaluated.scale.flags.writeable


def test_evaluated_transform_is_frozen():
    evaluated = EvaluatedTransform.from_transform(Transform())

    with pytest.raises(FrozenInstanceError):
        setattr(evaluated, "rotation", 1.0)


@pytest.mark.parametrize(
    "position",
    [
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([1.0, float("nan"), 3.0]),
    ],
)
def test_invalid_position_is_rejected(position):
    with pytest.raises(ValueError):
        EvaluatedTransform(
            position=position,
            rotation=0.0,
            scale=np.ones(3),
        )


def test_invalid_scale_is_rejected():
    with pytest.raises(ValueError):
        EvaluatedTransform(
            position=np.zeros(3),
            rotation=0.0,
            scale=np.array([1.0, float("inf"), 1.0]),
        )


def test_non_finite_rotation_is_rejected():
    with pytest.raises(ValueError):
        EvaluatedTransform(
            position=np.zeros(3),
            rotation=float("nan"),
            scale=np.ones(3),
        )


def test_identity_transform_matrix():
    evaluated = EvaluatedTransform.from_transform(Transform())

    np.testing.assert_allclose(
        evaluated.to_matrix(),
        np.eye(4),
    )


def test_evaluated_matrix_matches_original_transform():
    original = Transform()
    original.set_position(3.0, 4.0, 2.0)
    original.rotation = np.pi / 4.0
    original.scale = np.array([2.0, 3.0, 1.0])

    evaluated = EvaluatedTransform.from_transform(original)

    np.testing.assert_allclose(
        evaluated.to_matrix(),
        original.to_matrix(),
    )


def test_evaluated_transform_matrix_does_not_modify_transform():
    original = Transform()
    original.set_position(3.0, 4.0, 2.0)

    original_position = original.position.copy()

    evaluated = EvaluatedTransform.from_transform(original)
    evaluated.to_matrix()

    np.testing.assert_array_equal(
        original.position,
        original_position,
    )
