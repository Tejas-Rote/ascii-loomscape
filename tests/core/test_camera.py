import numpy as np
import pytest

from engine.core.camera import OrthographicCamera


def test_camera_center_projection():
    camera = OrthographicCamera()

    result = camera.world_to_viewport(np.array([0.0, 0.0, 0.0]))

    np.testing.assert_allclose(
        result,
        np.array([80.0, 25.0, 0.0]),
    )


def test_camera_horizontal_projection():
    camera = OrthographicCamera()

    result = camera.world_to_viewport(np.array([80.0, 0.0, 0.0]))

    np.testing.assert_allclose(
        result,
        np.array([160.0, 25.0, 0.0]),
    )


def test_camera_vertical_projection():
    camera = OrthographicCamera()

    result = camera.world_to_viewport(np.array([0.0, 25.0, 0.0]))

    np.testing.assert_allclose(
        result,
        np.array([80.0, 0.0, 0.0]),
    )


def test_camera_zoom():
    camera = OrthographicCamera(zoom=2.0)

    assert camera.visible_height == 25.0
    assert camera.visible_width == 80.0


def test_camera_position():
    camera = OrthographicCamera(position=np.array([10.0, 10.0, 5.0]))

    result = camera.world_to_viewport(np.array([10.0, 10.0, 5.0]))

    np.testing.assert_allclose(
        result,
        np.array([80.0, 25.0, 0.0]),
    )


def test_camera_world_viewport_round_trip():
    camera = OrthographicCamera(
        position=np.array([10.0, 5.0, 2.0]),
        zoom=1.5,
    )

    original = np.array([25.0, 15.0, 8.0])

    viewport = camera.world_to_viewport(original)
    reconstructed = camera.viewport_to_world(viewport)

    np.testing.assert_allclose(
        reconstructed,
        original,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0},
        {"height": 0},
        {"view_height": 0},
        {"zoom": 0},
    ],
)
def test_invalid_camera_configuration(kwargs):
    with pytest.raises(ValueError):
        OrthographicCamera(**kwargs)
