import pytest

from engine.geometry.organic.surface import SurfacePatch
from engine.geometry.primitives.point import Point


def test_surface_patch_allows_varying_depth_and_bounds():
    p = SurfacePatch((Point(0, 0, 0), Point(2, 0, 1), Point(2, 1, 2), Point(0, 1, 1)))
    assert p.geometry_type == "surface_patch"
    assert p.bounding_box.minimum.z == 0 and p.bounding_box.maximum.z == 2


def test_surface_patch_rejects_degenerate_projection():
    with pytest.raises(ValueError):
        SurfacePatch((Point(0, 0), Point(1, 0, 1), Point(2, 0, 2)))
