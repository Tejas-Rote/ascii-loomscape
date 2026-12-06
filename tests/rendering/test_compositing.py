from engine.rendering.compositing.accumulator import CellAccumulator, Fragment
from engine.rendering.compositing.alpha import alpha_over
from engine.rendering.compositing.depth import is_nearer


def test_alpha_over_blends_rgb_values() -> None:
    assert alpha_over((255, 0, 0), (0, 0, 255), 0.5) == (128, 0, 128)


def test_depth_convention_uses_larger_z_as_nearer() -> None:
    assert is_nearer(2.0, 1.0)
    assert not is_nearer(1.0, 2.0)
    assert is_nearer(0.0, None)


def test_accumulator_composites_nearest_fragment_first() -> None:
    accumulator = CellAccumulator()
    accumulator.add(Fragment(0.0, 1.0, (0, 0, 255), 1.0, 1.0))
    accumulator.add(Fragment(2.0, 0.5, (255, 0, 0), 1.0, 1.0))
    coverage, colour, brightness, depth, opacity = accumulator.resolve()
    assert colour == (128, 0, 128)
    assert coverage == 1.0
    assert brightness == 1.0
    assert depth == 2.0
    assert opacity == 1.0
