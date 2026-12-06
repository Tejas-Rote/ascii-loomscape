from engine.core.evaluation import EvaluationContext
from engine.geometry.organic.rose import Rose, RoseConfig
from engine.geometry.organic.surface import SurfacePatch


def test_rose_contains_curved_stem_and_surface_patches():
    geometry = Rose(config=RoseConfig(seed=5, petals_per_layer=(5, 7))).evaluate_geometry(
        EvaluationContext.from_time(0)
    )
    assert any(g.geometry_type == "cubic_bezier" for g in geometry)
    assert any(isinstance(g, SurfacePatch) for g in geometry)


def test_rose_generation_is_deterministic():
    config = RoseConfig(seed=17, petals_per_layer=(5, 7, 9))
    a = Rose(config=config).evaluate_geometry(EvaluationContext.from_time(2))
    b = Rose(config=config).evaluate_geometry(EvaluationContext.from_time(2))
    assert a == b
