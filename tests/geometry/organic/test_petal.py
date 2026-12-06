import pytest

from engine.geometry.organic.petal import PetalParameters, generate_petal


def test_petal_is_tessellated_and_deterministic():
    p = PetalParameters(orientation=0.7, depth=0.4)
    assert generate_petal(p) == generate_petal(p)
    assert 0 < len(generate_petal(p)) <= p.segments_length * p.segments_width


def test_bloom_changes_petal_geometry():
    p = PetalParameters()
    assert generate_petal(p, bloom=0) != generate_petal(p, bloom=1)


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_invalid_bloom_rejected(value):
    with pytest.raises(ValueError):
        generate_petal(PetalParameters(), bloom=value)
