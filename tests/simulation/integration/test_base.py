import pytest

from engine.simulation.integration.base import Integrator


def test_integrator_is_abstract():
    with pytest.raises(TypeError):
        Integrator()  # type: ignore[abstract]
