from enum import StrEnum


class ParticleSpace(StrEnum):
    """Coordinate space used to store particle states."""

    LOCAL = "local"
    WORLD = "world"
