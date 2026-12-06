import numpy as np

from engine.simulation.particle import Particle


def _validate_scene_time(scene_time: float) -> None:
    """Validate an absolute scene timestamp."""
    if not np.isfinite(scene_time) or scene_time < 0.0:
        raise ValueError("Scene time must be finite and non-negative.")


def is_alive(particle: Particle, scene_time: float) -> bool:
    """Return whether a particle is alive at the given scene timestamp."""
    _validate_scene_time(scene_time)

    expiration_time = particle.birth_time + particle.lifetime

    return particle.birth_time <= scene_time < expiration_time


def age_at(particle: Particle, scene_time: float) -> float | None:
    """Return particle age, or None if the particle has not been born."""
    _validate_scene_time(scene_time)

    if scene_time < particle.birth_time:
        return None

    return scene_time - particle.birth_time


def normalized_age_at(particle: Particle, scene_time: float) -> float | None:
    """
    Return particle lifetime progress between 0 and 1.

    Returns None before birth. After expiration, the value remains capped at 1.
    """
    age = age_at(particle, scene_time)

    if age is None:
        return None

    return min(age / particle.lifetime, 1.0)


def remaining_lifetime(particle: Particle, scene_time: float) -> float | None:
    """
    Return the remaining lifetime in seconds.

    Returns None before birth and zero after expiration.
    """
    age = age_at(particle, scene_time)

    if age is None:
        return None

    return max(particle.lifetime - age, 0.0)
