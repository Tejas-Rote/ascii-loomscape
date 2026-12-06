def is_nearer(candidate_depth: float, current_depth: float | None) -> bool:
    """Larger Z values are treated as nearer to the camera."""
    return current_depth is None or candidate_depth > current_depth
