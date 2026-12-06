from math import isfinite
from typing import Any

import numpy as np

from engine.animation.base import Animation


def interpolate(start: Any, end: Any, progress: float) -> Any:
    """Interpolate between two numeric values."""
    if not isfinite(progress) or not 0.0 <= progress <= 1.0:
        raise ValueError("Interpolation progress must be between 0 and 1.")

    start_array = np.asarray(start, dtype=np.float64)
    end_array = np.asarray(end, dtype=np.float64)

    if start_array.shape != end_array.shape:
        raise ValueError("Start and end values must have matching shapes.")

    if not np.all(np.isfinite(start_array)) or not np.all(np.isfinite(end_array)):
        raise ValueError("Interpolation values must be finite.")

    result = start_array + (end_array - start_array) * progress

    if np.isscalar(start) and np.isscalar(end):
        return float(result)

    if isinstance(start, tuple) and isinstance(end, tuple):
        return tuple(result.tolist())

    if isinstance(start, list) and isinstance(end, list):
        return result.tolist()

    return result


def evaluate_animation(animation: Animation, scene_time: float) -> Any:
    """
    Evaluate an animation at an absolute scene timestamp.

    Keyframe timestamps are local to the animation. Animation.start_time
    determines when the first keyframe becomes active in scene time.

    Returns the first or last keyframe value outside the animation interval.
    """
    if not isfinite(scene_time):
        raise ValueError("Scene time must be finite.")

    keyframes = animation.timeline.keyframes

    first_keyframe = keyframes[0]
    last_keyframe = keyframes[-1]

    # Convert absolute scene time to local timeline time.
    local_time = first_keyframe.time + (scene_time - animation.start_time)

    if local_time <= first_keyframe.time:
        return first_keyframe.value

    if local_time >= last_keyframe.time:
        return last_keyframe.value

    # Find the keyframe segment containing the local timestamp.
    for left, right in zip(keyframes, keyframes[1:]):
        if left.time <= local_time <= right.time:
            segment_duration = right.time - left.time
            segment_progress = (local_time - left.time) / segment_duration

            eased_progress = animation.easing(segment_progress)

            if not isfinite(eased_progress) or not 0.0 <= eased_progress <= 1.0:
                raise ValueError("Easing function must return a finite value between 0 and 1.")

            return interpolate(
                left.value,
                right.value,
                eased_progress,
            )

    raise RuntimeError("Could not find a keyframe segment for the given time.")
