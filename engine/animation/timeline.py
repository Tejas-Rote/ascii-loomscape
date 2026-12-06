from dataclasses import dataclass, field

from engine.animation.keyframe import Keyframe


@dataclass
class Timeline:
    """An ordered sequence of keyframes for an animated property."""

    keyframes: list[Keyframe] = field(default_factory=list)

    def add_keyframe(self, keyframe: Keyframe) -> None:
        """Add a keyframe while maintaining chronological order."""
        if any(existing.time == keyframe.time for existing in self.keyframes):
            raise ValueError(f"A keyframe already exists at time {keyframe.time}.")

        self.keyframes.append(keyframe)
        self.keyframes.sort(key=lambda item: item.time)

    def remove_keyframe(self, time: float) -> None:
        """Remove the keyframe at the specified time."""
        for keyframe in self.keyframes:
            if keyframe.time == time:
                self.keyframes.remove(keyframe)
                return

        raise ValueError(f"No keyframe exists at time {time}.")

    @property
    def duration(self) -> float:
        """Return the time of the final keyframe."""
        if not self.keyframes:
            return 0.0

        return self.keyframes[-1].time

    @property
    def start_time(self) -> float | None:
        """Return the time of the first keyframe."""
        if not self.keyframes:
            return None

        return self.keyframes[0].time

    def get_keyframe(self, time: float) -> Keyframe | None:
        """Find a keyframe at an exact timestamp."""
        for keyframe in self.keyframes:
            if keyframe.time == time:
                return keyframe

        return None
