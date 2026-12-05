from dataclasses import dataclass


@dataclass
class SceneClock:
    """
    Global clock for scene evaluation.

    Time is measured in seconds.
    """

    current_time: float = 0.0
    playback_speed: float = 1.0
    playing: bool = False

    def seek(self, time: float) -> None:
        if time < 0:
            raise ValueError("Scene time cannot be negative.")

        self.current_time = time

    def advance(self, delta_time: float) -> None:
        if delta_time < 0:
            raise ValueError("Delta time cannot be negative.")

        if self.playing:
            self.current_time += delta_time * self.playback_speed

    def play(self) -> None:
        self.playing = True

    def pause(self) -> None:
        self.playing = False

    def reset(self) -> None:
        self.current_time = 0.0
