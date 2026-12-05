from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationContext:
    """
    Immutable context for evaluating a scene at a given time.
    """

    time: float
    frame: int
    fps: float

    @property
    def delta_time(self) -> float:
        return 1.0 / self.fps

    @classmethod
    def from_time(
        cls,
        time: float,
        fps: float = 30.0,
    ) -> "EvaluationContext":

        if time < 0:
            raise ValueError("Evaluation time cannot be negative.")

        if fps <= 0:
            raise ValueError("FPS must be positive.")

        frame = round(time * fps)

        return cls(
            time=time,
            frame=frame,
            fps=fps,
        )
