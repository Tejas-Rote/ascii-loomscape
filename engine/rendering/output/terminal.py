from __future__ import annotations

import sys
import time
from collections.abc import Iterable
from typing import TextIO

from engine.rendering.compositing.alpha import alpha_over
from engine.rendering.frame import ASCIIFrame


class TerminalOutput:
    """Serialize an ASCIIFrame as plain text or ANSI 24-bit colour."""

    def __init__(self, *, colour: bool = True, clear: bool = True) -> None:
        self.colour = colour
        self.clear = clear

    def render(self, frame: ASCIIFrame) -> str:
        lines: list[str] = []
        for row in frame.cells:
            pieces: list[str] = []
            for cell in row:
                if not self.colour:
                    pieces.append(cell.character)
                    continue
                background = cell.background or (0, 0, 0)
                r, g, b = alpha_over(cell.foreground, background, cell.opacity)
                if cell.background is None:
                    pieces.append(f"\x1b[38;2;{r};{g};{b}m{cell.character}\x1b[0m")
                else:
                    br, bg, bb = cell.background
                    pieces.append(
                        f"\x1b[38;2;{r};{g};{b};48;2;{br};{bg};{bb}m{cell.character}\x1b[0m"
                    )
            lines.append("".join(pieces))
        return "\n".join(lines)

    def display(self, frame: ASCIIFrame, stream: TextIO | None = None) -> None:
        target = stream or sys.stdout
        if self.clear:
            target.write("\x1b[2J\x1b[H")
        target.write(self.render(frame))
        target.write("\n")
        target.flush()

    def play(
        self, frames: Iterable[ASCIIFrame], fps: float = 30.0, stream: TextIO | None = None
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        interval = 1.0 / fps
        for frame in frames:
            started = time.perf_counter()
            self.display(frame, stream)
            time.sleep(max(0.0, interval - (time.perf_counter() - started)))
