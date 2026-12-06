from __future__ import annotations

from dataclasses import dataclass

from engine.rendering.cell import CharacterCell


@dataclass(frozen=True, slots=True)
class ASCIIFrame:
    """Immutable, renderer-independent character grid."""

    columns: int
    rows: int
    cells: tuple[tuple[CharacterCell, ...], ...]
    time: float = 0.0
    frame: int = 0

    def __post_init__(self) -> None:
        if self.columns <= 0 or self.rows <= 0:
            raise ValueError("Frame dimensions must be positive")
        if len(self.cells) != self.rows or any(len(row) != self.columns for row in self.cells):
            raise ValueError("Cell data does not match frame dimensions")

    def cell(self, column: int, row: int) -> CharacterCell:
        return self.cells[row][column]

    def to_text(self) -> str:
        return "\n".join("".join(cell.character for cell in row) for row in self.cells)
