"""The one interface every board adapter implements. Skills are written against this only."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Instrument(Protocol):
    name: str

    def set(self, **knobs: float) -> None:
        """Change one or more knobs. Knob names are board-specific and listed in docs/BOARDS.md."""

    def acquire(self) -> np.ndarray:
        """Take one image (2-D float array). Counts against the board's acquisition budget."""

    def state(self) -> dict[str, float]:
        """Current knob readings (not the hidden truth)."""
