"""Separate logical score access from charged motion."""

from collections.abc import Callable
from typing import Any

from .protocol import ZERO, Position


class SearchPort:
    """Supply authorized score requests and a logical search center."""

    def __init__(
        self,
        scan: Callable[[Position], Any],
        first_score: float,
        cache_mode: str,
        log: Callable[[str, Position], None],
        score: Callable[[Any], float],
    ) -> None:
        self._scan = scan
        self._score = score
        self._cache_mode = cache_mode
        self._log = log
        self.pos = ZERO
        self._reset_score = first_score
        self._reset_available = True
        self._scores = {ZERO: self._reset_score}
        self._center_value = (ZERO, self._reset_score)
        self.path = []

    def move(self, position: Position) -> Position:
        target = tuple(int(x) for x in position)
        if target != self.pos:
            self._center_value = None
        self.pos = target
        return target

    def value(self, measure: str, position: Position) -> float:
        assert measure == "measure__tenengrad"
        target = tuple(int(x) for x in position)
        self.path.append(target)
        if target == ZERO and self._reset_available:
            self._reset_available = False
            self._log("reset_read", target)
            return self._reset_score
        if self._cache_mode == "history" and target in self._scores:
            self._log("saved_score", target)
            return self._scores[target]
        if (
            self._cache_mode == "center"
            and self._center_value
            and self._center_value[0] == target
        ):
            self._log("saved_center", target)
            return self._center_value[1]
        score = self._score(self._scan(target))
        if self._cache_mode == "history":
            self._scores[target] = score
        if target == self.pos:
            self._center_value = (target, score)
        return score
