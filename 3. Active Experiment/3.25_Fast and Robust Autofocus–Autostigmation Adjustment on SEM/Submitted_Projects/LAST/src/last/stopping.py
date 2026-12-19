"""Action and reserve rules shared by replay and fast tests."""

from collections.abc import Mapping, Sequence
from typing import Literal

from .protocol import Position

Variant = Literal["L", "L+E", "L+E+F"]


def select_action(
    labels: Sequence[int],
    scores: Sequence[float],
    variant: Variant,
    charges: int,
    cap: int,
) -> int:
    """First argmax in model class order, excluding STOP during full-budget search."""
    suppress_stop = variant == "L+E+F" and charges < cap - 1
    eligible = (i for i, label in enumerate(labels) if not suppress_stop or label != 0)
    return int(labels[max(eligible, key=scores.__getitem__)])


def uses_reserve(variant: Variant, action: int, charges: int, cap: int) -> bool:
    return charges == cap - 1 and (
        variant == "L+E+F" or (variant == "L+E" and action != 0)
    )


def reserve_setting(scores: Mapping[Position, float]) -> Position:
    """Ties select the setting first acquired. Overwriting a value preserves its order."""
    return max(scores, key=scores.__getitem__)
