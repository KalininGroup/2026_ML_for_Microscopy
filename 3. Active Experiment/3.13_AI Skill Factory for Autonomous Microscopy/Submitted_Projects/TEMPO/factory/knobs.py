"""Bounded parameter repair: the model returns numbers; Python writes them into whitelisted literals of the trusted adapter.

Ported from the working Refined-era routine (``twin_repair.modify``). Fails CLOSED: wrong count, wrong type, bool, NaN,
out-of-range, or a literal that does not occur exactly once in the adapter all raise ValueError and nothing is written.
"""
from __future__ import annotations

import re

from .specs import SPECS

_NUM = re.compile(r"\d+\.?\d*|\.\d+")


def modify(src: str, task: str, values) -> str:
    knobs = SPECS[task].knobs
    if not knobs:
        raise ValueError(f"{task} has no bounded parameters")
    if type(values) is not list or len(values) != len(knobs):
        raise ValueError("wrong number of settings")
    for (name, lit, lo, hi), val in zip(knobs, values):
        if type(val) not in (int, float) or not lo <= val <= hi:       # bool is rejected (type(True) is bool); NaN fails the comparison
            raise ValueError(f"{name}: {val!r} outside [{lo}, {hi}]")
        if src.count(lit) != 1:
            raise ValueError(f"unrecognised adapter literal for {name}")
        m = list(_NUM.finditer(lit))[-1]
        src = src.replace(lit, lit[:m.start()] + str(float(val)) + lit[m.end():])
    compile(src, task, "exec")
    return src
