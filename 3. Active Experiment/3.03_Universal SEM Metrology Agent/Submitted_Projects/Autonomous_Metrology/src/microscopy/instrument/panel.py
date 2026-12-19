"""Parse the instrument panel texts in readouts["panel"] into numbers.

These meters are visible in scored runs too, so they are direct error signals for align:
    apMeta  "Wobble image swing ≈ 11.1 px · aim for 0 ..."              -> wobble_px (aperture misalignment)
    scMeta  "Image shift on stigmating ≈ 1.4 px per modulation · ..."   -> stig_shift_px (stigmator centre)
    gunMeta "Transmitted beam current 4 % · Source Tilt ..."            -> gun_pct (source alignment)
    spotMeta "Probe ≈ 4.83 nm · I ≈ 4.6 pA · 28.7 e⁻/px"                -> probe_nm, electrons_per_px
    lensMeta "... DoF ≈ 98.4 µm"                                         -> dof_m
Missing or unparsable meters come back as None.
"""

from __future__ import annotations

import re

_NUM = r"([-+]?\d+(?:\.\d+)?)"
_PATTERNS = {
    "wobble_px": ("apMeta", rf"swing\s*≈\s*{_NUM}\s*px", 1.0),
    "stig_shift_px": ("scMeta", rf"stigmating\s*≈\s*{_NUM}\s*px", 1.0),
    "gun_pct": ("gunMeta", rf"current\s*{_NUM}\s*%", 1.0),
    "probe_nm": ("spotMeta", rf"Probe\s*≈\s*{_NUM}\s*nm", 1.0),
    "electrons_per_px": ("spotMeta", rf"{_NUM}\s*e(?:⁻|-)", 1.0),
    "dof_m": ("lensMeta", rf"DoF\s*≈\s*{_NUM}\s*µm", 1e-6),
}


def parse_panel(readouts: dict) -> dict[str, float | None]:
    panel = readouts.get("panel") or {}
    out: dict[str, float | None] = {}
    for key, (field_, pattern, scale) in _PATTERNS.items():
        m = re.search(pattern, str(panel.get(field_, "")))
        out[key] = float(m.group(1)) * scale if m else None
    return out
