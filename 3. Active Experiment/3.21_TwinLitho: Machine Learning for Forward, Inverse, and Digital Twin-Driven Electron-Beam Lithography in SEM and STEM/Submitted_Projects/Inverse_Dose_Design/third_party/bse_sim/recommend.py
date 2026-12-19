"""Suggest SEM settings to detect a buried line: beam energy, BSE energy filter and
dwell time per pixel. A small step toward an autonomous microscope: the simulator
acts as the digital twin that picks the settings before imaging.
"""
from dataclasses import asdict, dataclass

import numpy as np

from .detect import evaluate
from .geometry import bulk, buried_line

DEFAULT_ENERGIES = (3, 5, 7.5, 10, 15, 20, 25, 30)


@dataclass
class Recommendation:
    E_keV: float
    filter_keV: tuple        # BSE energy window to accept (lo, hi)
    electrons_per_px: float  # with the filter, for CNR = 5
    dwell_ns: float          # at the given current and detector efficiency
    contrast: float
    without_filter_ns: float
    detectable: bool
    table: list              # every energy tried

    def summary(self):
        if not self.detectable:
            return "Not detectable at any energy tried (or contrast below Monte Carlo precision)."
        lo, hi = self.filter_keV
        return (f"Use {self.E_keV:g} keV, accept BSE between {lo:.1f} and {hi:.1f} keV, "
                f"dwell {self.dwell_ns:.3g} ns/px (no filter: {self.without_filter_ns:.3g} ns/px). "
                f"Contrast {100 * self.contrast:+.1f}%.")


def recommend(depth, width=50.0, height=None, line="W", matrix="Si", current_nA=1.0,
              detector_efficiency=1.0, energies=DEFAULT_ENERGIES, n=10000, max_dwell_us=100.0):
    """Best settings to see a `width` x `height` nm `line` whose top is `depth` nm under `matrix`.

    `detector_efficiency`: fraction of BSE the detector actually counts (1 = ideal).
    Settings needing more than `max_dwell_us` per pixel count as not detectable.
    """
    height = width if height is None else height
    feature = buried_line(depth, width, height, line, matrix)
    background = bulk(matrix)
    table = []
    for E in energies:
        r = evaluate(background, feature, E, n=n)
        scale = 1.0 / (current_nA * detector_efficiency)
        table.append(dict(E_keV=E, contrast=r.contrast, significance=r.significance,
                          dwell_ns=r.dwell_time(1.0) * 1e9 * scale,
                          dwell_ns_filtered=r.dwell_time(1.0, filtered=True) * 1e9 * scale,
                          filter_keV=r.best_window))
    best = min(table, key=lambda t: t["dwell_ns_filtered"])
    ok = np.isfinite(best["dwell_ns_filtered"]) and best["dwell_ns_filtered"] <= max_dwell_us * 1e3
    return Recommendation(best["E_keV"], best["filter_keV"],
                          best["dwell_ns_filtered"] / 0.16021766 * current_nA * detector_efficiency,
                          best["dwell_ns_filtered"], best["contrast"], best["dwell_ns"], bool(ok), table)
