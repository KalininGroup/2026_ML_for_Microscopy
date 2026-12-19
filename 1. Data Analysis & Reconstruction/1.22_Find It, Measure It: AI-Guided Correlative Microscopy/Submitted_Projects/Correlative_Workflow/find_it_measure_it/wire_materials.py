"""Wire material classification by the majority element in the four 60 µm EDS maps."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from find_it_measure_it.core import Scene, Evidence, format_number

if TYPE_CHECKING:  # the pipeline imports this module to build STAGES; importing the pipeline here would create a cycle
    from find_it_measure_it.pipeline import Context

CLASSES = ["Cu", "Nb-rich", "Sn-rich", "Ta", "mixed"]
MAPS = {"Cu": "eds_cu_60", "Nb-rich": "eds_nb_60", "Sn-rich": "eds_sn_60", "Ta": "eds_ta_60"}
MAJORITY = 0.5
SUM_TOLERANCE = 1e-3


def wire_fractions(scene: Scene) -> np.ndarray:
    """(4, y, x) in MAPS order; NaN where all four maps are 0."""
    f = np.stack([scene.channels[name].data for name in MAPS.values()])
    no_signal = (f == 0).all(axis=0)
    # If the sum is not 1, the majority rule does not hold. Written as 'all inside', the check also rejects NaN.
    inside = np.abs(f.sum(axis=0)[~no_signal] - 1.0) <= SUM_TOLERANCE
    if not inside.all():
        raise ValueError(
            f"{int((~inside).sum())} pixels with the sum of the four maps more than {SUM_TOLERANCE} from 1"
        )
    f[:, no_signal] = np.nan
    return f


def wire_classes(scene: Scene) -> tuple[np.ndarray, list[Evidence]]:
    """Index into CLASSES per pixel: the element with fraction ≥ MAJORITY, otherwise 'mixed'; −1 without signal."""
    f = wire_fractions(scene)
    sign = np.isfinite(f[0])
    g = np.where(sign, f, 0.0)
    labels = np.where(g.max(axis=0) >= MAJORITY, g.argmax(axis=0), CLASSES.index("mixed"))
    labels[~sign] = -1
    r = float(np.corrcoef(f[0][sign], f[1][sign])[0, 1])  # Cu and Nb, in MAPS order
    scale = scene.channels[MAPS["Nb-rich"]].px_um[0]

    def evidence(conclusion: str, value: float | str, test: str) -> Evidence:
        return Evidence(conclusion, value, None, {}, scale, test, "established")

    ledger = [
        evidence(
            "relative classes in the wire",
            f"majority element (fraction ≥ {format_number(MAJORITY, 1)})",
            "normalized maps, without counts",
        ),
        evidence(
            "pixels without signal in the wire EDS",
            int((~sign).sum()),
            "all four maps are 0: NaN fractions and label −1",
        ),
        evidence(
            "Cu and Nb nearly complementary",
            r,
            f"Pearson r between the Cu and Nb maps in the {int(sign.sum())} pixels with signal",
        ),
        evidence(
            "Nb₃Sn and Nb not separable",
            "not separable",
            "the four maps sum to 1 per pixel; separating Nb₃Sn from Nb would require a calibrated Sn/Nb ratio",
        ),
    ]
    return labels, ledger


def wire_materials_stage(ctx: Context) -> None:
    """Classify wire pixels by majority element and store the result in the context."""
    labels, ledger = wire_classes(ctx.scene)
    ctx.results["materials"] = {
        "channel": MAPS["Nb-rich"],
        "classes": list(CLASSES),
        "labels": labels,
        "logv": None,
        "weights": None,
        "ledger": ledger,
        "fractions": wire_fractions(ctx.scene),
        "not_applicable": {},
    }
