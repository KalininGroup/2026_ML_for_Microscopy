"""Brass material: two composition classes from the Cu K and Zn K counts of the EDS."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage as ndi

from find_it_measure_it.classes import D_THRESHOLD, CASE_F_VALIDATION_90, TwoComponentMixture, fit_mixture
from find_it_measure_it.core import Channel, Scene, Evidence, format_number
from find_it_measure_it.sensors.eds import WINDOWS_KEV, window_counts

# only for the annotation: the pipeline imports this stage, and a runtime import would create a cycle
if TYPE_CHECKING:
    from find_it_measure_it.pipeline import Context

CLASSES = ["Cu-rich", "Zn-rich"]  # component 0 (less Zn) and component 1; the names from brass.json

# maximum weight of the smaller component in false splits at 90 × 90 (case_classes_n90.txt, lines 2 and 5)
FALSE_SPLIT_WEIGHT_90 = 0.035


def cu_zn_counts(cube: Channel) -> tuple[np.ndarray, np.ndarray]:
    """(cu, zn): the counts of the Cu K and Zn K windows, per pixel."""
    return window_counts(cube, *WINDOWS_KEV["Cu K"]), window_counts(cube, *WINDOWS_KEV["Zn K"])


def phase_mixture(cu: np.ndarray, zn: np.ndarray, mask: np.ndarray) -> TwoComponentMixture:
    """Mixture of the Zn fraction under 3 × 3 averaging: the means are the Zn fractions of the phases,
    and the weights are the published ones."""
    return fit_mixture(ndi.uniform_filter(zn / (cu + zn), 3)[mask])


def separation(cu: np.ndarray, zn: np.ndarray, f_cu: float, f_zn: float) -> float:
    """(f_zn − f_cu) ÷ √(f (1 − f) ÷ n), with f and n the per-pixel medians: the separation in Poisson noises
    of one pixel."""
    f, n = np.median(zn / (cu + zn)), np.median(cu + zn)
    return float((f_zn - f_cu) / np.sqrt(f * (1 - f) / n))


def brass_classes(
    scene: Scene,
) -> tuple[
    TwoComponentMixture,
    TwoComponentMixture,
    dict[str, np.ndarray] | None,
    list[Evidence],
]:
    """(per-pixel mixture, which gives the rule; `phase_mixture`; binomial log-likelihoods on the EDS grid,
    NaN outside the mask, or None with one class; ledger)."""
    cube = scene.channels["eds_cube"]
    cu, zn = cu_zn_counts(cube)
    m = fit_mixture((zn / (cu + zn))[cube.mask])
    mf = phase_mixture(cu, zn, cube.mask)
    n = m.n_classes()
    test = (
        f"Ashman separation D = {format_number(m.D, 2)} against the threshold {D_THRESHOLD:g}, "
        f"with the smaller component at {format_number(100 * m.weight.min(), 1)}% of the weight; "
        f"in case f, {CASE_F_VALIDATION_90}"
    )
    if n == 2:
        # without the binomial coefficient, which is the same for both classes
        logv = {c: np.where(cube.mask, zn * np.log(f) + cu * np.log(1 - f), np.nan) for c, f in zip(CLASSES, mf.mu)}
        lrv = float(np.abs(logv[CLASSES[1]] - logv[CLASSES[0]])[cube.mask].mean())
        side = "above" if m.weight.min() > FALSE_SPLIT_WEIGHT_90 else "within"
        test += (
            f"; the smaller component of the brass is {side} the 3.5% maximum weight of false splits; "
            f"Zn fractions of the phases {format_number(mf.mu[0], 4)} and {format_number(mf.mu[1], 4)}, "
            f"separated by {format_number(separation(cu, zn, *mf.mu), 2)} times the Poisson noise per pixel"
        )
    else:
        logv, lrv = None, 0.0
    # "probable": EDS is a single modality until fusion with BSD
    return (
        m,
        mf,
        logv,
        [Evidence("composition classes in the EDS", n, None, {cube.name: lrv}, cube.px_um[0], test, "probable")],
    )


def brass_materials_stage(ctx: Context) -> None:
    """Classes, labels by the maximum of the posterior with the weights from `phase_mixture`, binomial
    log-likelihoods and the ledger."""
    cube = ctx.scene.channels["eds_cube"]
    _, mf, logv, ledger = brass_classes(ctx.scene)
    if logv:
        weights = dict(zip(CLASSES, mf.weight.tolist()))
        cu_, zn_ = CLASSES
        label_map = (logv[zn_] + np.log(weights[zn_]) > logv[cu_] + np.log(weights[cu_])).astype(int)
    else:
        weights, label_map = None, np.zeros(cube.mask.shape, int)
    ctx.results["materials"] = {
        "channel": cube.name,
        "classes": list(CLASSES) if logv else ["single"],
        "labels": np.where(cube.mask, label_map, -1),
        "logv": logv,
        "weights": weights,
        "ledger": ledger,
        "not_applicable": {},
    }
