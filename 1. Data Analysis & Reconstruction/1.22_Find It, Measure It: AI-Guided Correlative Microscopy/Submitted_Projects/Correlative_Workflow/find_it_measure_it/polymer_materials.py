"""Polymer material: two stiffness classes in FIRE and the declared blind EDS."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage as ndi

from find_it_measure_it.classes import (
    D_THRESHOLD,
    CASE_F_VALIDATION,
    CASE_F_VALIDATION_90,
    TwoComponentMixture,
    fit_mixture,
)
from find_it_measure_it.core import Scene, Evidence, format_number
from find_it_measure_it.sensors.eds import WINDOWS_KEV, window_counts
from find_it_measure_it.sensors.fire import log_stiffness

# only for the type annotation: the pipeline imports this stage, and a runtime import would create a cycle
if TYPE_CHECKING:
    from find_it_measure_it.pipeline import Context

CLASSES = ["soft", "stiff"]  # component 0 and component 1


def polymer_classes(scene: Scene) -> tuple[TwoComponentMixture, dict[str, np.ndarray] | None, list[Evidence]]:
    """Mixture in the log stiffness; log-likelihood per class on the FIRE grid, NaN outside the mask.

    With only one class by the rule, the log-likelihood is None: there are no classes for the fusion to sum.
    """
    c = scene.channels["fire_stiffness"]
    l = log_stiffness(c)
    m = fit_mixture(l[c.mask])
    n = m.n_classes()
    logv = dict(zip(CLASSES, m.logv(l))) if n == 2 else None
    # Mean of the |log likelihood ratio| between classes; with only one class, FIRE separates nothing and it is 0,
    # the ratio 1 of a blind channel.
    lrv = float(np.abs(logv["stiff"] - logv["soft"])[c.mask].mean()) if logv else 0.0
    test = (
        f"Ashman separation D = {format_number(m.D, 2)} against the threshold {D_THRESHOLD:g}, "
        f"with the smaller component at {format_number(100 * m.weight.min(), 1)}% of the weight; "
        f"for case f, the rule {CASE_F_VALIDATION}; {CASE_F_VALIDATION_90}"
    )
    # "probable": there is only one modality until confirmation by the dark BSD.
    return m, logv, [Evidence("stiffness classes in FIRE", n, None, {c.name: lrv}, c.px_um[0], test, "probable")]


def si_k_dispersion(scene: Scene) -> tuple[float, float]:
    """(Si K deviation between pixels without the slow variation, √mean)."""
    s = window_counts(scene.channels["eds_cube"], *WINDOWS_KEV["Si K"])
    m = s.mean()
    # The 9-px moving average removes the slow variation (beam, sample tilt).
    return float((s - ndi.uniform_filter(s, 9) + m).std()), float(np.sqrt(m))


def blind_eds(scene: Scene) -> Evidence:
    """The EDS does not distinguish the classes: the Si K from the substrate has no structure beyond Poisson noise."""
    dispersion, poisson = si_k_dispersion(scene)
    mean = poisson**2  # Poisson is √mean
    excess = float(np.sqrt(max(dispersion**2 - poisson**2, 0.0)) / mean)
    test = (
        f"Si K dispersion between pixels, without the slow variation: {format_number(dispersion, 1)} counts, "
        f"against {format_number(poisson, 1)} expected from Poisson noise"
    )
    # "established": independent of the registration.
    return Evidence(
        "Blind EDS on polymer",
        excess,
        None,
        {"eds_cube": 0.0},
        scene.channels["eds_cube"].px_um[0],
        test,
        "established",
    )


def polymer_materials_stage(ctx: Context) -> None:
    """Run the polymer materials stage: fit stiffness classes and record blind EDS evidence."""
    c = ctx.scene.channels["fire_stiffness"]
    m, logv, ledger = polymer_classes(ctx.scene)
    # With only one class (logv None), every valid pixel belongs to it.
    labels = m.labels(log_stiffness(c)) if logv else np.zeros(c.mask.shape, int)
    ctx.results["materials"] = {
        "channel": c.name,
        "classes": list(CLASSES) if logv else ["single"],
        "labels": np.where(c.mask, labels, -1),
        "logv": logv,
        "weights": dict(zip(CLASSES, m.weight.tolist())) if logv else None,
        "ledger": ledger + [blind_eds(ctx.scene)],
        "not_applicable": {},
    }
