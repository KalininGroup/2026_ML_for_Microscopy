"""Pick the nominal or the robust planner for each pattern, by feature size.

The robust planner (tli/robust.py) hedges against a blurrier or weaker beam,
but on a perfect beam it gives up accuracy on the smallest features: a 1.5 nm
dot planned for a 30 % blurrier beam gets more dose than it needs, and prints
too big. Larger features have room for the hedge. So we measure the pattern's
smallest feature and plan robustly only when it is at least `threshold_nm`
wide. The threshold is chosen on validation layouts only, in
scripts/select_eval.py.

Feature width of one connected shape = 2 x its largest inscribed radius (the
peak of the Euclidean distance transform), in nm. The pattern's feature size
is the smallest of these over its shapes.
"""
import numpy as np
from scipy import ndimage

from .robust import robust_inverse
from .v2 import V2Sim, margin_inverse, tw


def feature_size_nm(target, pitch=tw.PITCH):
    t = np.asarray(target) > 0.5
    if not t.any():
        return 0.0
    # pad so shapes touching the border are measured as if the field ended there
    dt = ndimage.distance_transform_edt(np.pad(t, 1))[1:-1, 1:-1]
    lab, n = ndimage.label(t)
    peaks = ndimage.maximum(dt, lab, index=np.arange(1, n + 1))
    return float(2 * np.min(peaks) * pitch)


def switched_inverse(s, target, threshold_nm, robust_kw):
    """Robust plan if the smallest feature is >= threshold_nm, else nominal.

    Returns (dose, info) where info names the planner used."""
    w = feature_size_nm(target)
    if w >= threshold_nm:
        d, info = robust_inverse(s, target, **robust_kw)
        return d, dict(info, planner='robust', feature_nm=w)
    d, info = margin_inverse([V2Sim(s)], np.asarray(target, float))
    return d, dict(info, planner='nominal', feature_nm=w)
