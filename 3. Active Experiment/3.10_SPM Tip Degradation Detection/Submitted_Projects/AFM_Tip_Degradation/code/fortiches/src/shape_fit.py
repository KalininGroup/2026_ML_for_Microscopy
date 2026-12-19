"""Retrospective radius regression with a nondecreasing shape constraint."""

from pathlib import Path
import numpy as np
from .reconstruct import direct_radius, invert
from evaluation.baseline import isotonic_increasing, level_image
from .confirmation import Detector as Online

ROOT = Path(__file__).resolve().parents[1] / "shape"
EXPANDED = ROOT / "expanded.npz"


def project(r):
    if r.shape != (1024,) or not np.isfinite(r).all() or r.min() <= 0:
        raise ValueError("Invalid radius curve")
    out = np.full(1024, 2, dtype="f")
    out[96:] = np.repeat(
        np.maximum(2, isotonic_increasing(r.reshape(64, 16).mean(1)[6:])), 16
    )
    return out


def variants(blocks, pitch):
    base = direct_radius(blocks, pitch)
    expanded = direct_radius(blocks, pitch, EXPANDED)
    return dict(
        base=base, monotone=project(base), expanded=expanded, combined=project(expanded)
    )


class Detector(Online):
    def finalize(self):
        net = self.network
        if len(net.trace) != 1024:
            raise ValueError("Incomplete scan")
        r = project(direct_radius(net.ref, net.pitch, EXPANDED))
        image = level_image(net.trace, net.retrace).astype("f")
        return dict(tip_radius_per_line=r, surface=invert(image, r, net.pitch))
