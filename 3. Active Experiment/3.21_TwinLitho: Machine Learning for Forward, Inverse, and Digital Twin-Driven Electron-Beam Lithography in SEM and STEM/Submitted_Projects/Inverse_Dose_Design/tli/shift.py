"""Planning under an unknown process shift.

Three strategies, reported in separate categories because they use different
information:

1. Robust (protocol-compliant): the planner only knows the nominal process and
   a generic tolerance prior. It averages the margin loss over a small
   ensemble of processes drawn from that prior.
2. Calibrated (one extra test exposure): expose a fixed calibration pattern
   once on the real (shifted) process, observe the developed binary pattern,
   fit drift, gain and core width to it, then plan with the fitted model.
   This breaks the host's "nominal planner inputs" rule, so it is reported
   separately; it is what a lab would do with a dose/registration test.
3. Oracle: plan with the true shifted process. An upper bound, not a method.
"""
from dataclasses import replace
import itertools
import numpy as np

from . import TwinLitho, geometry, metrics
from .solver import margin_inverse

# Generic tolerance prior, fixed before looking at the test shift:
# drift up to +/-2 px (1 nm) per axis, gain +/-15 %, core width +/-30 %.
PRIOR = dict(drift=2, gain=(0.85, 1.15), core_rel=(0.7, 1.3))


def sample_prior(nominal, n, seed):
    rng = np.random.default_rng(seed)
    p = nominal
    out = []
    for _ in range(n):
        out.append(replace(p,
                           dx=int(p.dx + rng.integers(-PRIOR['drift'], PRIOR['drift'] + 1)),
                           dy=int(p.dy + rng.integers(-PRIOR['drift'], PRIOR['drift'] + 1)),
                           gain=float(rng.uniform(*PRIOR['gain'])),
                           core=float(p.core * rng.uniform(*PRIOR['core_rel']))))
    return out


def robust_ensemble(nominal, drift=1, gains=(0.9, 1.0), cores_rel=(1.0, 1.2)):
    """A small deterministic ensemble around the nominal process."""
    members = []
    for ddx, ddy in [(0, 0), (drift, 0), (-drift, 0), (0, drift), (0, -drift)]:
        for g, c in itertools.product(gains, cores_rel):
            members.append(TwinLitho(replace(nominal, dx=nominal.dx + ddx, dy=nominal.dy + ddy,
                                              gain=g, core=nominal.core * c)))
    return members


def calibration_pattern(size=80, pitch=0.5):
    """Lines of three widths plus a dot array: sensitive to drift, gain and blur."""
    y, x = (np.indices((size, size)) - (size - 1) / 2) * pitch
    m = np.zeros((size, size), bool)
    for x0, w in [(-12, 1.5), (-7, 2.5), (-1, 4.0)]:          # vertical lines
        m |= (np.abs(x - x0) < w / 2) & (np.abs(y) < 14)
    for y0, w in [(6, 1.5), (11, 3.0)]:                       # horizontal lines
        m |= (np.abs(y - y0) < w / 2) & (x > 3) & (x < 15)
    for cx in (5, 9, 13):                                     # dots
        m |= np.hypot(x - cx, y + 6) < 1.4
    return m.astype(float)


def calibrate(nominal, observed, exposed_dose,
              gains=np.linspace(0.7, 1.3, 25), cores=np.linspace(0.6, 2.0, 29), drift=4):
    """Fit (dx, dy, gain, core) so the model reproduces an observed developed pattern.

    Score is IoU between predicted and observed developed masks; ties go to the
    parameters closest to nominal. Halo and fraction stay at nominal.
    """
    observed = np.asarray(observed, bool)
    best = (-1.0, None)
    for core in cores:
        base = TwinLitho(replace(nominal, core=float(core), gain=1.0, dx=0, dy=0))
        blurred = base.forward(exposed_dose)            # unshifted, unit gain
        for gain in gains:
            e = gain * blurred
            for dx in range(-drift, drift + 1):
                for dy in range(-drift, drift + 1):
                    pred = np.roll(np.roll(e, dy, 0), dx, 1) >= 1   # field is padded; roll is safe here
                    inter = np.count_nonzero(pred & observed)
                    union = np.count_nonzero(pred | observed)
                    iou = inter / union if union else 1.0
                    if iou > best[0] + 1e-12:
                        best = (iou, (dx, dy, float(gain), float(core)))
    dx, dy, gain, core = best[1]
    return replace(nominal, dx=dx, dy=dy, gain=gain, core=core), best[0]
