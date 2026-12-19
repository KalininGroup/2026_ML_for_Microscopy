"""Score how well a simulated Δf image explains an experimental one.

The simulation's absolute Δf scale and offset are not trusted (unknown tip height
offset, CO stiffness, PNG exports without units), so they are fitted:
    exp ≈ gain * sim(rotated, shifted) + offset
Both images must already share the same pixel size.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation


@dataclass
class Match:
    chi2_red: float      # mean squared residual / noise_sigma^2; ~1 means fit down to the noise
    r: float             # Pearson correlation after alignment
    angle: float         # degrees, rotation applied to sim
    mirrored: bool
    shift: tuple         # (dy, dx) pixels applied to sim
    gain: float
    offset: float
    residual: np.ndarray  # exp - fitted sim; where the model fails


def _fit_to_shape(img, shape):
    """Centre-pad (edge values) or centre-crop img to shape."""
    out = np.asarray(img, dtype=float)
    for axis, n in enumerate(shape):
        d = n - out.shape[axis]
        if d > 0:
            pad = [(0, 0), (0, 0)]
            pad[axis] = (d // 2, d - d // 2)
            out = np.pad(out, pad, mode="edge")
        elif d < 0:
            start = -d // 2
            out = np.take(out, range(start, start + n), axis=axis)
    return out


def _std(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def compare(sim, exp, noise_sigma, angles=np.arange(0, 360, 2.0), allow_mirror=True, mask=None):
    """Best Match of sim to exp over rotations (and mirror), translation, gain and offset.

    mask selects the pixels scored (e.g. the molecule plus a margin); default all.
    gain is constrained positive: a fit needing inverted contrast is rejected.

    chi2_red treats pixels as independent. Real pixels are correlated (scan
    filtering, finite resolution), so differences in chi2_red between candidates
    rank them correctly but overstate how decisive the difference is.
    """
    exp = np.asarray(exp, dtype=float)
    sim = _fit_to_shape(sim, exp.shape)
    m = np.ones(exp.shape, bool) if mask is None else mask
    best = None
    for mirrored in ([False, True] if allow_mirror else [False]):
        base = sim[:, ::-1] if mirrored else sim
        for angle in angles:
            rot = ndimage.rotate(base, angle, reshape=False, order=1, mode="nearest")
            shift, _, _ = phase_cross_correlation(_std(exp), _std(rot), upsample_factor=10,
                                                  normalization=None)
            moved = ndimage.shift(rot, shift, order=1, mode="nearest")
            A = np.column_stack([moved[m], np.ones(m.sum())])
            (gain, offset), *_ = np.linalg.lstsq(A, exp[m], rcond=None)
            if gain <= 0:
                continue
            residual = exp - (gain * moved + offset)
            chi2 = np.mean(residual[m] ** 2) / noise_sigma ** 2
            if best is None or chi2 < best.chi2_red:
                r = np.corrcoef(moved[m], exp[m])[0, 1]
                best = Match(chi2, r, float(angle), mirrored, tuple(shift), gain, offset, residual)
    if best is None:
        raise ValueError("no orientation gave positive contrast gain; check polarity of inputs")
    return best
