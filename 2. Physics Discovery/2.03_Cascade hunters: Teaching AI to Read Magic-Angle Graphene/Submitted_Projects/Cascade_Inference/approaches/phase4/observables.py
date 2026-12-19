"""Physical readouts on a common filling grid, preserving the two sides."""
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from approaches.a3 import extract as a3

LABELS = ("theta", "eps", "w0w1")
NU = np.arange(-30, 31) / 10


def triple(row):
    return tuple(float(row[k]) for k in LABELS)


def correlation(x, y):
    x = x - x.mean()
    y = y - y.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.sum(x * y) / norm) if norm > 0 else None


def normalize(y, sigma):
    """Gate or filling by energy, 1 meV spacing."""
    pos = np.maximum(y, 0.)
    mean = pos.mean(axis=-1, keepdims=True)
    if (mean <= 0).any() or not np.isfinite(mean).all():
        raise ValueError("Empty differential spectrum")
    return gaussian_filter1d(pos / mean, sigma, axis=-1, mode="reflect")


def energy_grid(limit):
    return np.arange(-limit, limit + 1, dtype=float)


def sample_energy(bias, data, energy, sigma):
    """Inputs and outputs are gate by energy. No extrapolation."""
    interpolated = interp1d(bias, data, axis=-1, assume_sorted=True, bounds_error=True)(energy)
    return normalize(interpolated, sigma)


def nearest(source, target, tolerance=0.16):
    """Closest filling index with lower tie break. Reject gaps and uncovered wings."""
    if np.any(np.diff(source) <= 0):
        raise ValueError("Invalid filling grid")
    if target.min() < source[0] - .005 or target.max() > source[-1] + .005:
        raise ValueError("Uncovered filling")
    hi = np.clip(np.searchsorted(source, target), 1, len(source) - 1)
    i = hi - (target - source[hi - 1] <= source[hi] - target)
    if np.max(abs(source[i] - target)) > tolerance:
        raise ValueError("Excessive filling gap")
    return i


def windows(t, pinned):
    """Midpoint boundaries, in filling. Edge runs give observed lengths only."""
    out = []
    for i, j in a3._runs(pinned):
        left = t[i] if i == 0 else (t[i - 1] + t[i]) / 2
        right = t[j] if j == len(t) - 1 else (t[j] + t[j + 1]) / 2
        out.append(dict(start=float(left), end=float(right), width=float(right - left),
                        left_censored=i == 0, right_censored=j == len(t) - 1))
    return out


def finite(d):
    return {k: (float(v) if np.isfinite(v) else None) for k, v in d.items()}


def summarize(energy, nu, image, tolerances=(3, 4, 5)):
    """Input image is a smoothed column-normalized matrix, filling by meV."""
    if (image.shape != (len(nu), len(energy)) or not np.allclose(np.diff(nu), .1)
            or not np.allclose(np.diff(energy), 1.) or not np.allclose(energy, -energy[::-1])):
        raise ValueError("Expected uniform energy and filling grid")
    ridge = a3.ridge(energy, image.T)
    g = 9.5 * nu
    out = {}
    for sign, name in ((-1, "holes"), (1, "electrons")):
        ids = np.flatnonzero(sign * nu > 0)[::sign]
        if len(ids) < 4:
            continue
        t = sign * nu[ids]
        e = sign * ridge[ids]
        y = image[ids, ::sign]
        center = y[:, abs(energy) <= 5].sum(1) / y.sum(1)
        pos = y[:, energy > 5].sum(1)
        neg = y[:, energy < -5].sum(1)
        asym = (pos - neg) / np.maximum(pos + neg, 1.e-15)
        peaks = [len(find_peaks(row, prominence=.1 * row.max(), distance=5)[0]) for row in y]
        f, _ = a3.side_features(energy, g, image.T, ridge, sign)
        for key in ("R1", "R2", "W1", "W0", "B0", "D1"):
            f[key] /= 9.5
        jump = [{"at": float((t[j] + t[j + 1]) / 2), "dE": float(e[j + 1] - e[j])}
                for j in np.flatnonzero(abs(np.diff(e)) >= 8)]
        pin = {str(tol): dict(fraction=float((abs(e) <= tol).mean()),
                              runs=windows(t, abs(e) <= tol)) for tol in tolerances}
        out[name] = dict(n=len(ids), t=t.tolist(), ridge=e.tolist(), center=center.tolist(),
                         central=float(center.mean()), asym=float(asym.mean()),
                         multiple=float(np.mean(np.array(peaks) >= 2)),
                         edge=float(np.mean(abs(e) >= energy.max() - 1)),
                         median_abs=float(np.median(abs(e))), jumps=jump,
                         pin=pin, landmarks=finite(f))
    grid = {int(round(10 * v)): i for i, v in enumerate(nu)}
    both = [k for k in grid if k > 0 and -k in grid]
    out["mirror"] = (correlation(image[[grid[k] for k in both]],
                                 image[[grid[-k] for k in both], ::-1])
                     if len(both) >= 4 else None)
    return out


def compare(energy, x, data, eta, theory, tolerances):
    """Diagnostic readout only. Use physical gates to select common support."""
    b, a, c = eta
    target = b + NU * (a + c * NU)
    use = (target >= x.min()) & (target <= x.max())
    nu = NU[use]
    observed = interp1d(x, data, axis=0, bounds_error=True, assume_sorted=True)(target[use])
    model = theory[1][nearest(theory[0], nu)]
    return dict(observed=summarize(energy, nu, observed, tolerances),
                model=summarize(energy, nu, model, tolerances))
