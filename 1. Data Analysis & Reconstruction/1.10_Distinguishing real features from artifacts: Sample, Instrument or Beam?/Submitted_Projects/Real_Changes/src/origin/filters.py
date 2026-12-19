"""Can a filter turn one frame into the other? What it cannot explain is the evidence."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from origin.frames import Series, margin, move


def low_pass(series: Series, cutoff: float, softness: float = 0.01) -> Series:
    """Drop the finest detail, where sub-pixel moves are unreliable. The noise left is rescaled to match."""
    n, pad = series.frames.shape[-1], 24
    f = np.pad(series.frames - 1, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    q = np.hypot(*np.meshgrid(np.fft.fftfreq(n + 2 * pad), np.fft.fftfreq(n + 2 * pad)))
    keep = 1 / (1 + np.exp((q - cutoff) / softness))
    f = np.fft.ifft2(np.fft.fft2(f) * keep).real[:, pad:-pad, pad:-pad] + 1
    return Series(series.case, series.specimen, f, series.stage_px, series.pixel_nm, series.noise * (keep ** 2).mean())


def _unexplained(target, sources, noise, ridge, unit_gain=False, patch_px=0):
    """Fraction of the target's signal that no weighted sum of the sources reproduces, noise removed.

    unit_gain: the weights must add up to 1, because a smear moves intensity but does not create it.
    patch_px: also return the value in the worst patch, because damage can sit in one corner of the image."""
    y = target.ravel() - target.mean()
    X = np.stack([s.ravel() - s.mean() for s in sources], 1)
    A, b = X.T @ X, X.T @ y
    # the sources carry noise too: without this ridge the filter would amplify it
    A[np.diag_indices(len(A))] += noise * len(y) + ridge * np.trace(A) / len(A)
    w = np.linalg.solve(A, b)
    if unit_gain:
        g = np.linalg.solve(A, np.ones(len(b)))
        w += g * (1 - w.sum()) / g.sum()
    left = y - X @ w
    signal = y.var() - noise
    if signal < 5 * noise * np.sqrt(2 / len(y)):
        # the target is no more than noise: there is nothing to explain, and the share would be noise divided by
        # noise. Report "no answer" (inf), so that the other direction of the pair decides (see changes)
        return (np.inf, np.inf) if patch_px else np.inf
    noise_left = noise * (1 + (w ** 2).sum())
    share = lambda left_variance: float(np.clip((left_variance - noise_left) / signal, 0, 1))   # a share: 0 to 1
    everywhere = share(left @ left / (len(y) - len(w) - 1))
    if not patch_px:
        return everywhere
    patches = gaussian_filter(left.reshape(target.shape) ** 2, patch_px, mode="reflect")
    return everywhere, share(patches.max())


def free_filter(source, target, shift, noise, cfg):
    """Any small filter: focus, astigmatism and smear are all filters, a changed specimen is not."""
    R = cfg["free_reach_px"]
    m, n = margin(shift, R), target.shape[0]
    a = move(source, *shift)
    sources = [a[m - v:n - m - v, m - u:n - m - u] for v in range(-R, R + 1) for u in range(-R, R + 1)]
    return _unexplained(target[m:n - m, m:n - m], sources, noise, cfg["ridge"], patch_px=cfg["patch_px"])


def smear_filter(source, target, shift, angle, noise, cfg):
    """A filter along one line, total weight 1: what a drifting holder does during the exposure."""
    R = cfg["smear_reach_px"]
    m, n = margin(shift, R), target.shape[0]
    cut = np.s_[m:n - m, m:n - m]
    step = np.array([np.cos(angle), np.sin(angle)])
    sources = [move(source, *(shift + t * step))[cut] for t in range(-R, R + 1)]
    return _unexplained(target[cut], sources, noise, cfg["ridge"], unit_gain=True)


def best_smear(a, b, shift, angle, noise, cfg):
    """The smallest unexplained fraction over small corrections of the shift, taking either frame as the sharper one."""
    def both(s):
        found = min(smear_filter(a, b, s, angle, noise, cfg), smear_filter(b, a, -s, angle, noise, cfg))
        return found if np.isfinite(found) else 0.0     # both frames only noise: nothing to explain

    r = minimize(lambda p: both(shift + p), np.zeros(2), method="Nelder-Mead",
                 options=dict(initial_simplex=[[0, 0], [0.4, 0], [0, 0.4]], xatol=0.03, fatol=5e-4, maxfev=40))
    return r.fun, shift + r.x
