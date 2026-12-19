"""Synthetic case (c): height integration from BSD. Periodic Fourier (Frankot-Chellappa) x discrete cosine
(least squares with Neumann boundary) x Fourier with mirrored extension of correct signs.

Surface with known, non-periodic ground truth (256 x 256 px of 27.87 nm): slope, scratches (RMS 10 nm), a
100 nm bump cut by the edge, a 390 nm pit with steep walls; two gradient lines with NaN, filled by the same
interpolation for the three methods. Slopes at pixel center, with correlated noise (R² per pixel of 1, 0.5 and
0.1). Tikhonov regularization with the same parameter chosen per method on 5 fitting seeds, evaluated on another 20.
Error: RMS in nm and in % of amplitude (peak-to-valley of the truth without the plane), after removing mean and
plane; in the field, at the edge (up to 20 px) and in the interior.
Negative control: periodic surface, where no method should win.

Criterion, written before running:
- without noise, slope plus bump cut by the edge recover to within a constant (error < 1% of amplitude);
- the cosine (or the mirrored) replaces the periodic Fourier if, with noise, it reduces the edge error by at least
  20% in 80% of the 20 seeds, without worsening the interior by more than 5% (median).

usage: python case_integration.py
"""

import io
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import dctn, fft2, fftfreq, idctn, ifft2

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")

n, EDGE = 256, 20
Y, X = np.mgrid[0:n, 0:n].astype(float)
NAN_LINES = (60, 61)
VALID = np.ones((n, n), bool)
VALID[list(NAN_LINES), :] = False
DIST = np.minimum.reduce([Y, X, n - 1 - Y, n - 1 - X])
AT_EDGE, IN_MIDDLE = (DIST < EDGE) & VALID, (DIST >= EDGE) & VALID


def surface(rng, kind):
    """Return a synthetic surface of the requested kind."""
    if kind == "periodic":
        return sum(
            a * np.sin(2 * np.pi * (kx * X + ky * Y) / n + rng.uniform(0, 2 * np.pi))
            for a, kx, ky in ((40, 2, 1), (25, 5, 3), (15, 9, 7))
        )
    h = 0.5 * X + 0.2 * Y + 100 * np.exp(-((X + 8) ** 2 + (Y - 128) ** 2) / (2 * 25**2))
    if kind == "smooth":
        return h
    t = ndi.gaussian_filter(rng.standard_normal((n, n)), (12, 1.2))
    r = np.hypot(X - 170, Y - 90)
    return h + 10 * t / t.std() - 390 * np.clip(1 - (r / 18) ** 8, 0, None)


def fc(gx, gy, mu):
    """Integrate gradients with the periodic Fourier method (Frankot-Chellappa)."""
    wy, wx = 2 * np.pi * fftfreq(gx.shape[0])[:, None], 2 * np.pi * fftfreq(gx.shape[1])[None, :]
    den = wx**2 + wy**2 + mu
    den[0, 0] = 1.0
    Hh = (-1j * wx * fft2(gx) - 1j * wy * fft2(gy)) / den
    Hh[0, 0] = 0
    return np.real(ifft2(Hh))


def mirrored(gx, gy, mu):
    """Integrate gradients by mirroring the field and using periodic Fourier."""
    gxe = np.block([[gx, -gx[:, ::-1]], [gx[::-1, :], -gx[::-1, ::-1]]])
    gye = np.block([[gy, gy[:, ::-1]], [-gy[::-1, :], -gy[::-1, ::-1]]])
    return fc(gxe, gye, mu)[:n, :n]


def cosine(gx, gy, mu):
    """Integrate gradients with the discrete cosine method (Neumann boundary)."""
    ex, ey = 0.5 * (gx[:, :-1] + gx[:, 1:]), 0.5 * (gy[:-1, :] + gy[1:, :])  # difference on each edge
    div = np.zeros((n, n))
    div[:, :-1] += ex
    div[:, 1:] -= ex
    div[:-1, :] += ey
    div[1:, :] -= ey
    c = 2 * np.cos(np.pi * np.arange(n) / n) - 2
    lam = c[:, None] + c[None, :] - mu
    lam[0, 0] = 1.0
    D = dctn(div, type=2, norm="ortho") / lam
    D[0, 0] = 0
    return idctn(D, type=2, norm="ortho")


METHODS = {"periodic Fourier": fc, "cosine": cosine, "mirrored": mirrored}
MUS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
A = np.c_[np.ones(n * n), X.ravel(), Y.ravel()]


def without_plan(e):
    """Remove the best-fit plane from the field."""
    c, *_ = np.linalg.lstsq(A[VALID.ravel()], e[VALID], rcond=None)
    return e - (A @ c).reshape(n, n)


def inputs(rng, h, r2):
    """Return noisy gradients of h, with NaN lines filled by interpolation."""
    gy, gx = np.gradient(h)
    if r2 < 1:
        outside = VALID & (ndi.gaussian_filter(h, 3) > h.min() / 3)
        for g in (gx, gy):
            e = ndi.gaussian_filter(rng.standard_normal((n, n)), 1.0)
            g += e / e.std() * g[outside].std() * np.sqrt(1 / r2 - 1)
    for g in (gx, gy):  # NaN lines, filled by interpolation between neighboring lines
        g[list(NAN_LINES), :] = np.nan
        a, b = NAN_LINES[0] - 1, NAN_LINES[-1] + 1
        for j, lin in enumerate(NAN_LINES, 1):
            g[lin] = g[a] + (g[b] - g[a]) * j / (len(NAN_LINES) + 1)
    return gx, gy


def errors(h, hh):
    """Return RMS error over the field, edge, interior, and the amplitude of the truth."""
    e = without_plan(hh - h)
    amp = np.ptp(without_plan(h)[VALID])
    rms = lambda m: float(np.sqrt(np.mean(e[m] ** 2)))
    return rms(VALID), rms(AT_EDGE), rms(IN_MIDDLE), amp


if __name__ == "__main__":
    print(
        "Without noise (one realization): RMS error in the field, at the edge and in the interior, "
        "in nm and in % of amplitude"
    )
    for kind in ("smooth", "periodic", "full"):
        h = surface(np.random.default_rng(0), kind)
        gx, gy = inputs(np.random.default_rng(0), h, 1.0)
        for name, f in METHODS.items():
            t, b, m, amp = errors(h, f(gx, gy, 0.0))
            print(f"  {kind:9s} {name:17s}: {t:7.2f} nm ({t / amp:6.2%}) | edge {b:7.2f} nm | interior {m:7.2f} nm")
        if kind == "smooth":
            ok = {
                name: errors(h, f(gx, gy, 0.0))[0] / errors(h, f(gx, gy, 0.0))[3] < 0.01 for name, f in METHODS.items()
            }
            print(
                "  verdict without noise (slope + cut bump): "
                + ", ".join(f"{k} {'recovers' if v else 'does not recover'}" for k, v in ok.items())
            )

    for kind in ("full", "periodic"):
        for r2 in (0.5, 0.1):
            mu_best = {}
            for name, f in METHODS.items():  # choose μ on fitting seeds, separate from evaluation seeds
                res = []
                for mu in MUS:
                    v = [
                        errors(h, f(*inputs(np.random.default_rng(s), h, r2), mu))[0]
                        for s in range(100, 105)
                        for h in [surface(np.random.default_rng(s), kind)]
                    ]
                    res.append(np.median(v))
                mu_best[name] = MUS[int(np.argmin(res))]
            R = {name: [] for name in METHODS}
            for s in range(20):
                h = surface(np.random.default_rng(s), kind)
                gx, gy = inputs(np.random.default_rng(s), h, r2)
                for name, f in METHODS.items():
                    R[name].append(errors(h, f(gx, gy, mu_best[name])))
            print(f"\n[{kind}, R² = {r2}] median of 20 seeds: field | edge | interior (nm); chosen μ")
            for name in METHODS:
                a = np.array(R[name])
                print(
                    f"  {name:17s}: {np.median(a[:, 0]):7.2f} ({np.median(a[:, 0] / a[:, 3]):6.2%}) | "
                    f"{np.median(a[:, 1]):7.2f} | {np.median(a[:, 2]):7.2f}; μ = {mu_best[name]}"
                )
            p = np.array(R["periodic Fourier"])
            for height_channel in ("cosine", "mirrored"):
                a = np.array(R[height_channel])
                gain = np.mean(a[:, 1] <= 0.8 * p[:, 1])
                degradation = np.median(a[:, 2] / p[:, 2]) - 1
                print(
                    f"  {height_channel} against periodic Fourier: edge at least 20% lower in "
                    f"{gain:.0%} of the seeds; interior {degradation:+.1%} → "
                    + ("replaces" if gain >= 0.8 and degradation <= 0.05 else "does not replace")
                )
