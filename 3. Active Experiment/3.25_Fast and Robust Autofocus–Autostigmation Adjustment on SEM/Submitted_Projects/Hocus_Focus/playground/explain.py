"""Numbers for the Fourier Focus explainer page (ui/dfd-explained), from the recorded images and kyle's own Fourier Focus code."""
from functools import lru_cache

import numpy as np

import dfd
import methods as M

V1 = dfd.PolarBins((388, 388))                 # version 1: one flat noise level per direction
RINGS = np.linspace(0.01, 0.40, 27)
SIZE = 49                                      # side of the 2-D spectrum pictures


def _rings():
    fy, fx = np.fft.fftfreq(388)[:, None], np.fft.fftfreq(388)[None, :]
    r = np.hypot(fx, fy)
    lab = np.digitize(r, RINGS) - 1
    lab[lab >= len(RINGS) - 1] = -1
    return r, lab


R, LAB = _rings()
COUNT = np.bincount(LAB[LAB >= 0], minlength=len(RINGS) - 1)


def ring_mean(P):
    return np.bincount(LAB[LAB >= 0], P[LAB >= 0], len(RINGS) - 1) / COUNT


@lru_cache(maxsize=256)
def frame(v, at):
    """Everything the page needs from one image. at = grid index, up to 2 steps past the recorded settings."""
    img = M.rl_agent.frame(M.DATA, v, tuple(a - o for a, o in zip(at, M.volume(v).opt))).astype(float)
    x = dfd._periodic(img - img.mean())
    P = np.abs(np.fft.fft2(x)) ** 2 / x.size
    B = M.BINS
    col = P[B.rows].mean(0)                    # the rows |fy| > 0.4, where hardly any detail is left
    use = B.u > 0.02
    c, *_ = np.linalg.lstsq(B.V[use], np.log(col[use]), rcond=None)
    curve = np.exp(B.V @ c)                    # the code's noise curve N(|fx|)
    flat = float(np.median(P[(R >= 0.42) & (R < 0.5)]))
    u = np.linspace(0, 0.5, 26)
    seen = [float(col[(B.u >= a) & (B.u < b)].mean()) for a, b in zip(u[:-1], u[1:])]
    show = np.fft.fftshift(P)[194 - 98:194 + 98, 194 - 98:194 + 98].reshape(49, 4, 49, 4).mean((1, 3))
    return {"P": ring_mean(P), "N": ring_mean(np.broadcast_to(curve, P.shape)), "flat": flat,
            "u": (u[:-1] + u[1:]) / 2, "col": seen, "curve": np.interp((u[:-1] + u[1:]) / 2, B.u[:194], curve[:194]), "pic": np.log10(show + 1e-9),
            "v1": V1.spectrum(img), "v2": B.spectrum(img)}


def check(v, at, pad=0):
    vol = M.volume(v)
    if any(not -pad <= a < n + pad for a, n in zip(at, vol.shape)):
        raise ValueError("outside the recorded settings")


def r3(x):
    return [None if not np.isfinite(a) else float(f"{a:.4g}") for a in np.ravel(x)]


def pair(v, a, b):
    """Two images: ring spectra, noise, and the straight-line fit of the log ratio."""
    check(v, a), check(v, b)
    A, B = frame(v, a), frame(v, b)
    f = (RINGS[:-1] + RINGS[1:]) / 2
    X = (2 * np.pi * f) ** 2
    out = {"f": r3(f), "x": r3(X), "u": r3(A["u"]), "frames": [{"P": r3(q["P"]), "N": r3(q["N"]), "flat": q["flat"], "col": r3(q["col"]), "curve": r3(q["curve"])} for q in (A, B)]}
    for name, na, nb in (("curve", A["N"], B["N"]), ("flat", A["flat"], B["flat"])):
        sa, sb = A["P"] - na, B["P"] - nb
        for least in (3.0, 1.5, 1.0, 0.3):      # signal to noise needed, as in dfd.delta_cov (which stops at 1)
            ok = (sa > least * na) & (sb > least * nb)
            if ok.sum() >= 4:
                break
        y = np.where((sa > 0) & (sb > 0), np.log(np.maximum(sb, 1e-12) / np.maximum(sa, 1e-12)), np.nan)
        fit = None
        if ok.sum() >= 2:
            w = COUNT[ok] / ((1 + na / sa[ok] if np.isscalar(na) else 1 + (na / sa)[ok]) ** 2 + (1 + nb / sb[ok] if np.isscalar(nb) else 1 + (nb / sb)[ok]) ** 2)
            s, c = np.polyfit(X[ok], y[ok], 1, w=np.sqrt(w))
            fit = {"slope": float(s), "icept": float(c)}
        out[name] = {"y": r3(y), "used": ok.tolist(), "fit": fit}
    return out


@lru_cache(maxsize=128)
def column(v, x, y):
    """Blur change between every two focus settings at one stigmator setting, with both noise models (dfd.delta_cov, px^2)."""
    check(v, (0, x, y))
    n, out = M.volume(v).shape[0], {}
    for name, bins, key in (("curve", M.BINS, "v2"), ("flat", V1, "v1")):
        D = [[None] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j:
                    d = dfd.delta_cov(bins, frame(v, (i, x, y))[key], frame(v, (j, x, y))[key])
                    D[i][j] = None if d is None else [round(float(d.iso), 4), *[round(float(a), 4) for a in d.aniso]]
        out[name] = D
    return out


def spectrum(v, at, ref):
    """2-D log spectrum of one image and its blur relative to another (xx, yy, xy in px^2)."""
    check(v, at), check(v, ref)
    q = frame(v, at)
    d = None if at == ref else dfd.delta_cov(M.BINS, frame(v, ref)["v2"], q["v2"])
    lo, hi = np.percentile(q["pic"], [5, 99.5])
    return {"size": SIZE, "fmax": 98 / 388, "pic": np.clip(255 * (q["pic"] - lo) / (hi - lo), 0, 255).astype(int).ravel().tolist(),
            "blur": None if d is None else [round(float(a), 3) for a in (d.dxx, d.dyy, d.dxy)]}


def trace(v, start):
    """One Fourier Focus run with the answer it held after every fit, in steps from the start."""
    check(v, start)
    log = []
    with M.LOCK:
        steps, final, outcome, _ = M.run_dfd2(v, start, log=log)
    opt = M.volume(v).opt
    return {"outcome": outcome, "final": [a - b for a, b in zip(final, start)], "truth": [a - b for a, b in zip(opt, start)], "images": [[a - b for a, b in zip(s["at"], start)] for s in steps],
            "kinds": [s["kind"] for s in steps],
            "fits": [{"n": int(q[5]), "opt": r3(q[1]), "sd": r3(q[2]), "k": float(q[3]), "est": r3(q[6])} for q in log]}
