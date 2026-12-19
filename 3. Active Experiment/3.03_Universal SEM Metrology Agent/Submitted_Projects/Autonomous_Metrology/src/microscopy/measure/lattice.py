"""Square-lattice basis and period (strategy um-lens-period, sections 3.1-3.4).

The basis comes from the 2-D power spectrum: k1 = strongest peak of the smallest-|k| family, k2 = the peak of the
same length at 90 degrees. Sub-harmonic peaks fail the identity check but never replace the basis (replacing it
would report sqrt(2)*a or 2a). Each basis vector is then refined by maximising |F(k)|^2 over continuous k
(maximum-likelihood frequency), and a projection comb fit gives an independent second estimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from microscopy.measure.opm import comb_fit

PAD = 2048


@dataclass
class Lattice:
    a_x: float  # px, basis vector closest to image x
    a_y: float  # px
    angle: float  # rad, angle of k1 from image x
    snr: float
    ortho_err_deg: float
    diag_ok: bool
    subharmonic: bool
    comb_x: float = float("nan")  # px, estimator B along k_x
    comb_y: float = float("nan")
    notes: list[str] = field(default_factory=list)
    prep: np.ndarray | None = field(default=None, repr=False, compare=False)  # _prep(img), for callers that need it


def _prep(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, np.float64)
    hi = np.percentile(a, 99.5)
    a = np.minimum(a, hi)
    a = a - ndimage.gaussian_filter(a, 64)
    a /= max(float(a.std()), 1e-12)
    h, w = a.shape
    return a * np.outer(np.hanning(h), np.hanning(w))


def _dft_power(a: np.ndarray, kx: float, ky: float) -> float:
    """|F(k)|^2 at a continuous wave vector (cycles per px), separable in x and y."""
    h, w = a.shape
    ex = np.exp(-2j * math.pi * kx * np.arange(w))
    ey = np.exp(-2j * math.pi * ky * np.arange(h))
    return float(abs(ey @ (a @ ex)) ** 2)


def _refine(a: np.ndarray, k: np.ndarray, step: float) -> np.ndarray:
    """Quadratic-surface maximum of log|F|^2 on a 3x3 grid around k, twice (step in cycles/px)."""
    k = k.astype(np.float64).copy()
    for s in (step, step / 4):
        offs = [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
        z = np.array([math.log(max(_dft_power(a, k[0] + i * s, k[1] + j * s), 1e-300)) for i, j in offs])
        X = np.array([[1, i, j, i * i, j * j, i * j] for i, j in offs], np.float64)
        c, *_ = np.linalg.lstsq(X, z, rcond=None)
        H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
        try:
            d = -np.linalg.solve(H, c[1:3])
        except np.linalg.LinAlgError:
            break
        if np.all(np.abs(d) <= 1.5) and np.all(np.linalg.eigvalsh(H) < 0):
            k = k + d * s
        else:
            j = int(np.argmax(z))
            k = k + np.array(offs[j], np.float64) * s
    return k


def measure_lattice(img: np.ndarray, min_px: float, max_px: float) -> Lattice | None:
    a = _prep(img)
    _h, _w = a.shape
    p = np.abs(np.fft.fft2(a, (PAD, PAD))) ** 2
    f = np.fft.fftfreq(PAD)
    fx, fy = f[None, :], f[:, None]
    fr = np.hypot(fx, fy)
    band = (fr >= 1 / max_px) & (fr <= 1 / min_px) & ((fx > 0) | ((fx == 0) & (fy > 0)))
    q = np.where(band, p, 0.0)
    loc = (q == ndimage.maximum_filter(q, size=7)) & band
    ys, xs = np.nonzero(loc)
    if len(ys) == 0:
        return None
    pw = q[ys, xs]
    order = np.argsort(pw)[::-1][:60]
    ys, xs, pw = ys[order], xs[order], pw[order]
    kr = fr[ys, xs]
    snr = np.empty(len(ys))
    # The ring of each peak lies inside the band: search the band's non-peak pixels only (same pixels, same order,
    # same median as masking the full 2048^2 grid; that took ~0.15 s per lattice for up to 60 peaks).
    off = band & ~loc
    fr_off, p_off = fr[off], p[off]
    for i in range(len(ys)):
        ring = np.abs(fr_off - kr[i]) < 0.1 * kr[i]
        snr[i] = pw[i] / max(float(np.median(p_off[ring])) if ring.any() else 1e-30, 1e-30)
    good = snr >= 6
    if not good.any():
        return None
    ys, xs, pw, kr, snr = ys[good], xs[good], pw[good], kr[good], snr[good]
    kvec = np.stack([f[xs], f[ys]], axis=1)
    # Basis family = smallest |k| among STRONG peaks (>= 10 % of the strongest). Weak low-k maxima (the finite
    # field's sinc ripple, noise) passed SNR 6 on fake seeds 1-3 and doubled the period; they now only feed the
    # sub-harmonic probe, which flags them without replacing the basis (strategy 3.2 step 6).
    strong = pw >= 0.1 * pw.max()
    kmin = kr[strong].min()
    fam = np.flatnonzero(strong & (kr <= kmin * 1.03))
    i1 = fam[int(np.argmax(pw[fam]))]
    k1 = kvec[i1]
    ang1 = math.atan2(k1[1], k1[0])
    best2, i2 = -1.0, None
    for i in range(len(kr)):
        if i == i1 or not (0.99 <= kr[i] / kr[i1] <= 1.01):
            continue
        d = math.degrees(abs((math.atan2(kvec[i][1], kvec[i][0]) - ang1 + math.pi / 2) % math.pi - math.pi / 2))
        if abs(d - 90) <= 1.5 and pw[i] > best2:
            best2, i2 = pw[i], i
    notes = []
    if i2 is None:
        # second axis not among the listed peaks: look 90 degrees away directly
        k2 = np.array([-k1[1], k1[0]])
        if k2[0] < 0 or (k2[0] == 0 and k2[1] < 0):
            k2 = -k2
        notes.append("k2 not found as a peak; using k1 rotated 90 deg")
    else:
        k2 = kvec[i2]
    step = 1.0 / PAD
    k1r = _refine(a, k1, step)
    k2r = _refine(a, k2, step)
    bg = float(np.median(p[band]))

    def snr_at(k):
        return _dft_power(a, k[0], k[1]) / max(bg, 1e-30)

    rows = _row_basis(a, k1r, k2r, step, snr_at)
    if rows is not None:
        k1r, k2r = rows
        notes.append("strongest peaks were the diagonals; basis moved to the row peaks at half their sum and difference")
    ortho = abs(math.degrees(math.atan2(k1r[0] * k2r[1] - k1r[1] * k2r[0], k1r @ k2r))) - 90
    diag_ok = snr_at(k1r + k2r) >= 3 or snr_at(k1r - k2r) >= 3
    sub = any(snr_at(v) >= 4 for v in (k1r / 2, k2r / 2, (k1r + k2r) / 2, (k1r - k2r) / 2))
    # the basis vector closest to image x is the fast axis
    if abs(k1r[0]) >= abs(k1r[1]):
        kx, ky = k1r, k2r
    else:
        kx, ky = k2r, k1r
    lat = Lattice(1 / float(np.hypot(*kx)), 1 / float(np.hypot(*ky)), ang1, float(snr[fam].max()),
                  float(ortho), bool(diag_ok), bool(sub), notes=notes, prep=a)
    flat = np.asarray(img, np.float64)
    flat = flat - ndimage.gaussian_filter(flat, 64)  # shared by both combs (it was computed once per comb)
    lat.comb_x = _projection_comb(img, kx, flat)
    lat.comb_y = _projection_comb(img, ky, flat)
    return lat


REBASE_SNR = 12.0  # both half-diagonal peaks must reach this (see _row_basis)
REBASE_REL = 1e-3  # and this share of the strongest peak's power
REBASE_LEN = 0.03  # and sit this close to |k| / sqrt(2)


def _row_basis(a: np.ndarray, k1: np.ndarray, k2: np.ndarray, step: float, snr_at) -> tuple[np.ndarray, np.ndarray] | None:
    """The row basis (k1 +- k2) / 2 when k1, k2 turn out to be the lattice's diagonals, else None.

    An astigmatic frame near one line focus keeps one diagonal (1,1) peak and blurs the row peaks (1,0), (0,1) to a
    few per cent of it, below the 10 % bar of the basis family; the period then reads a / sqrt(2). Sandbox metalens
    seed 1 (2026-12-17, two runs, 15 um and 8 um views): 5 frames read 394-395 nm this way against 558.7 +- 0.5 nm on
    26 others, and the scripted um-lens-period answered 394.3 nm because its focus ladder stops where one spectral
    peak is strongest. A lattice has no power at half the sum of two basis vectors, so real peaks at both
    (k1 + k2) / 2 and (k1 - k2) / 2, of length |k| / sqrt(2), mean k1, k2 are not the basis. Those 5 frames: SNR
    14-5787 on both, 0.7-3.2 % of the diagonal's power, lengths within 2.5 %. The 38 right-basis frames: below 12 on
    one of the two, except four sharp 8 um frames where both basis peaks pass SNR 1e5 and their window leakage reads
    17-65 at the half points: 0.01 % of the peak. Hence the relative bar, set between the two groups.

    The row peaks are weak there (their own refined periods scatter by 1 %), so the returned vectors take only
    their direction from them and their length from the strong diagonal: |k| / sqrt(2), exact for a square lattice
    (394.7-395.0 nm x sqrt(2) = 558.2-558.6 nm on those frames).
    """
    want = float(np.hypot(*k1)) / math.sqrt(2)
    floor = max(REBASE_SNR, REBASE_REL * max(snr_at(k1), snr_at(k2)))
    out = []
    for c in ((k1 + k2) / 2, (k1 - k2) / 2):
        cr = _refine(a, c, step)
        n = float(np.hypot(*cr))
        if snr_at(cr) < floor or abs(n / want - 1) > REBASE_LEN:
            return None
        cr = cr * (want / n)
        if cr[0] < 0 or (cr[0] == 0 and cr[1] < 0):
            cr = -cr
        out.append(cr)
    return out[0], out[1]


def _projection_comb(img: np.ndarray, k: np.ndarray, flat: np.ndarray | None = None) -> float:
    """Estimator B: project every pixel onto the k direction (0.25 px bins), fit row centres with a comb.

    flat: img minus its 64 px Gaussian background, if the caller has it already."""
    if flat is None:
        a = np.asarray(img, np.float64)
        flat = a - ndimage.gaussian_filter(a, 64)
    a = flat
    h, w = a.shape
    kn = k / np.hypot(*k)
    period = 1 / float(np.hypot(*k))
    yy, xx = np.mgrid[0:h, 0:w]
    u = (xx * kn[0] + yy * kn[1]).ravel()
    u0 = u.min()
    b = ((u - u0) / 0.25).astype(int)
    s = np.bincount(b, weights=a.ravel())
    c = np.bincount(b)
    m = c > 0
    prof = np.zeros(len(s))
    prof[m] = s[m] / c[m]
    # keep the well-sampled middle (corners of the frame project onto few pixels)
    good = c >= 0.5 * np.median(c[m])
    idx = np.flatnonzero(good)
    if len(idx) < 40:
        return float("nan")
    prof = prof[idx[0]:idx[-1] + 1]
    prof = ndimage.gaussian_filter1d(prof, max(period / 8 / 0.25, 1.0))
    # centres = extrema of the larger-amplitude polarity: find them as sign changes of the derivative
    best = None
    for pol in (1.0, -1.0):
        g = pol * prof
        d = np.diff(g)
        pk = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0)) + 1
        if len(pk) < 4:
            continue
        amp = float(np.mean(g[pk]))
        if best is None or amp > best[0]:
            best = (amp, pk, g)
    if best is None:
        return float("nan")
    _, pk, g = best
    xs = []
    for i in pk:
        if 0 < i < len(g) - 1:
            y0, y1, y2 = g[i - 1], g[i], g[i + 1]
            den = y0 - 2 * y1 + y2
            xs.append(i + (0.5 * (y0 - y2) / den if den < 0 else 0.0))
    xs = np.array(xs[1:-1]) * 0.25
    if len(xs) < 4:
        return float("nan")
    fit = comb_fit(xs, np.ones(len(xs)), period, max_types=2)
    return fit.period if fit else float("nan")
