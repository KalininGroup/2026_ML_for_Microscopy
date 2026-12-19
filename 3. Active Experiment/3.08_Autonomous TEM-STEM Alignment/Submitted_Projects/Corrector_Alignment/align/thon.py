"""Thon-ring fit of TEM images: defocus and two-fold astigmatism from the power spectrum.

The fit is joint over a defocus series. Each image i is taken at a known knob offset d_i, so its true
defocus is df0 + d_i with one shared df0 and one shared astigmatism. The rings of every image constrain the
same three numbers, which is what lets a 224 px image pin defocus well below a nanometer.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

BG = 12


def spectrum(im, px):
    """Flattened power spectrum, its frequency grid (1/Å) and azimuth."""
    n = im.shape[0]
    w = np.hanning(n)
    F = np.abs(np.fft.fftshift(np.fft.fft2((im - im.mean()) * np.outer(w, w)))) ** 2
    L = np.log(F + 1e-12 * F.max())
    # Rings are 5-10 px apart at the defoci used; a 12 px blur of the log spectrum is the background,
    # local RMS normalizes the falloff so outer rings weigh as much as inner ones.
    d = L - gaussian_filter(L, BG)
    d /= np.sqrt(gaussian_filter(d * d, 2 * BG)) + 1e-9
    f = np.fft.fftshift(np.fft.fftfreq(n, px))
    kx, ky = np.meshgrid(f, f)
    return d, np.hypot(kx, ky), np.arctan2(ky, kx)


def chi(k, ph, lam, df, ax, ay, cs):
    """Phase shift (rad) for defocus df and astigmatism vector (ax, ay), Å; A1 enters as 2φ."""
    a = 0.5 * lam * lam * k * k * (df + ax * np.cos(2 * ph) + ay * np.sin(2 * ph))
    return 2 * np.pi / lam * (a + 0.25 * lam ** 4 * k ** 4 * cs)


class Series:
    """Spectra at known defocus offsets, fitted jointly."""

    def __init__(self, lam, cs, kmin=0.06, kmax=0.5):
        self.lam, self.cs, self.kmin, self.kmax = lam, cs, kmin, kmax
        self.items = []

    def add(self, im, px, d_off):
        d, k, ph = spectrum(im, px)
        m = (k > self.kmin) & (k < min(self.kmax, 0.45 / px))
        self.items.append((d[m], k[m], ph[m], d_off))

    def cost(self, p, w=0.0, sub=1):
        df, ax, ay = p[:3]
        w = p[3] if len(p) > 3 else w
        c = 0.0
        for d, k, ph, off in self.items:
            d, k, ph = d[::sub], k[::sub], ph[::sub]
            # sin^2(chi + w) up to a constant is -cos(2 chi + 2w)/2, w the amplitude-contrast phase;
            # normalized correlation per image
            mdl = -np.cos(2 * chi(k, ph, self.lam, df + off, ax, ay, self.cs) + 2 * w)
            c -= np.dot(d, mdl) / np.sqrt(np.dot(d, d) * np.dot(mdl, mdl))
        # Amplitude contrast of a thin specimen is a few hundredths of a radian. Unbounded, w took -0.5 on
        # seed 9 and let a wrong defocus basin (26 nm off) fit the rings; the wall keeps it physical.
        return c / len(self.items) + 10 * max(0.0, abs(w) - 0.2) ** 2

    def fit(self, df_lo=-3000.0, df_hi=3000.0, astig_max=600.0, x0=None):
        """Coarse grid in (df, ax, ay) unless x0 = (df, ax, ay, w) is given, then Nelder-Mead.
        Returns (df0, ax, ay, w, cost), Å and rad."""
        if x0 is None:
            x0 = self._grid(df_lo, df_hi, astig_max)
        r = minimize(self.cost, x0, method="Nelder-Mead",
                     options={"xatol": 0.01, "fatol": 1e-8, "maxiter": 4000,
                              "initial_simplex": x0 + np.vstack([np.zeros(4), np.diag([20, 20, 20, 0.1])])})
        return (*r.x, r.fun)

    def _sectors(self, dfs, n=12):
        """Astigmatism start from defocus fitted alone in n azimuthal sectors: df(φ) = df + ax cos2φ + ay sin2φ."""
        best = []
        for j in range(n):
            lo, hi = -np.pi + 2 * np.pi * j / n, -np.pi + 2 * np.pi * (j + 1) / n
            c = np.zeros(len(dfs))
            for d, k, ph, off in self.items:
                m = (ph >= lo) & (ph < hi)
                dm = d[m]
                for i, df in enumerate(dfs):
                    mdl = -np.cos(2 * chi(k[m], ph[m], self.lam, df + off, 0, 0, self.cs))
                    c[i] -= np.dot(dm, mdl) / np.sqrt(np.dot(dm, dm) * np.dot(mdl, mdl))
            best.append((0.5 * (lo + hi), dfs[np.argmin(c)]))
        phs, d = np.array(best).T
        A = np.column_stack([np.ones_like(phs), np.cos(2 * phs), np.sin(2 * phs)])
        x = np.linalg.lstsq(A, d, rcond=None)[0]
        # one pass of outlier rejection: a sector can land a ring off
        r = np.abs(d - A @ x)
        keep = r <= max(3 * np.median(r), 30.0)
        return np.linalg.lstsq(A[keep], d[keep], rcond=None)[0]

    def _grid(self, df_lo, df_hi, astig_max):
        # Defocus alone on a 1 nm grid, then short Nelder-Mead runs from the three best minima with 13
        # astigmatism starts each, on every other pixel. A fixed astigmatism grid with 7 nm steps missed the
        # basin on 2 of 3 seed-1 frames: at 200-300 nm defocus the rings shift a full period for ~5 nm of A1.
        # The 13 starts still missed it on seeds 110 and 115 (A1 42 and 49 nm), so the per-sector estimate
        # is added as a start of its own.
        dfs = np.arange(df_lo, df_hi, 10.0)
        c0 = np.array([self.cost((df, 0, 0), sub=2) for df in dfs])
        loc = [i for i in range(1, len(dfs) - 1) if c0[i] <= c0[i - 1] and c0[i] <= c0[i + 1]]
        starts = [(0.0, 0.0)] + [(r * np.cos(t), r * np.sin(t)) for r in (astig_max / 3, 2 * astig_max / 3)
                                 for t in np.arange(6) * np.pi / 3 + (r > astig_max / 2) * np.pi / 6]
        x0s = [np.array([dfs[i], ax, ay, 0.0]) for i in sorted(loc, key=lambda i: c0[i])[:3] for ax, ay in starts]
        x0s.append(np.array([*self._sectors(np.arange(df_lo, df_hi, 20.0)), 0.0]))
        best = None
        for x0 in x0s:
            o = minimize(lambda p: self.cost(p, sub=2), x0, method="Nelder-Mead",
                         options={"maxiter": 300, "initial_simplex": x0 + np.vstack([np.zeros(4), np.diag([30, 60, 60, 0.15])])})
            if best is None or o.fun < best.fun:
                best = o
        return best.x
