"""Defocus of the microscope picture, judged from the fringes at the edge of the gold particle.

Input: the camera picture cut out of a screenshot, and its scale bar. No number printed by the simulator is used.

1. In each corner of the picture find the straight particle edge: the direction in which the lines of equal distance from
   the picture centre have the most different mean brightness. Averaging along the edge removes most of the noise.
2. Compare the brightness across the edge with computed ones: a sharp phase step seen through an objective lens with
   spherical aberration CS at defocus -800 to 800 nm (wave optics, 200 kV). The best match is the defocus.

Sign: under focus is negative (bright line outside the particle, dark line inside); over focus is positive.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

LAM = 2.508e-3                                                 # electron wavelength at 200 kV, nm
CS = (60 / 1.2) ** 2 / LAM                                     # nm; from the instruction: -60 nm = -1.2 sqrt(CS lambda)
# shape of the edge (phase step in rad, transmitted amplitude, blur in nm): the values that fit the pictures of the
# first sweep best, found without using the focus values
EDGE = dict(phase=2.1, amplitude=0.89, blur=0.06)
MINLEN = 40                                                    # an edge point is a mean over at least this many pixels


def edge_profile(x, df, phase, amplitude, blur):
    """Brightness across the edge at positions x (nm, particle at x < 0) for defocus df (nm)."""
    k = np.fft.fftfreq(x.size, x[1] - x[0])
    w = np.where(x < 0, amplitude * np.exp(1j * phase), 1.0)
    chi = np.pi * LAM * df * k ** 2 + 0.5 * np.pi * CS * LAM ** 3 * k ** 4
    inten = np.abs(np.fft.ifft(np.fft.fft(w) * np.exp(-1j * chi))) ** 2
    return np.fft.ifft(np.fft.fft(inten) * np.exp(-2 * (np.pi * blur * k) ** 2)).real


class FocusEye:
    """Holds the computed edges for one size of pixel."""

    def __init__(self, nm_per_px, dfs=np.arange(-800, 801, 5.0), edge=EDGE):
        self.px = nm_per_px
        self.dfs = dfs
        self.x = (np.arange(4096) - 2048) * 0.025
        self.bank = np.array([edge_profile(self.x, d, **edge) for d in dfs])

    def edges(self, pic):
        """Two clearest edges: (strength, direction in degrees, distance from the centre in nm, brightness, weight)."""
        a = pic.astype(float).mean(2) if pic.ndim == 3 else pic.astype(float)
        n = a.shape[0]
        ok = np.ones_like(a, bool)
        ok[int(0.87 * n):, :int(0.28 * n)] = False             # the scale bar
        yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
        found = []
        for q, (sy, sx) in enumerate([(1, 1), (1, -1), (-1, -1), (-1, 1)]):   # corners; directions from 90 q on
            m = ok & (sy * yy > 0) & (sx * xx > 0)
            x, y, v = xx[m], yy[m], a[m]

            def project(th):
                r = x * np.cos(np.radians(th)) + y * np.sin(np.radians(th))
                i = np.round(r).astype(int)
                i, keep = np.where(i < 0, 0, i), i >= 0
                cnt = np.bincount(i[keep], minlength=n)
                p = np.bincount(i[keep], v[keep], minlength=n) / np.maximum(cnt, 1)
                use = cnt >= MINLEN
                if use.sum() < 0.15 * n:
                    return 0.0, None
                z = gaussian_filter1d(np.where(use, p - np.median(p[use]), 0), 2)
                return float((z ** 2 * cnt)[use].sum()), (np.flatnonzero(use) * self.px, p[use], cnt[use])

            best = max((project(t)[0], t) for t in np.arange(90 * q + 10, 90 * q + 81, 2.0))[1]
            s, t = max((project(t)[0], t) for t in np.arange(best - 2, best + 2.1, 0.5))
            if s > 0:
                found.append((s, t) + project(t)[1])
        return sorted(found, key=lambda e: -e[0])[:2]

    def defocus(self, pic, full=False):
        """(defocus in nm, match 0..1). The match is the part of the brightness variation across the edges that the
        best computed edge explains."""
        left = np.zeros(len(self.dfs))
        total = 0.0
        for _, _, r, p, cnt in self.edges(pic):
            use = r > 1.5
            r, p, sw = r[use], p[use], np.sqrt(cnt[use] / cnt[use].mean())
            base, _ = np.linalg.qr(np.stack([np.ones_like(r), r - r.mean()], 1) * sw[:, None])   # level and slope: free
            y = p * sw
            y = y - base @ (base.T @ y)
            shifts = np.arange(0.2 * r.max(), r.max() + 0.5, 0.04)
            pos = (r[None] - shifts[:, None]).ravel()
            for i, b in enumerate(self.bank):
                m = np.interp(pos, self.x, b).reshape(len(shifts), -1) * sw
                m = m - (m @ base) @ base.T
                c = m @ y
                left[i] += np.max(np.where(c > 0, c * c / np.maximum((m * m).sum(1), 1e-9), 0))
            total += float(y @ y)
        if total == 0:
            return None, 0.0
        left /= total
        i = int(left.argmax())
        d = self.dfs[i]
        if 0 < i < len(left) - 1:                              # between two computed edges
            l, c, r = left[i - 1:i + 2]
            d += (self.dfs[1] - self.dfs[0]) * 0.5 * (l - r) / min(l - 2 * c + r, -1e-9)
        return (float(d), float(left[i]), left) if full else (float(d), float(left[i]))

    def curve(self, pic, df):
        """For drawing: distance across the clearest edge, its brightness, and the computed edge at defocus df."""
        _, _, r, p, cnt = self.edges(pic)[0]
        b = edge_profile(self.x, df, **EDGE)
        sw = np.sqrt(cnt)
        best = None
        for s in np.arange(0.2 * r.max(), r.max() + 0.5, 0.04):
            m = np.stack([np.ones_like(r), r, np.interp(r - s, self.x, b)], 1)
            c, *_ = np.linalg.lstsq(m * sw[:, None], p * sw, rcond=None)
            err = np.sum((sw * (m @ c - p)) ** 2)
            if c[2] > 0 and (best is None or err < best[0]):
                best = (err, s, m @ c)
        return r - best[1], p, best[2]


def picture_contrast(pic):
    """Spread of the brightness over its mean: the measure of a plain 'most contrast' focus search."""
    a = pic.astype(float).mean(2)
    a = cv2.GaussianBlur(a, (0, 0), 1.5)
    n = a.shape[0]
    a = np.vstack([a[:int(0.87 * n)]])
    return float(a.std() / a.mean())
