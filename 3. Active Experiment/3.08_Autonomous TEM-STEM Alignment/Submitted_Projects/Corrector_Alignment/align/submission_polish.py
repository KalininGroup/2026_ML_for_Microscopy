# built by align/build_submission.py
from scipy.linalg import sqrtm
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from skimage.registration import phase_cross_correlation
import math
import numpy as np
import numpy as np, torch, torch.nn.functional as Fn

# aberrations from two Ronchigrams that differ by a known defocus step.
# geometric optics: detector angle th sees specimen point x = grad W(th). after the defocus step
# (W -> W + d*t2/2) the same specimen point shows up at th2:  grad W(th) = grad W(th2) + d*th2.
# W is linear in the coefficients, so the matched points give a linear least-squares problem.

NAMES = ["C1", "A1x", "A1y", "B2x", "B2y", "A2x", "A2y", "C3", "A3x", "A3y"]
W = 256


def grad(tx, ty):
    # d/dthx and d/dthy of each basis function, shape (2, n, 10). coefficients in Angstrom
    t2 = tx**2 + ty**2
    gx = [tx, tx, ty, 3 * tx**2 + ty**2, 2 * tx * ty, tx**2 - ty**2, 2 * tx * ty, t2 * tx,
          tx**3 - 3 * tx * ty**2, 3 * tx**2 * ty - ty**3]
    gy = [ty, -ty, tx, 2 * tx * ty, tx**2 + 3 * ty**2, -2 * tx * ty, tx**2 - ty**2, t2 * ty,
          ty**3 - 3 * tx**2 * ty, tx**3 - 3 * tx * ty**2]
    return np.stack([np.stack(gx, -1), np.stack(gy, -1)])


def to_vec(ab):
    # knob-unit dict (magnitude, angle) -> cartesian coefficients in Angstrom
    d = np.pi / 180
    return np.array([ab["C1"] * 10,
                     ab["A1"] * 10 * np.cos(2 * ab["A1a"] * d), ab["A1"] * 10 * np.sin(2 * ab["A1a"] * d),
                     ab["B2"] * 10 * np.cos(ab["B2a"] * d), ab["B2"] * 10 * np.sin(ab["B2a"] * d),
                     ab["A2"] * 10 * np.cos(3 * ab["A2a"] * d), ab["A2"] * 10 * np.sin(3 * ab["A2a"] * d),
                     ab["C3"] * 1e4,
                     ab["A3"] * 1e4 * np.cos(4 * ab["A3a"] * d), ab["A3"] * 1e4 * np.sin(4 * ab["A3a"] * d)])


def to_ab(c):
    p = lambda x, y, n: (float(np.hypot(x, y)), float(np.degrees(np.arctan2(y, x)) / n % (360 / n)))
    A1, A1a = p(c[1], c[2], 2)
    B2, B2a = p(c[3], c[4], 1)
    A2, A2a = p(c[5], c[6], 3)
    A3, A3a = p(c[8], c[9], 4)
    return {"C1": c[0] / 10, "A1": A1 / 10, "A1a": A1a, "B2": B2 / 10, "B2a": B2a, "A2": A2 / 10, "A2a": A2a,
            "C3": c[7] / 1e4, "A3": A3 / 1e4, "A3a": A3a}


def pix2th(i, ap_mrad=45):
    return ((i + 0.5) / W * 2 - 1) * ap_mrad * 1.08e-3


def match(im1, im2, ap_mrad=45, step=12, half=16, rmax=0.85, up=10):
    # local shifts on a grid. returns th1 (n,2) and th2 (n,2) in rad, plus a quality weight
    px = 2 * ap_mrad * 1.08e-3 / W
    out = []
    for j in range(half, W - half, step):
        for i in range(half, W - half, step):
            tx, ty = pix2th(i, ap_mrad), pix2th(j, ap_mrad)
            if np.hypot(tx, ty) > rmax * ap_mrad * 1e-3:
                continue
            a = im1[j - half:j + half, i - half:i + half]
            b = im2[j - half:j + half, i - half:i + half]
            if a.std() < 1e-6 or b.std() < 1e-6:
                continue
            sh, err, _ = phase_cross_correlation(a, b, upsample_factor=up, normalization=None)
            # sh is how far to move b to line it up with a: the feature at (i,j) in im1 sits at (i,j)-sh in im2
            out.append((tx, ty, tx - sh[1] * px, ty - sh[0] * px, 1 - err))
    o = np.array(out)
    return o[:, :2], o[:, 2:4], o[:, 4]


def fit(th1, th2, d, w=None, sign=1):
    # (grad W(th1) - grad W(th2)) c = d * th2, both components stacked. d in Angstrom
    G = grad(th1[:, 0], th1[:, 1]) - grad(th2[:, 0], th2[:, 1])
    A = np.concatenate([G[0], G[1]])
    b = sign * d * np.concatenate([th2[:, 0], th2[:, 1]])
    if w is not None:
        ww = np.concatenate([w, w])
        A, b = A * ww[:, None], b * ww
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return c


def fit_robust(th1, th2, d, w=None, k=2.0, iters=8):
    # same least squares, reweighted (Huber) so badly matched patches stop pulling the fit
    G = grad(th1[:, 0], th1[:, 1]) - grad(th2[:, 0], th2[:, 1])
    A = np.concatenate([G[0], G[1]])
    b = d * np.concatenate([th2[:, 0], th2[:, 1]])
    n = len(th1)
    w0 = np.ones(n) if w is None else np.clip(w, 0, None)
    u = np.ones(n)
    for _ in range(iters):
        ww = np.sqrt(np.concatenate([w0 * u, w0 * u]))
        c, *_ = np.linalg.lstsq(A * ww[:, None], b * ww, rcond=None)
        r = A @ c - b
        rp = np.hypot(r[:n], r[n:])
        s = 1.4826 * np.median(rp) + 1e-12
        u = np.minimum(1, k * s / (rp + 1e-12))
    return c, u


# final polish: Powell on C1, A1 (x, y) and C3 against the flatness of the Ronchigram center.
# metric from the dry run: mean squared gradient inside a disc over the squared mean intensity

W = 256
TOL = np.array([7.0, 7.0, 7.0, 15000.0])   # Angstrom: one pi/4 at 30 mrad for C1, A1, C3
IDX = [0, 1, 2, 7]                         # C1, A1x, A1y, C3 in the coefficient vector


def metric(im, r_mrad=30, ap_mrad=45):
    t = ((np.arange(W) + 0.5) / W * 2 - 1) * ap_mrad * 1.08
    tx, ty = np.meshgrid(t, t)
    m = np.hypot(tx, ty) < r_mrad
    gy, gx = np.gradient(im.astype(float))
    return float((gx[m]**2 + gy[m]**2).mean() / im[m].mean()**2)


def polish(image_at, knob, budget, r_mrad=30):
    # image_at(knob) -> Ronchigram at those knob coefficients (Angstrom vector). each call costs one image
    n = [0]
    def f(u):
        if n[0] >= budget:
            return 1e9
        n[0] += 1
        k = knob.copy()
        k[IDX] += u * TOL
        return metric(image_at(k), r_mrad)
    res = minimize(f, np.zeros(4), method="Powell", options={"maxfev": budget, "xtol": 0.05, "ftol": 1e-4})
    k = knob.copy()
    k[IDX] += res.x * TOL
    return k, n[0]


def staged(image_at, knob, budget, stages=((15, [0, 1, 2], 0.4), (30, [0, 7], 0.3), (30, [0, 1, 2, 7], 0.3))):
    # (disc radius in mrad, which coefficients, share of the budget). low orders first on a small disc
    tol = dict(zip(IDX, TOL))
    used = 0
    for r, idx, share in stages:
        b = min(int(budget * share), budget - used)
        if b <= 0:
            break
        sc = np.array([tol[i] for i in idx])
        n = [0]
        def f(u):
            if n[0] >= b:
                return 1e9
            n[0] += 1
            k = knob.copy()
            k[idx] += u * sc
            return metric(image_at(k), r)
        res = minimize(f, np.zeros(len(idx)), method="Powell", options={"maxfev": b, "xtol": 0.05, "ftol": 1e-4})
        # keep the best point seen; Powell's x is the best it accepted
        knob = knob.copy()
        knob[idx] += res.x * sc
        used += n[0]
    return knob, used


# fine stage after Sawada et al. 2008: local magnification from the autocorrelation of Ronchigram segments.
# geometric optics: detector angle th sees specimen point x = grad W(th), so near th the shadow image is the
# specimen stretched by the Hessian H(th) of W. for a specimen with isotropic correlation length s the
# segment autocorrelation peak is exp(-r^T H H r / 2s^2). fit Q = H H / s^2 per segment, take the square root,
# and H/s is linear in the coefficients. the unknown s cancels with two images at known defoci +D and -D.

PX = 2 * 45 * 1.08e-3 / W   # rad per detector pixel


def hess(tx, ty):
    # second derivatives of each basis function (same order as measure.NAMES): (3, n, 10) for xx, xy, yy
    hxx = [1 + 0 * tx, 1 + 0 * tx, 0 * tx, 6 * tx, 2 * ty, 2 * tx, 2 * ty, 3 * tx**2 + ty**2,
           3 * tx**2 - 3 * ty**2, 6 * tx * ty]
    hxy = [0 * tx, 0 * tx, 1 + 0 * tx, 2 * ty, 2 * tx, -2 * ty, 2 * tx, 2 * tx * ty,
           -6 * tx * ty, 3 * tx**2 - 3 * ty**2]
    hyy = [1 + 0 * tx, -1 + 0 * tx, 0 * tx, 2 * tx, 6 * ty, -2 * tx, -2 * ty, tx**2 + 3 * ty**2,
           3 * ty**2 - 3 * tx**2, -6 * tx * ty]
    return np.stack([np.stack(hxx, -1), np.stack(hxy, -1), np.stack(hyy, -1)])


def seg_Q(a, rfit=4):
    # autocorrelation of one segment, quadratic fit to log of the peak (r=0 left out, it carries the noise)
    a = a - a.mean()
    n = a.shape[0]
    win = np.outer(np.hanning(n), np.hanning(n))
    F = np.fft.fft2(a * win)
    ac = np.fft.fftshift(np.fft.ifft2(np.abs(F)**2).real)
    c = n // 2
    y, x = np.mgrid[-rfit:rfit + 1, -rfit:rfit + 1]
    m = (x**2 + y**2 <= rfit**2) & ((x != 0) | (y != 0))
    v = ac[c + y[m], c + x[m]] / ac[c, c]
    ok = v > 0.05
    if ok.sum() < 8:
        return None
    xx, yy = x[m][ok], y[m][ok]
    A = np.stack([np.ones(ok.sum()), -0.5 * xx**2, -xx * yy, -0.5 * yy**2], 1)
    p, *_ = np.linalg.lstsq(A, np.log(v[ok]), rcond=None)
    Q = np.array([[p[1], p[2]], [p[2], p[3]]])
    if np.linalg.eigvalsh(Q).min() <= 0:
        return None
    return Q


def local_H(im, half=24, step=12, rmax=0.85, ap_mrad=45):
    # H/s in rad^-1 (scaled by 1/s) at segment centers. returns th (n,2) and G (n,3) = xx, xy, yy
    th, G = [], []
    for j in range(half, W - half, step):
        for i in range(half, W - half, step):
            tx, ty = pix2th(i, ap_mrad), pix2th(j, ap_mrad)
            if np.hypot(tx, ty) > rmax * ap_mrad * 1e-3:
                continue
            Q = seg_Q(im[j - half:j + half, i - half:i + half].astype(float))
            if Q is None:
                continue
            h = sqrtm(Q).real / PX
            th.append((tx, ty))
            G.append((h[0, 0], h[0, 1], h[1, 1]))
    return np.array(th), np.array(G)


def fit_pair(imp, imm, D, terms=None, half=24, step=12):
    # imp at C1 + D, imm at C1 - D (D in Angstrom). returns the coefficient vector (Angstrom) of what's left
    # with D taken out, and the per-segment residuals. at -D the Hessian is negative definite: flip the sign.
    terms = list(range(10)) if terms is None else terms
    t1, G1 = local_H(imp, half, step)
    t2, G2 = local_H(imm, half, step)
    G2 = -G2
    H1 = hess(t1[:, 0], t1[:, 1])[:, :, terms]
    H2 = hess(t2[:, 0], t2[:, 1])[:, :, terms]
    # unknowns: b = c/s for the terms, and u = 1/s. model G = H b + u D on the diagonal
    def rows(H, G, sgn):
        n = len(G)
        A = np.concatenate([H[0], H[1], H[2]])
        dcol = np.concatenate([np.ones(n), np.zeros(n), np.ones(n)]) * sgn * D
        return np.concatenate([A, dcol[:, None]], 1), np.concatenate([G[:, 0], G[:, 1], G[:, 2]])
    A1, b1 = rows(H1, G1, 1)
    A2, b2 = rows(H2, G2, -1)
    A = np.concatenate([A1, A2])
    b = np.concatenate([b1, b2])
    # Huber reweighting like measure.fit_robust
    u = np.ones(len(b))
    for _ in range(6):
        p, *_ = np.linalg.lstsq(A * u[:, None], b * u, rcond=None)
        r = np.abs(A @ p - b)
        sc = 1.4826 * np.median(r) + 1e-12
        u = np.sqrt(np.minimum(1, 2 * sc / (r + 1e-12)))
    c = np.zeros(10)
    c[terms] = p[:-1] / p[-1]
    return c, 1 / p[-1]


"""Thon-ring fit of TEM images: defocus and two-fold astigmatism from the power spectrum.

The fit is joint over a defocus series. Each image i is taken at a known knob offset d_i, so its true
defocus is df0 + d_i with one shared df0 and one shared astigmatism. The rings of every image constrain the
same three numbers, which is what lets a 224 px image pin defocus well below a nanometer.
"""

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


"""TEM focus and stigmation from our own Thon-ring fit (thon.py), no analyze() call.

Cs comes from the published Scherzer target (Δf_S = -1.2 sqrt(Cs λ)), λ from state(). Images are taken at the
end of the knob furthest from focus, and the fit treats the read-back knob values as exact offsets.
"""



# The defocus knob stops at ±150 nm (a set beyond it is clamped). With df0 the true defocus at knob 0,
# the series goes to whichever end of the knob puts |df0 + knob| furthest from focus: always 150 nm or
# more, where a 224 px frame still shows 6+ rings. Underfocus alone reached only -90 nm when df0 was
# +60 nm (seed 107, 6 rings fewer) and the fit lost the basin: 0 against 94 for the baseline.
KNOBS = (150.0, 130.0, 110.0, 90.0)


def _vec(mag, deg):
    return mag * math.cos(math.radians(2 * deg)), mag * math.sin(math.radians(2 * deg))


def _series(tem, lam, cs, knobs):
    s = Series(lam, cs)
    for kn in knobs:
        tem.set(defocus_nm=kn)
        a = tem.acquire()
        s.add(np.asarray(a.image, float), a.calibration["pixel_A"], tem.state()["defocus_nm"] * 10.0)
    return s


def tem_thon(tem, task):
    """Aligns, and gives back the final fit cost (negative mean ring correlation; about -0.4 when good)."""
    dfT = task["target"]["df_true_nm"]
    lam = tem.state()["wavelength_pm"] / 100.0
    cs = (dfT * 10 / 1.2) ** 2 / lam
    # Published range: true defocus at knob 0 lies within dfT ± 140 nm.
    lo, hi = (dfT - 160) * 10, (dfT + 160) * 10

    # Round 1: one frame at each end of the knob, wide search for df0 (true defocus at knob 0) and A1.
    s = _series(tem, lam, cs, (-150.0, 150.0))
    df0, ax, ay, w, _ = s.fit(lo, hi, astig_max=700.0)
    # Correct astigmatism, then a full series around deep underfocus with round A1.
    kx, ky = _vec(tem.state()["aberrations"]["A1"], tem.state()["aberrations"]["A1a"])
    for _ in range(2):
        nx, ny = kx - ax / 10, ky - ay / 10
        tem.aberrations(A1=(math.hypot(nx, ny), math.degrees(math.atan2(ny, nx)) / 2 % 180))
        kx, ky = nx, ny
        end = 1.0 if df0 > 0 else -1.0
        s = _series(tem, lam, cs, [end * k for k in KNOBS])
        df0, ax, ay, w, c = s.fit(x0=np.array([df0, 0.0, 0.0, w]))
    nx, ny = kx - ax / 10, ky - ay / 10
    tem.aberrations(A1=(math.hypot(nx, ny), math.degrees(math.atan2(ny, nx)) / 2 % 180))
    tem.set(defocus_nm=dfT - df0 / 10)
    return c


"""Baseline for Challenge 2: TEM-view's public example (tools/temview-py/examples/auto_focus_stig.py) as a
submission. TEM focus and stigmation only; the corrector is left as found. Beat it."""

GOOD_FIT = 0.4


def _measure(tem):
    r = tem.analyze("fit_ctf")["result"]
    ok = r["score"] >= GOOD_FIT and abs(r["defocus_nm"]) > 25
    return r["defocus_nm"], r["astigmatism_nm"], r["astigmatism_deg"], ok


def _signed(tem, step=20):
    df1, a, ang, ok = _measure(tem)
    knob = tem.state()["defocus_nm"]
    tem.set(defocus_nm=knob + step)
    df2, _, _, ok2 = _measure(tem)
    tem.set(defocus_nm=knob)
    if ok2 and abs((df2 - df1) + step) < abs((df2 - df1) - step):
        df1 = -df1
    return df1, a, ang, ok


def _stig(tem, a_nm, a_deg, cap=60):
    a_nm = min(a_nm, cap)
    k = tem.state()["aberrations"]
    kx, ky = k["A1"] * math.cos(math.radians(2 * k["A1a"])), k["A1"] * math.sin(math.radians(2 * k["A1a"]))
    mx, my = a_nm * math.cos(math.radians(2 * a_deg)), a_nm * math.sin(math.radians(2 * a_deg))
    nx, ny = kx - mx, ky - my
    tem.aberrations(A1=(math.hypot(nx, ny), math.degrees(math.atan2(ny, nx)) / 2 % 180))


def _move(tem, target, measured):
    tem.set(defocus_nm=tem.state()["defocus_nm"] + (target - measured))


def tem_focus(tem, task):
    if task["id"] != "tem-focus-stig":
        return
    target = task["target"]["df_true_nm"]
    start = tem.state()["defocus_nm"]
    for off in (0, -60, 60, -120, 120):
        tem.set(defocus_nm=start + off)
        df, a, ang, ok = _signed(tem)
        if ok:
            break
    else:
        return
    _move(tem, -80, df)
    last = None
    for _ in range(4):
        df, a, ang, ok = _measure(tem)
        if ok:
            last = df
            if a > 0.3:
                _stig(tem, a, ang)
    if last is not None:
        _move(tem, target, last)
    df, a, ang, ok = _signed(tem)
    if ok:
        _move(tem, target, df)


# Joint specimen + aberration polish after the corrector (exp48/exp49). The entry's pair fits treat the specimen as
# noise, so its texture biases them and the result stalls near E ~2 (score ~96). Here one film phase map and the ten
# column coefficients are fit together to a +-40..120 nm defocus series by gradient descent through the Ronchigram
# forward model (the twin's: 200 kV, 45 mrad, 512 grid, bilinear 256 detector). The film starts flat every episode
# and is learned from that episode's images only.
# Measured: random films in our simulator, from the entry's own estimate, median E 1.84 -> 0.27 (12/12); stock twin
# seeds 1001-1100, all 100 vs the entry's mean 96.0. Ten extra images.

_LAM, _N, _W, _AP = 0.025079, 512, 256, 45e-3
_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_G = {}


def _grid():
    if not _G:
        dx = _LAM / (2 * max(0.065, _AP * 1.25))
        f = np.fft.fftfreq(_N, dx)
        kx, ky = np.meshgrid(f, f)
        A = np.clip((_AP / _LAM - np.hypot(kx, ky)) * _N * dx + 0.5, 0, 1)
        t = ((np.arange(_W) + 0.5) / _W * 2 - 1) * _AP * 1.08
        tx, ty = np.meshgrid(t, t)
        fx, fy = tx / _LAM * _N * dx, ty / _LAM * _N * dx
        x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ax, ay = fx - x0, fy - y0
        T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=_DEV)
        _G.update(A=T(A), tx=T(kx * _LAM, torch.float64), ty=T(ky * _LAM, torch.float64), mask=T(np.hypot(tx, ty) <= _AP),
                  idx=[T((y % _N) * _N + (x % _N), torch.int64) for x, y in ((x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1))],
                  wts=[T((1 - ax) * (1 - ay)), T(ax * (1 - ay)), T((1 - ax) * ay), T(ax * ay)])
    return _G


def _forward(g, c, obj, d_nm):
    # Ronchigram at defocus offset d_nm for cartesian coefficients c (A, measure.to_vec order)
    tx, ty = g["tx"], g["ty"]
    t2 = tx**2 + ty**2; th = torch.sqrt(t2); ph = torch.atan2(ty, tx)
    v = (0.5 * t2 * (c[0] + d_nm * 10 + c[1] * torch.cos(2 * ph) + c[2] * torch.sin(2 * ph))
         + th * t2 / 3 * (c[5] * torch.cos(3 * ph) + c[6] * torch.sin(3 * ph) + 3 * (c[3] * torch.cos(ph) + c[4] * torch.sin(ph)))
         + 0.25 * t2**2 * (c[7] + c[8] * torch.cos(4 * ph) + c[9] * torch.sin(4 * ph)))
    ch = 2 * np.pi / _LAM * v
    P = g["A"] * torch.polar(torch.ones_like(ch), -ch).to(torch.complex64)
    I = torch.fft.fft2(torch.fft.ifft2(P) * obj).abs().square().reshape(-1)
    return (sum(w * I[i] for i, w in zip(g["idx"], g["wts"])) * g["mask"]).reshape(_W, _W)


def joint_polish(image_at, knob, ds=(40, 60, 80, 100, 120), steps=300):
    # returns the column residual left with knob set; subtract it from knob. coefficients move in units of pi/4 at
    # 30 mrad each, so one learning rate fits all ten; the film settles for 30 steps before they move. A gain is fit
    # because the instrument's intensity scale is not the model's.
    g = _grid()
    data = [(s * d, torch.as_tensor(image_at(knob, s * d), dtype=torch.float32, device=_DEV)) for d in ds for s in (1, -1)]
    TU = torch.tensor([7, 7, 7, 116, 116, 348, 348, 15500, 15500, 15500], dtype=torch.float64, device=_DEV)
    u = torch.zeros(10, dtype=torch.float64, device=_DEV, requires_grad=True)
    lo = torch.zeros((1, 1, _N // 2, _N // 2), device=_DEV, requires_grad=True)
    lg = torch.zeros((), device=_DEV, requires_grad=True)
    scale = float(np.mean([y.mean().item() for _, y in data]))
    opt_c = torch.optim.Adam([u], lr=0.05); opt_o = torch.optim.Adam([lo, lg], lr=0.02)
    for it in range(steps):
        opt_c.zero_grad(); opt_o.zero_grad(); c = u * TU
        obj = torch.polar(torch.ones((_N, _N), device=_DEV), Fn.interpolate(lo, scale_factor=2, mode="bilinear", align_corners=False)[0, 0])
        loss = 0
        for d, y in data:
            I = _forward(g, c, obj, d).clamp_min(0)
            I = I / I.mean().detach() * scale * torch.exp(lg)
            loss = loss + ((I + 1e-6).sqrt() - y.clamp_min(0).sqrt()).square().mean()
        loss.backward()
        if it >= 30: opt_c.step()
        opt_o.step()
    return (u * TU).detach().cpu().numpy()


# align(tem, task) for challenge 3.8. corrector: two-image fit at a known defocus offset, 4 rounds,
# then Sawada rounds (segment autocorrelation at
# +-D, median over 5 defoci per round, 2 rounds: 28 images of the 150 allowed). TEM task: our Thon-ring series fit (tem_thon.py), with the
# organizers' baseline as the fallback when the final ring fit is weak.
D, DNM = 60, 5
# Sawada defoci. Was 40-130 step 10 at 60 images. On random films (exp46, 16 draws) 5 defoci and 2 rounds give
# median E 2.10 and 12/16 aligned against 2.45 and 11/16, with half the images; more rounds only wander at the
# film-texture bias floor (5 defoci: 2.35 at 40 images, 2.48 at 60). Twin held-out seeds 101-120: 96.2 vs 91.8,
# partly the twin's one fixed film (exp45), which is why the choice rests on random films.
DS = range(40, 121, 20)
IMAGES = 30


def set_knob(tem, k, dc=0):
    ab = to_ab(k)
    tem.set(defocus_nm=float(ab["C1"] + dc))
    tem.aberrations(A1=(ab["A1"], ab["A1a"]), B2=(ab["B2"], ab["B2a"]), A2=(ab["A2"], ab["A2a"]),
                    A3=(ab["A3"], ab["A3a"]), Cs_um=float(ab["C3"]))


def corrector(tem, budget):
    def image_at(k, dc=0):
        set_knob(tem, k, dc)
        return np.asarray(tem.acquire().image, dtype=float)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = match(image_at(knob, D), image_at(knob, D + DNM), half=24, up=50)
        c, u = fit_robust(t1, t2, DNM * 10, w)
        c[0] -= D * 10
        knob = knob - c
    used = 8
    while used + 2 * len(DS) <= budget - 1:
        cs = [fit_pair(image_at(knob, d), image_at(knob, -d), d * 10)[0] for d in DS]
        used += 2 * len(DS)
        knob = knob - np.median(cs, 0)
    knob = knob - joint_polish(image_at, knob)
    set_knob(tem, knob)


def align(tem, task):
    if task["id"] == "corrector-ronch":
        corrector(tem, min(task["budget"], IMAGES))
    else:
        # A good fit correlates about 0.4 with the rings; the wrong-basin fits seen in exp23 sat near 0.1.
        if tem_thon(tem, task) > -0.25:
            tem_focus(tem, task)
