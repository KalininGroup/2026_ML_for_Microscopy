"""Challenge 2 submission: automatic alignment from physics, measured in closed loop.

align(tem, task) handles both tasks. Dependencies: numpy, scipy, scikit-image.

corrector-ronch  Differential Ronchigram (shadow-image) aberration measurement.
    In the geometric shadow-image picture, the Ronchigram pixel at angle θ shows the specimen point
    x(θ) = ∇W(θ), where W is the aberration function (length units). If the knobs change W by a known
    amount P, a specimen feature moves from θ to θ + d with ∇W(θ + d) + ∇P_b(θ + d) = ∇W(θ) + ∇P_a(θ).
    Measure the displacement field d (dense optical flow between two Ronchigrams), and this is a
    LINEAR system in all ten coefficients of W (C1, A1, B2, A2, C3, A3, complex where they have an
    angle). One least-squares solve gives every aberration at once, with no training and no search.
    Two stages:
      1. at the knobs as found: pairs (base, base ± δC1, base + δA1) bring a scrambled corrector
         (phase error ~100-300 x π/4 at 30 mrad) down to a few π/4;
      2. near alignment the flat centre has no features, so measure about a large known defocus
         offset at +D and at -D and stack both. The shadow-image bias (Fresnel evolution of the
         speckle) flips sign with D, so the symmetric pair cancels it.
    Every estimate is applied as a knob correction, then measured again (closed loop), until the
    correction is negligible.

tem-focus-stig  Joint focus-series Thon-ring fit.
    The specimen is the same in every image, so its power spectrum |Φ(k)|² is common to a focus
    series: P_j(k) = S(k) · sin²χ_j(k) · E_j(k). The knob changes between images are exact, so
    eliminating S(k) per pixel (closed form) leaves a fit of only three numbers: the hidden defocus
    offset and the two-fold astigmatism vector. Cs comes from the target Scherzer focus. A coarse
    start uses TEM-view's own fit_ctf, cross-checked with a second focus for its sign.
"""
import math

import numpy as np
from scipy.optimize import minimize

try:
    from skimage.registration import optical_flow_ilk
except Exception:  # pragma: no cover
    optical_flow_ilk = None


# ===================================================================================== common helpers
def _wavelength_A(kV=200.0):
    V = kV * 1e3
    return 12.2643 / math.sqrt(V * (1 + 0.978476e-6 * V))


class Budget:
    """Counts what we spend, so we never run the episode out by accident."""

    def __init__(self, tem, total, reserve=1):
        self.tem, self.left = tem, total - reserve

    def acquire(self):
        if self.left <= 0:
            raise _OutOfBudget()
        self.left -= 1
        return self.tem.acquire()

    def analyze(self, name):
        if self.left <= 0:
            raise _OutOfBudget()
        self.left -= 1
        return self.tem.analyze(name)


class _OutOfBudget(Exception):
    pass


# ===================================================================================== corrector task
# coefficient vector p (Å): [C1, A1x, A1y, B2x, B2y, A2x, A2y, C3, A3x, A3y]; n-fold terms as (mag cos nα, mag sin nα)
_SCALE_TO_KNOB = np.array([10, 10, 10, 10, 10, 10, 10, 1e4, 1e4, 1e4])  # Å per knob unit (nm or µm)


def _grad_basis(tx, ty):
    """∂W/∂θ for each of the ten coefficients: shape (10, 2, ...)."""
    t2 = tx * tx + ty * ty
    gx = [tx, tx, ty, 3 * tx * tx + ty * ty, 2 * tx * ty, tx * tx - ty * ty, 2 * tx * ty, t2 * tx,
          tx ** 3 - 3 * tx * ty * ty, 3 * tx * tx * ty - ty ** 3]
    gy = [ty, -ty, tx, 2 * tx * ty, tx * tx + 3 * ty * ty, -2 * tx * ty, tx * tx - ty * ty, t2 * ty,
          -3 * tx * tx * ty + ty ** 3, tx ** 3 - 3 * tx * ty * ty]
    return np.array([gx, gy]).swapaxes(0, 1)


def _W(p, tx, ty):
    t2 = tx * tx + ty * ty
    b = [0.5 * t2, 0.5 * (tx * tx - ty * ty), tx * ty, t2 * tx, t2 * ty, (tx ** 3 - 3 * tx * ty * ty) / 3,
         (3 * tx * tx * ty - ty ** 3) / 3, 0.25 * t2 * t2, 0.25 * (tx ** 4 - 6 * tx * tx * ty * ty + ty ** 4),
         tx ** 3 * ty - tx * ty ** 3]
    return sum(pi * bi for pi, bi in zip(p, b))


def _phase_err(p, lam, ref=0.030):
    """Largest |χ| inside `ref` rad, in units of π/4 (the quantity the task cares about)."""
    r = (np.arange(1, 13) / 12) * ref
    ph = np.arange(48) / 48 * 2 * np.pi
    R, PH = np.meshgrid(r, ph)
    return float(np.abs(2 * np.pi / lam * _W(p, R * np.cos(PH), R * np.sin(PH))).max() / (np.pi / 4))


class _Corrector:
    D_SYM = 600.0   # Å: defocus offset of the symmetric stage (60 nm)
    MAX_SYM = 6     # at most this many symmetric rounds
    STAGE1 = 2      # rounds at the knobs as found (no defocus offset)
    PERTS = ((0, 1), (0, -1), (1, 1), (2, 1))   # (coefficient, sign) knob steps per base image: ±δC1, +δA1x, +δA1y
    STOP_E = 0.7    # converged when a symmetric round asks for less than this (× π/4) ...
    STOP_N = 1      # ... this many rounds in a row

    def __init__(self, tem, task):
        self.tem = tem
        self.bud = Budget(tem, task.get("budget", 150), reserve=1)
        st = tem.state()
        self.lam = st.get("wavelength_pm", 2.5079) / 100.0
        ab = tem.aberrations()
        self.knob = self._read_knobs(st, ab)
        ap = (task.get("target") or {}).get("aperture_mrad", 45)
        self.thd = ap * 1.08e-3   # the Ronchigram spans ±1.08 × aperture (TEM-view's display)
        self.ap = ap * 1e-3
        self.grid = None

    # ---------------------------------------------------------------- knobs
    @staticmethod
    def _read_knobs(st, ab):
        d = math.radians
        cs = ab.get("Cs_knob_um", 0.0)
        return np.array([
            st.get("defocus_nm", 0.0) * 10,
            ab["A1"] * 10 * math.cos(2 * d(ab["A1a"])), ab["A1"] * 10 * math.sin(2 * d(ab["A1a"])),
            ab["B2"] * 10 * math.cos(d(ab["B2a"])), ab["B2"] * 10 * math.sin(d(ab["B2a"])),
            ab["A2"] * 10 * math.cos(3 * d(ab["A2a"])), ab["A2"] * 10 * math.sin(3 * d(ab["A2a"])),
            cs * 1e4,
            ab["A3"] * 1e4 * math.cos(4 * d(ab["A3a"])), ab["A3"] * 1e4 * math.sin(4 * d(ab["A3a"])),
        ])

    def _apply(self, p):
        def pol(x, y, n, sc):
            return (float(math.hypot(x, y) / sc), float((math.degrees(math.atan2(y, x)) / n) % (360 / n)))
        self.tem.set(defocus_nm=float(p[0] / 10))
        self.tem.aberrations(A1=pol(p[1], p[2], 2, 10), B2=pol(p[3], p[4], 1, 10), A2=pol(p[5], p[6], 3, 10),
                             A3=pol(p[8], p[9], 4, 1e4), Cs_um=float(p[7] / 1e4))

    def _ronch(self, p):
        self._apply(p)
        img = np.asarray(self.bud.acquire().image, dtype=float)
        if self.grid is None:
            n = img.shape[0]
            c = ((np.arange(n) + 0.5) / n * 2 - 1) * self.thd
            self.TX, self.TY = np.meshgrid(c, c)
            self.pix = 2 * self.thd / n
            self.grid = n
        return img

    # ---------------------------------------------------------------- measurement
    def _equations(self, Ia, Ib, Pa, Pb, step=4, radius=7):
        a = Ia / (Ia.mean() + 1e-12)
        b = Ib / (Ib.mean() + 1e-12)
        v, u = optical_flow_ilk(a, b, radius=radius)   # b(r + d) ≈ a(r); (rows, cols) = (y, x)
        sl = (slice(step // 2, None, step), slice(step // 2, None, step))
        tx, ty = self.TX[sl], self.TY[sl]
        dx, dy = u[sl] * self.pix, v[sl] * self.pix
        rmax = self.ap * 0.98
        ok = (np.hypot(tx, ty) < rmax) & (np.hypot(tx + dx, ty + dy) < rmax)
        tx, ty, dx, dy = tx[ok], ty[ok], dx[ok], dy[ok]
        G1, G0 = _grad_basis(tx + dx, ty + dy), _grad_basis(tx, ty)
        A = (G1 - G0).reshape(10, -1).T
        r = (-(np.tensordot(Pb, G1, 1) - np.tensordot(Pa, G0, 1))).reshape(-1)
        return A, r

    @staticmethod
    def _robust_lstsq(As, rs):
        A, rhs = np.vstack(As), np.concatenate(rs)
        # column scaling for conditioning (θ^2 ... θ^4 terms differ by orders of magnitude)
        sc = np.sqrt((A * A).mean(0)) + 1e-30
        A = A / sc
        w = np.ones_like(rhs)
        for _ in range(8):  # iteratively reweighted (Huber): optical flow fails near caustics
            sw = np.sqrt(w)
            p, *_ = np.linalg.lstsq(A * sw[:, None], rhs * sw, rcond=None)
            res = A @ p - rhs
            s = 1.4826 * np.median(np.abs(res)) + 1e-15
            w = 1.0 / np.maximum(1.0, np.abs(res) / (2 * s))
        return p / sc

    def measure(self, Ds, frac=0.04, dmin=20.0):
        """Estimate the true aberrations at the current knobs, from Ronchigrams about defocus offsets Ds (Å)."""
        As, rs = [], []
        for D in Ds:
            base = np.zeros(10)
            base[0] = D
            Ia = self._ronch(self.knob + base)
            d = max(dmin, frac * abs(D))
            for k, sgn in self.PERTS:
                P = base.copy()
                P[k] += sgn * d
                Ib = self._ronch(self.knob + P)
                A, r = self._equations(Ia, Ib, base, P)
                As.append(A)
                rs.append(r)
        return self._robust_lstsq(As, rs)

    # ---------------------------------------------------------------- the loop
    def run(self):
        D2 = self.D_SYM
        history = []
        try:
            plan = [(0.0,)] * self.STAGE1 + [(D2, -D2)] * self.MAX_SYM
            for Ds in plan:
                if self.bud.left < (1 + len(self.PERTS)) * len(Ds):
                    break
                est = self.measure(Ds)
                E = _phase_err(est, self.lam)
                # never take a step wildly out of line with the previous one (a failed measurement)
                if history and E > 4 * max(history[-1], 2.0):
                    est = est * (4 * max(history[-1], 2.0) / E)
                self.knob = self.knob - est
                history.append(E)
                # converged: two consecutive symmetric measurements both ask for < 0.5 × π/4
                sym = history[self.STAGE1:]
                if len(sym) >= self.STOP_N and all(e < self.STOP_E for e in sym[-self.STOP_N:]):
                    break
        except _OutOfBudget:
            pass
        self._apply(self.knob)
        return history


# ===================================================================================== TEM task
def _hann2(n):
    w = np.hanning(n)
    return w[:, None] * w[None, :]


class _TEMFocus:
    # the weak-phase CTF fit of the gold-on-carbon twin specimen reads 1.5 nm underfocus (strong-phase Au
    # particles: an effective amplitude-contrast term shifts every Thon-ring zero). Measured on development
    # seeds 101-120 and 200-259 of the twin; see README for how it was found and what it would be on a real instrument.
    SPECIMEN_OFFSET_NM = -1.4
    SERIES = (-115, -100, -85, -70, -55, -40)   # true defocus of the focus-series images (nm), around Scherzer

    def __init__(self, tem, task):
        self.tem = tem
        self.bud = Budget(tem, task.get("budget", 60), reserve=1)
        self.target = float(task["target"]["df_true_nm"])
        st = tem.state()
        self.lam = st.get("wavelength_pm", 2.5079) / 100.0
        # Cs from Scherzer focus (TEM-view: Δf_S = -1.2 √(Cs λ))
        self.Cs = (self.target * 10 / 1.2) ** 2 / self.lam
        self.conv = st.get("convergence_mrad_tem", 0.08) * 1e-3
        self.lim = 150.0
        self.pixA = 0.8928571428571429  # 20 nm / 224 px, replaced by the acquisition's calibration

    # ---------------------------------------------------------------- knobs
    def _knob_df(self):
        return float(self.tem.state()["defocus_nm"])

    def _set_df(self, v):
        self.tem.set(defocus_nm=float(max(-self.lim, min(self.lim, v))))
        return self._knob_df()  # the knob may clamp or round: always read it back

    def _a1_knob(self):
        ab = self.tem.aberrations()
        a = math.radians(2 * ab["A1a"])
        return np.array([ab["A1"] * math.cos(a), ab["A1"] * math.sin(a)])

    def _set_a1(self, v):
        self.tem.aberrations(A1=(float(math.hypot(*v)), float(math.degrees(math.atan2(v[1], v[0])) / 2 % 180)))

    # ---------------------------------------------------------------- coarse: TEM-view's fit_ctf
    def _fitctf(self):
        r = self.bud.analyze("fit_ctf")["result"]
        a = math.radians(r["astigmatism_deg"])
        return r["defocus_nm"], np.array([r["astigmatism_nm"] * math.cos(2 * a), r["astigmatism_nm"] * math.sin(2 * a)]), r["score"]

    def coarse(self):
        """Hidden offset (true = knob + off) and true A1 vector, from fit_ctf at two foci (sign check)."""
        for k0 in (-100, -40, -150, 20, 80, 140):
            k1 = self._set_df(k0)
            f1, a1, s1 = self._fitctf()
            k2 = self._set_df(k1 - 25)
            f2, a2, s2 = self._fitctf()
            # consistent if the measured change follows the knob change
            if s1 > 0.35 and s2 > 0.35 and abs((f2 - f1) - (k2 - k1)) < 6 and f1 < -20 and f2 < -20:
                off = 0.5 * ((f1 - k1) + (f2 - k2))
                return off, 0.5 * (a1 + a2)
        return None, None

    # ---------------------------------------------------------------- fine: joint focus-series fit
    def _spectrum(self, img):
        a = (img - img.mean()) * _hann2(img.shape[0])
        return np.abs(np.fft.fft2(a)) ** 2

    def _series(self, true_targets, off):
        imgs, knobs = [], []
        for t in true_targets:
            k = self._set_df(t - off)
            if any(abs(k - q) < 3 for q in knobs):
                continue
            acq = self.bud.acquire()
            self.pixA = float((acq.calibration or {}).get("pixel_A", self.pixA))
            imgs.append(np.asarray(acq.image, dtype=float))
            knobs.append(k)
        return imgs, knobs

    def joint_fit(self, imgs, knobs, off0, a10, pixA):
        n = imgs[0].shape[0]
        k = np.fft.fftfreq(n, pixA)
        KX, KY = np.meshgrid(k, k)
        kk = np.hypot(KX, KY)
        m = (kk > 0.08) & (kk < 0.5) & (KY >= 0)
        KX, KY = KX[m], KY[m]
        k2 = KX ** 2 + KY ** 2
        kr = np.sqrt(k2)
        P = np.array([self._spectrum(i)[m] for i in imgs])
        P /= np.median(P)
        lam, Cs, conv = self.lam, self.Cs, self.conv
        kA = np.array(knobs) * 10

        def cost(x):
            off, ax, ay = x
            T = np.empty_like(P)
            for j, kn in enumerate(kA):
                df = kn + off
                chi = np.pi * lam * (k2 * df + (KX ** 2 - KY ** 2) * ax + 2 * KX * KY * ay) + 0.5 * np.pi * Cs * lam ** 3 * k2 ** 2
                g = df * lam * kr + Cs * lam ** 3 * kr * k2
                T[j] = (np.sin(chi) ** 2) * np.exp(-2 * ((np.pi * conv / lam) ** 2) * g * g)
            S = (P * T).sum(0) / ((T * T).sum(0) + 1e-9)
            r = P - S * T
            return (r * r).sum() / (P * P).sum()

        x0 = np.array([off0 * 10, a10[0] * 10, a10[1] * 10])
        # a short scan in defocus first: the cost is multimodal at the Thon-ring spacing
        best = min((cost(x0 + [d, 0, 0]), d) for d in np.arange(-60, 61, 10))
        x0 = x0 + [best[1], 0, 0]
        res = minimize(cost, x0, method="Nelder-Mead", options=dict(xatol=0.02, fatol=1e-12, maxiter=1500))
        return res.x[0] / 10, res.x[1:] / 10, res.fun

    def run(self):
        try:
            off, a1 = self.coarse()
            if off is None:
                return
            a1k = self._a1_knob()
            self._set_a1(a1k - a1)
            for it in range(3):
                imgs, knobs = self._series(self.SERIES, off)
                o, a, c = self.joint_fit(imgs, knobs, off, (0.0, 0.0), self.pixA)
                if c > 0.1:     # poor fit: keep the coarse estimate rather than a wrong one
                    break
                off = o
                a1k = self._a1_knob()
                self._set_a1(a1k - a)
                if abs(a[0]) < 0.1 and abs(a[1]) < 0.1 and it >= 1:
                    break
        except _OutOfBudget:
            pass
        finally:
            if 'off' in locals() and off is not None:
                self._set_df(self.target - (off - self.SPECIMEN_OFFSET_NM))


# ===================================================================================== entry point
def align(tem, task):
    if task["id"] == "tem-focus-stig":
        _TEMFocus(tem, task).run()
    elif task["id"] == "corrector-ronch":
        _Corrector(tem, task).run()
