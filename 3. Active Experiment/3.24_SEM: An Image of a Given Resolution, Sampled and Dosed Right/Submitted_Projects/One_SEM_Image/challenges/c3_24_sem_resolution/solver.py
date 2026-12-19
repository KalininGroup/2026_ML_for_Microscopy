"""Challenge 3.24 (S1): one SEM image of gold on carbon with a given resolution, Nyquist sampling and enough dose.

Physics. A defocused, astigmatic probe is the image of the aperture: a ray at angle t lands at B t, with
B = [[z + a1, a2], [a2, z - a1]] (z defocus, a1 and a2 astigmatism). Its transfer function is an Airy jinc of 2 pi alpha |B q|.
The probe's edge can be sharp (a disc: jinc) or soft (a Gaussian of the same width): the images decide which.
A misaligned aperture also moves the image when the focus changes: two more unknowns, the shift per um of focus.
A few quick images of the SAME field at known focus steps share one unknown scene, so the differences between them fix z, a1, a2:
the scene is integrated out frequency by frequency (Gaussian, with the mean power spectrum of gold on carbon).
While it runs it uses images, positions of the controls (the starting focus and the like) and, with BEAM = "model", one number of the
instrument model: the beam angle AP_TWIN_ALPHA, the same for every case. With BEAM = "images" the angle measured from images is used instead.
Numbers fixed beforehand, all below: beam angle, stigmator and centring were measured from images of practice cases (calibrate_images.py).
The mean spectrum of the specimen, kappa and D0 were learned on practice cases WITH their truth, and the condenser was chosen with the kit's model of the column.
"""
import math
import os
import numpy as np
from scipy.optimize import minimize
from scipy.special import j1

# STIG, KQ, KA, ALPHA: measured from images of practice cases (calibrate_images.py; median and spread in calibration.txt)
STIG = np.array([[-0.554, -0.775], [0.804, -0.497]])               # line-focus separation, um per %
KQ = 1.5                                                           # nm of image motion per % of stigmator per % of centring error
KA = np.array([[-0.476, 0.293], [0.159, 0.286]])                   # nm of image motion per um of focus and per % of aperture error, y up
ALPHA = {"S1-a": 9.66e-3, "S1-b": 12.89e-3, "S1-c": 11.36e-3}              # beam angle, rad: how fast the blur grows with the focus step
BEAM = os.environ.get("BEAM", "model")                              # where the beam angle comes from: "images" (ALPHA above) or "model" (the instrument's own value)
FAR = float(os.environ.get("FAR", 0.3))                            # um: if the focus estimate moves by more, take one more pair of images (FAR=9: off)
D0 = 0.7                                                           # nm, probe at best focus: rounded by hand; 0.64 and 0.89 at 15 and 5 kV on practice cases
FIELD = 1003.4e-3                                                  # m, field width x magnification (the challenge's page)
SD = np.array([7.0, 2.0, 2.0, 0.004, 0.004])                       # prior of (z, a1, a2) in um and of the image shift in um per um of focus
TASKS = {"S1-a": (15, 2.0), "S1-b": (5, 4.0), "S1-c": (15, 10.0)}
# settings per task: condenser (chosen with the kit's model of the column) and pixel of the delivered image; kappa = gold / carbon contrast-to-noise per square root of the
# dwell time over (noise x dwell time) of the test images (median of the practice cases 1-60; the contrast is the one the scorer reports)
FINAL = {"S1-a": dict(cond=6.8, px=0.95, kappa=179), "S1-b": dict(cond=6.5, px=1.9, kappa=196), "S1-c": dict(cond=6.2, px=4.8, kappa=195)}
DWELL = [6.17202e-08, 1.12484e-07, 2.15573e-07, 4.15472e-07, 8.15123e-07, 1.61247e-06]      # s, scan rates 0-5 (published)
CNR_MIN = 5.3                                                      # 5 is asked
# mean power spectrum of the specimen (grey levels^2, nm^2) against spatial frequency (1/nm): measured on the
# simulator's noise-free images at the true focus, practice cases 1-16, option B; converted to grey levels
F_Q = np.array([4e-4, 1.2e-3, 2.4e-3, 5e-3, 1e-2, 1.7e-2, 2.6e-2, 3.8e-2, 7.5e-2, 0.14, 0.24])
F_P = {15: np.array([1.27e7, 8.27e6, 6.04e6, 5.41e6, 2.55e6, 1.02e6, 3.82e5, 1.59e5, 3.5e4, 6.36e3, 1.27e3]),
       5: np.array([1.98e7, 1.29e7, 8.12e6, 6.04e6, 2.39e6, 1.35e6, 6.24e5, 2.71e5, 6.66e4, 9.89e3, 1.77e3])}


def jinc(x):
    x = np.maximum(x, 1e-6)
    return 2 * j1(x) / x


class Frame:
    """One test image reduced to the Fourier coefficients the fit uses."""
    def __init__(self, img, px, dz, stig, kv, alpha, group, n_freq=5000):
        y = img; H, W = y.shape                                       # grey levels
        w = np.outer(np.hanning(H), np.hanning(W)); w /= math.sqrt((w ** 2).mean())
        F = np.fft.rfft2((y - y.mean()) * w) / math.sqrt(H * W)
        qy, qx = np.meshgrid(np.fft.fftfreq(H, px), np.fft.rfftfreq(W, px), indexing="ij")
        q = np.hypot(qx, qy)
        rng = np.random.default_rng(0)                                # the same frequencies for all frames of a group
        ok = np.flatnonzero((q.ravel() > 3 / (W * px)) & (q.ravel() < 0.4 / px) & (qx.ravel() > 0))
        p = 1 / q.ravel()[ok]
        self.idx = np.sort(rng.choice(ok, n_freq, replace=False, p=p / p.sum()))
        self.y, self.qx, self.qy = F.ravel()[self.idx], qx.ravel()[self.idx], qy.ravel()[self.idx]
        self.noise = float((np.abs(F[(q > 0.42 / px) & (qx > 0)]) ** 2).mean())      # shot noise, read where the specimen gives nothing
        self.P = np.exp(np.interp(np.log(np.hypot(self.qx, self.qy)), np.log(F_Q), np.log(F_P[kv]))) / px ** 2
        self.dz, self.a, self.alpha, self.group = dz, STIG @ stig * 0.5, alpha, group

    def few(self, n):
        """A light copy with only the n lowest frequencies, for the search."""
        f = object.__new__(Frame); f.__dict__.update(self.__dict__)
        k = np.argsort(np.hypot(self.qx, self.qy))[:n * 4:4]
        f.y, f.qx, f.qy, f.P = self.y[k], self.qx[k], self.qy[k], self.P[k]
        return f

    def transfer(self, t, soft):
        z, a1, a2 = t[0] + self.dz, t[1] + self.a[0], t[2] + self.a[1]
        bx, by = (z + a1) * self.qx + a2 * self.qy, a2 * self.qx + (z - a1) * self.qy
        u = np.pi * self.alpha * 1e3 * np.hypot(bx, by)
        h = np.exp(-u * u / 2) if soft else jinc(2 * u)
        return h if len(t) == 3 else h * np.exp(-2e3j * np.pi * self.dz * (self.qx * t[3] + self.qy * t[4]))


def loss(t, frames, soft, centre=np.zeros(5), sd=SD):
    """Negative log posterior. The Hann window leaves about one independent coefficient in two: weight 0.5."""
    out = 0.5 * float(np.sum(((np.asarray(t) - centre[:len(t)]) / sd[:len(t)]) ** 2))
    for g in {f.group for f in frames}:
        s2 = hh = hy = 0.0; c = 0.0
        for f in (f for f in frames if f.group == g):
            h = f.transfer(t, soft)
            hh = hh + np.abs(h) ** 2 / f.noise; hy = hy + np.conj(h) * f.y / f.noise; P = f.P
        out += 0.5 * float(np.sum(np.log1p(P * hh) - np.abs(hy) ** 2 * P / (1 + P * hh)))
    return out


def fit(frames, soft, start=None, sd=SD):
    """Best (z, a1, a2, shift) and its covariance and loss. z counts from the best focus, so the spherical aberration is not
    needed. With a start, the prior is centred there with width sd."""
    prior = (np.zeros(5), SD) if start is None else (np.asarray(start), sd)
    L = lambda x: loss(x, frames, soft, *prior)
    if start is None:                                                 # search: focus, size and direction of the astigmatism; low frequencies only
        low = [f.few(250) for f in frames]
        G = [(z, a * math.cos(u), a * math.sin(u)) for z in np.arange(-16, 16.01, 0.8) for a, n in ((0, 1), (0.8, 6), (1.8, 10), (3, 14), (4.5, 18))
             for u in np.arange(n) * 2 * np.pi / n]
        c = sorted((loss(g, low, soft, *prior), g) for g in G)
        starts = []
        for _, g in c[:60]:
            if len(starts) < 4 and all(np.abs(np.subtract(g, h[:3])).max() > 0.9 for h in starts): starts.append((*g, 0.0, 0.0))
    else:
        starts = [tuple(start)]
    step = np.diag([0.3, 0.3, 0.3, 0.002, 0.002])
    run = lambda f, x, n, s: minimize(f, x, method="Nelder-Mead", options=dict(initial_simplex=np.array(x) + np.vstack([np.zeros(5), s]), xatol=1e-4, fatol=1e-2, maxiter=n))
    if len(starts) > 1:
        mid = [f.few(1000) for f in frames]
        starts = [min((run(lambda x: loss(x, mid, soft, *prior), x, 150, step) for x in starts), key=lambda q: q.fun).x]
    best = run(L, starts[0], 400, step / 2)
    t, e = best.x, np.array([0.02, 0.02, 0.02, 2e-4, 2e-4])
    I = np.diag(e)
    H = np.array([[(L(t + I[i] + I[j]) - L(t + I[i] - I[j]) - L(t - I[i] + I[j]) + L(t - I[i] - I[j])) / (4 * e[i] * e[j]) for j in range(5)] for i in range(5)])
    D = np.diag(np.array([1, 1, 1, 1e-3, 1e-3]))
    w, V = np.linalg.eigh(D @ (H + H.T) @ D / 2)
    return t, D @ (V / np.maximum(w, 1e-2)) @ V.T @ D, best.fun


_r = np.random.default_rng(1)
_rho, _phi = np.sqrt(_r.uniform(0, 1, 1500)), _r.uniform(0, 2 * np.pi, 1500)
RAYS = np.stack([_rho * np.cos(_phi), _rho * np.sin(_phi)])


def d50(t, alpha, d0=D0):
    """Diameter (nm) holding half the current, from rays; t in um from the best focus, alpha in rad, d0 what is left at best focus."""
    th = RAYS * alpha
    x = (t[0] + t[1]) * th[0] + t[2] * th[1]
    y = t[2] * th[0] + (t[0] - t[1]) * th[1]
    return math.hypot(2e3 * float(np.median(np.hypot(x, y))), d0)


def motion(a, b, band=0.12):
    """Movement (px, x right and y down, sub-pixel) of image a against image b: peak of the phase correlation."""
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F = np.fft.fft2((a - a.mean()) * w) * np.conj(np.fft.fft2((b - b.mean()) * w))
    q2 = np.add.outer(np.fft.fftfreq(a.shape[0]) ** 2, np.fft.fftfreq(a.shape[1]) ** 2)
    c = np.fft.ifft2(F / (np.abs(F) + 1e-9) * np.exp(-q2 / band ** 2)).real
    k = np.unravel_index(c.argmax(), c.shape); out = []
    for ax in (1, 0):
        n = c.shape[ax]; l, m, h = (c[tuple((k[i] + (d if i == ax else 0)) % c.shape[i] for i in (0, 1))] for d in (-1, 0, 1))
        out.append((k[ax] + n // 2) % n - n // 2 + 0.5 * (l - h) / (l - 2 * m + h))
    return np.array(out)


class Solver:
    def __init__(self, twin, task, grab, verbose=False, steps=("aperture", "neutral", "centre", "coma")):
        self.tw, self.grab, self.verbose = twin, grab, verbose
        self.kv, self.target = TASKS[task]
        self.f, self.frames, self.rate, self.stig = FINAL[task], [], [], np.zeros(2)
        self.steps = steps
        if "aperture" in steps and int(twin.Get("DP_APERTURE")[1]) != 0:             # the settings above are for the 20 um aperture
            twin.Set("DP_APERTURE", 0)
        if "neutral" in steps:                                                       # a session may start with the stigmators of the last user
            for n in ("AP_STIG_X", "AP_STIG_Y"):
                if abs(twin.Get(n)[1]) > 1e-6: twin.Set(n, 0.0)
        twin.Set("AP_TWIN_CONDENSER", self.f["cond"])
        self.alpha = ALPHA[task]
        if BEAM == "model":                                                          # an instrument without this read-back keeps the angle measured from images
            code, a = twin.Get("AP_TWIN_ALPHA")
            if code == 0 and a: self.alpha = float(a)
        self.wd0 = twin.Get("AP_WD")[1]

    def scan(self, store, rate, px):
        self.tw.Set("DP_IMAGE_STORE", store); self.tw.Execute("CMD_SCANRATE%d" % rate)
        self.tw.Set("AP_MAG", FIELD / (int(store.split("*")[0]) * px * 1e-9))

    def shot(self, dz, px, rate):
        self.tw.Set("AP_WD", self.wd0 + dz * 1e-6)
        self.scan("512 * 384", rate, px)
        f = Frame(self.grab(self.tw).astype(float), px, dz, self.stig.copy(), self.kv, self.alpha, (px,))
        self.frames.append(f); self.rate.append(1 / f.noise / DWELL[rate])

    def correct(self, t):
        """Stigmator and focus for the estimate t; returns the focus step (um)."""
        s = np.clip(-np.linalg.solve(STIG, 2 * t[1:3]), -15, 15)
        for n, v, o in zip(("AP_STIG_X", "AP_STIG_Y"), s, self.stig):
            if abs(v - o) > 0.02:
                self.tw.Set(n, float(v))
        self.stig = s
        return float(-t[0])

    def centre(self, z, px=6.0, d=2.0):
        """Centre the stigmators: an off-centre stigmator also deflects the beam, so the image moves when it changes. Two images with both
        stigmators d % below and above their value give the motion; AP_STIG_ALIGN cancels it. Skipped if the instrument has no such control.
        With the step "check" the pair is taken again afterwards and what is left is cancelled too: it costs time and helps only if KQ is wrong."""
        code, _ = self.tw.Get("AP_STIG_ALIGN_X")
        if code != 0: return
        self.tw.Set("AP_WD", self.wd0 + z * 1e-6); self.scan("512 * 384", 1, px)
        for _ in range(2 if "check" in self.steps else 1):
            im = []
            for e in (-d, d):
                for n, v in zip(("AP_STIG_X", "AP_STIG_Y"), self.stig + e): self.tw.Set(n, float(v))
                im.append(self.grab(self.tw).astype(float))
            m = motion(im[1], im[0]) * px * np.array([1, -1])                        # nm, y up
            for n, v in zip(("AP_STIG_ALIGN_X", "AP_STIG_ALIGN_Y"), m / (2 * d * KQ)): self.tw.Set(n, float(self.tw.Get(n)[1] - v))
        for n, v in zip(("AP_STIG_X", "AP_STIG_Y"), self.stig): self.tw.Set(n, float(v))

    def centre_aperture(self, t):
        """An off-centre aperture moves the image with focus (measured by the fit) and adds coma. AP_APERTURE_ALIGN cancels both."""
        if self.tw.Get("AP_APERTURE_ALIGN_X")[0] != 0: return t
        off = np.linalg.solve(KA, 1e3 * np.array([t[3], -t[4]]))
        for n, v in zip(("AP_APERTURE_ALIGN_X", "AP_APERTURE_ALIGN_Y"), off): self.tw.Set(n, float(self.tw.Get(n)[1] - v))
        return np.array([*t[:3], 0.0, 0.0])

    def scan_rate(self):
        """The shortest dwell time with enough dose: the noise of the test images (grey levels^2, falls as 1 / dwell time) tells the dose per second."""
        cnr = [self.f["kappa"] * math.sqrt(np.median(self.rate) * d) for d in DWELL]
        k = next((k for k, c in enumerate(cnr) if c >= CNR_MIN), len(DWELL) - 1)
        return k if self.target == 10 else max(k, int(os.environ.get("MIN_RATE", 3)))     # 3: a margin of dose for the 2 and 4 nm tasks; MIN_RATE=0 switches it off

    def p_pass(self, C):
        e = np.random.default_rng(2).multivariate_normal(np.zeros(3), C[:3, :3] + 0.04 ** 2 * np.eye(3), 400)   # 0.04 um: model error
        return np.mean([d50(x, self.alpha) <= 0.92 * self.target for x in e])

    def run(self):
        for dz in (-4.0, 0.0, 4.0):
            self.shot(dz, 12.0, 1)
        (t, C, _), self.soft = min(((fit(self.frames, q), q) for q in (False, True)), key=lambda r: r[0][2])
        self.trace = [(t[:3], C[:3, :3])]
        px, step = {2.0: (3.0, 0.9), 4.0: (4.0, 0.9), 10.0: (6.0, 1.2)}[self.target]
        sd = np.array([0.6, 1.5, 1.5, 0.002, 0.002])                                # the first estimate is coarse: far from focus the blur hides astigmatism
        far = True
        for k in range(3):
            z, self.frames = self.correct(t), self.frames if k else []
            if k == 0 and "coma" in self.steps: t = self.centre_aperture(t)
            if k == 0 and "centre" in self.steps: self.centre(z)
            for d in (-step, step) if far else (-step / 2, step / 2):
                self.shot(z + d, px, 2)
            t0 = t
            (t, C, _), self.soft = min(((fit(self.frames, q, t0, sd), q) for q in (False, True)), key=lambda r: r[0][2])
            self.trace.append((t[:3], C[:3, :3]))
            p = self.p_pass(C)
            if self.verbose: print("  estimate", np.round(t, 3), "sd", np.round(np.sqrt(np.diag(C)), 3), "P(pass) %.3f" % p)
            # after a large move both images may lie on the same side of the focus: not to be trusted, whatever p says
            far = abs(t[0] - t0[0]) > FAR
            if not far and p > 0.995 and (np.abs(t - t0) < 2.2 * sd).all(): break
        z = self.correct(t)
        self.tw.Set("AP_WD", self.wd0 + z * 1e-6)
        self.scan("2048 * 1536" if self.target == 10 else "1024 * 768", self.scan_rate(), self.f["px"])
        return self.grab(self.tw)
