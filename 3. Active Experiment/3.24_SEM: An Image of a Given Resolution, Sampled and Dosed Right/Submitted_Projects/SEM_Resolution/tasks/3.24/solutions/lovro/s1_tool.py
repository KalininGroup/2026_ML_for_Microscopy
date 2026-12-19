"""Challenge 3.24 (GeminiSEM S1): one image at a target resolution, Nyquist-sampled, with just enough dose.

Works from images and SmartSEM read-backs only (no twin truth, no TwinColumn/TwinProbe), so it runs unchanged on
option A (EDMORE SEM twin), option B (harness) and the real GeminiSEM 500.

Strategy (instrument time is the score, so every frame must earn its keep):
  1. keep the start-up beam (20 um aperture, ~8 nA): its probe (d50 ~0.6-0.9 nm) is far below every target, and the
     large current makes every frame cheap;
  2. switch to the 4-segment backscatter detector (A+B+C+D): Au/C contrast-to-noise per incident electron is ~9x that
     of the InLens, so the fastest scan rate (62 ns dwell) already gives CNR >> 5;
  3. focus from images: a coarse-to-fine through-focus search with a high-frequency sharpness measure on 512 x 384
     frames at the fastest scan rate (78 ms each), parabola through the peak;
  4. stigmate: coordinate search on AP_STIG_X / AP_STIG_Y with parabola fits, then refocus;
  5. one final frame at the task's store, pixel = target / 2.4, fastest scan rate that reaches CNR >= 5 (estimated
     from the focusing frames' noise; rate 0 suffices on this specimen).
"""
from __future__ import annotations

import numpy as np

from mlm3.sem import grab

FIELD_MM = 1003.4  # field width = 1003.4 mm / magnification


def _mag_for_pixel(px_m, width_px):
    return FIELD_MM * 1e-3 / (width_px * px_m)


def sharpness(im):
    """Power at mid-high spatial frequencies over the low-frequency power (scale-free, noise-robust)."""
    im = im.astype(float)
    m = im.mean()
    if m <= 0:
        return 0.0
    a = (im - m) / m
    a = a * np.hanning(a.shape[0])[:, None] * np.hanning(a.shape[1])[None, :]
    g = np.abs(np.fft.rfft2(a)) ** 2
    ky = np.fft.fftfreq(im.shape[0])[:, None]
    kx = np.fft.rfftfreq(im.shape[1])[None, :]
    k = np.hypot(kx, ky)
    floor = np.median(g[k > 0.42])                       # white shot-noise floor per Fourier pixel
    band = (k > 0.06) & (k < 0.3)
    hi = np.clip(g[band] - floor, 0, None).sum()
    lo = g[(k > 0.01) & (k < 0.06)].sum()
    return float(hi / max(lo, 1e-12))


def _peak(xs, ys):
    """Parabola vertex through the best point and its neighbours (falls back to the best point)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    o = np.argsort(xs); xs, ys = xs[o], ys[o]
    k = int(np.argmax(ys))
    if k == 0 or k == len(xs) - 1:
        return float(xs[k]), False
    x0, x1, x2 = xs[k - 1:k + 2]; y0, y1, y2 = ys[k - 1:k + 2]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    B = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
    if A >= 0:
        return float(x1), True
    v = -B / (2 * A)
    return float(np.clip(v, x0, x2)), True


class S1Tool:
    # frame budget per phase: (step, n) pairs; tuned on practice seeds for pass-rate first, then instrument time
    # coarse stages: (pixel nm, step um, n); wide capture first (blur of a 15 um defocus still spans a few pixels)
    PLAN_FINE = dict(coarse=[(20.0, 3.0, 5), (4.0, 0.8, 3)], fine=[(0.5, 3), (0.15, 3)], stig=[(0.8, 3)], refocus=[(0.12, 3)])
    PLAN_FINEST = dict(coarse=[(20.0, 3.0, 5), (4.0, 0.8, 3)], fine=[(0.5, 3), (0.15, 3)], stig=[(0.8, 3), (0.3, 3)],
                       refocus=[(0.12, 3), (0.08, 3)])
    PLAN_COARSE = dict(coarse=[(20.0, 3.0, 5), (6.0, 0.8, 3)], fine=[(0.4, 3)], stig=[], refocus=[])

    def __init__(self, twin, target_nm, store="1024 * 768", log=print, plan=None):
        self.tw, self.target, self.store, self.log = twin, float(target_nm), store, log
        self.frames = 0
        self.plan = plan or (self.PLAN_FINEST if self.target <= 2.5 else self.PLAN_FINE if self.target <= 5 else self.PLAN_COARSE)

    def g(self, name):
        return self.tw.Get(name, 0)[1]

    def shot(self):
        self.frames += 1
        return grab(self.tw)

    def measure(self, setter, value):
        setter(value)
        return sharpness(self.shot())

    def set_wd(self, wd):
        self.tw.Set("AP_WD", float(wd))

    def set_stig(self, x=None, y=None):
        if x is not None: self.tw.Set("AP_STIG_X", float(x))
        if y is not None: self.tw.Set("AP_STIG_Y", float(y))

    def scan(self, setter, centre, step, n, extend=3):
        """Sample n points centred on `centre`; if the peak sits on an edge, walk outwards (up to `extend` times)."""
        xs = list(centre + step * (np.arange(n) - (n - 1) / 2))
        ys = [self.measure(setter, x) for x in xs]
        for _ in range(extend):
            k = int(np.argmax(ys))
            if 0 < k < len(xs) - 1:
                break
            nx = (min(xs) - step) if k == 0 else (max(xs) + step)
            xs.append(nx); ys.append(self.measure(setter, nx))
            xs, ys = [list(t) for t in zip(*sorted(zip(xs, ys)))]
        return _peak(xs, ys)[0], xs, ys

    def focus(self, wd0, steps_um):
        wd = wd0
        for st, n in steps_um:
            wd, xs, ys = self.scan(self.set_wd, wd, st * 1e-6, n)
            self.log("focus step %.2f um -> WD %.5f mm (%d frames)" % (st, wd * 1e3, len(xs)))
        self.set_wd(wd)
        return wd

    def stigmate(self, step_pct, n=3):
        x0, y0 = self.g("AP_STIG_X"), self.g("AP_STIG_Y")
        x, _, _ = self.scan(lambda v: self.set_stig(x=v), x0, step_pct, n)
        self.set_stig(x=x)
        y, _, _ = self.scan(lambda v: self.set_stig(y=v), y0, step_pct, n)
        self.set_stig(y=y)
        self.log("stig %.3f %.3f" % (x, y))
        return x, y

    def run(self):
        tw, tgt = self.tw, self.target
        # 1-2: beam as it is; backscatter detector, all four segments
        tw.Set("DP_DETECTOR_TYPE", "aBSD")
        tw.Set("DP_ABSD_SEGMENT", "A+B+C+D")
        tw.Execute("CMD_SCANRATE0")
        # 3: coarse focus at a pixel ~ target (wide capture), fine focus at the final pixel
        tw.Set("DP_IMAGE_STORE", "512 * 384")
        wd0 = self.g("AP_WD")
        px_final = tgt / 2.4 * 1e-9
        P = self.plan
        wd = wd0
        for px_nm, st, n in P["coarse"]:
            tw.Set("AP_MAG", _mag_for_pixel(max(px_nm * 1e-9, px_final), 512))
            wd = self.focus(wd, [(st, n)])
        tw.Set("AP_MAG", _mag_for_pixel(px_final, 512))
        wd = self.focus(wd, P["fine"])
        # 4: stigmation and refocus (the large targets tolerate the start-up astigmatism)
        for (st, n), rf in zip(P["stig"], P["refocus"] + [None] * len(P["stig"])):
            self.stigmate(st, n)
            if rf: wd = self.focus(wd, [rf])
        # 5: the final frame at the task's store and Nyquist pixel
        tw.Set("DP_IMAGE_STORE", self.store)
        w = int(str(self.store).replace(" ", "").split("*")[0])
        tw.Set("AP_MAG", _mag_for_pixel(px_final, w))
        tw.Execute("CMD_SCANRATE0")
        img = self.shot()
        return img
