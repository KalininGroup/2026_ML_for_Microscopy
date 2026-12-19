"""Simple rivals, with the same settings (aperture, condenser, pixel) and the same centring as our program. Choose with METHOD=... for
option_a.py and evaluate.py.
fixed  no focusing at all: good settings, stigmators at zero, one image at the focus the session starts with.
sharp  what an operator does: change focus, then each stigmator, and keep the sharpest image; twice, the second time in finer steps.
short  the same search with fewer images and shorter exposures.
auto   the microscope's own automatic focus and stigmation (option A only; option B has none)."""
import time
import numpy as np
from scipy.ndimage import gaussian_filter
from solver import Solver, motion
RATE = {2.0: 3, 4.0: 3, 10.0: 0}                      # scan rate of the last image: the one our program ends with (0.42 us per pixel for 2 and 4 nm, 0.06 us for 10 nm)


def sharpness(im):
    """The weakest of four directional gradients (the measure of the twin's own autofocus): best at round focus, not at a line focus."""
    f = gaussian_filter(im, 1.0)
    return min(((f[:, 1:] - f[:, :-1]) ** 2).mean(), ((f[1:] - f[:-1]) ** 2).mean(), ((f[1:, 1:] - f[:-1, :-1]) ** 2).mean() / 2, ((f[1:, :-1] - f[:-1, 1:]) ** 2).mean() / 2)


class Fixed(Solver):
    z = 0.0

    def focus(self, z):
        self.z = z; self.tw.Set("AP_WD", self.wd0 + z * 1e-6)

    def final(self):
        self.trace = [(np.full(3, np.nan), np.full((3, 3), np.nan))]
        self.scan("2048 * 1536" if self.target == 10 else "1024 * 768", RATE[self.target], self.f["px"])
        return self.grab(self.tw)

    def run(self):
        return self.final()


class Sharp(Fixed):
    def best(self, apply, centre, half, n):
        """Parabola through the sharpest of n images between centre - half and centre + half; applies the result."""
        x = np.linspace(centre - half, centre + half, n); v = []
        for q in x: apply(q); v.append(sharpness(self.image()))
        k = int(np.clip(np.argmax(v), 1, n - 2)); a, b, c = v[k - 1:k + 2]
        d = a - 2 * b + c
        out = float(x[k] + (0.5 * (a - c) / d if d < 0 else 0) * (x[1] - x[0])); out = min(max(out, x[0]), x[-1]); apply(out)
        return out

    def image(self):
        return self.grab(self.tw).astype(float)

    def set_stig(self, i, v):
        self.stig[i] = v; self.tw.Set(("AP_STIG_X", "AP_STIG_Y")[i], float(v))

    def align(self, px):
        z, im = self.z, []
        for d in (-4.0, 4.0): self.focus(z + d); im.append(self.image())
        m = motion(im[1], im[0]) * px * 1e-3 / 8.0                # um of image movement per um of focus
        self.focus(z); self.centre_aperture(np.array([0, 0, 0, *m])); self.centre(z, px); self.scan("512 * 384", 2, px)

    def run(self):
        fine = {2.0: 1.5, 4.0: 3.0, 10.0: 6.0}[self.target]            # nm per pixel, best of two settings tried on cases 1-6
        self.scan("512 * 384", 2, 8.0)
        self.best(self.focus, 0.0, 14.0, 15)
        self.align(8.0)
        for half, n, px in ((8.0, 11, 8.0), (1.5, 7, fine), (0.6, 5, fine)):
            self.scan("512 * 384", 2, px)
            for i in (0, 1): self.best(lambda v: self.set_stig(i, v), self.stig[i], half, n)
            self.best(self.focus, self.z, half / 2, n)
        return self.final()


class Short(Sharp):
    """The same search with 39 images instead of 84 (plus 4 for the centring in both), each scanned twice as fast; the number of images and the scan rate were chosen on cases 1-10."""
    def run(self):
        fine = {2.0: 1.5, 4.0: 3.0, 10.0: 6.0}[self.target]
        self.scan("512 * 384", 1, 8.0)
        self.best(self.focus, 0.0, 14.0, 9)
        self.align(8.0)
        for half, n, px in ((8.0, 5, 8.0), (1.5, 5, fine)):
            self.scan("512 * 384", 1, px)
            for i in (0, 1): self.best(lambda v: self.set_stig(i, v), self.stig[i], half, n)
            self.best(self.focus, self.z, half / 2, n)
        return self.final()


class Auto(Sharp):
    def auto(self, px):
        self.scan("512 * 384", 2, px)
        if self.tw.Execute("CMD_FOCUS_STIG") != 0: raise RuntimeError("no automatic functions here (option B has none)")
        while self.tw.Get("DP_AUTO_FN_STATUS")[1] not in ("Idle", "Off"): time.sleep(0.02)
        self.stig = np.array([self.tw.Get(n)[1] for n in ("AP_STIG_X", "AP_STIG_Y")]); self.z = (self.tw.Get("AP_WD")[1] - self.wd0) * 1e6

    def run(self):
        self.auto(8.0); self.align(8.0); self.auto(3.0)
        return self.final()


METHODS = {"ours": Solver, "fixed": Fixed, "sharp": Sharp, "short": Short, "auto": Auto}
