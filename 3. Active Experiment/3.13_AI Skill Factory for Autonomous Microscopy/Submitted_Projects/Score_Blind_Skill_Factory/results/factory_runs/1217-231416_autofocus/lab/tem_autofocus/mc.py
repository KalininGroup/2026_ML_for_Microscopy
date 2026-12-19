"""Monte-Carlo of the estimator logic with a noise model taken from the measured scans (no twin needed).
Noise: sigma 0.15 px for |e|>=1000 nm, 0.5 px for 700-1000, near focus (|e|<700) 1.5 px with heavy tails;
alternating drift bias +-0.3 px; lens backlash 5 nm; slope 26.1 px/um with 2 % pair-to-run variation of nothing."""
import sys, importlib.util
import numpy as np

path = sys.argv[1]
spec = importlib.util.spec_from_file_location("sk", path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rng = np.random.default_rng(0)
K = -26.1e-3      # px / nm (row); col component 0.1 of it
errs, nimg, fails = [], [], 0


class Rig:
    def __init__(self, z_true0):
        self.d = z_true0
        self.n = 0
        self.flip = 1

    def pair(self, z):
        self.n += 2
        e = (z * 1e9) + self.d0_off          # true defocus (nm) at this setting
        a = abs(e)
        if a >= 1000: sig = 0.15
        elif a >= 700: sig = 0.5
        else: sig = 1.5
        noise = rng.standard_t(4) * sig / 1.4 if a < 700 else rng.normal(0, sig)
        drift = 0.3 * self.flip; self.flip = -self.flip
        row = K * e + noise + drift
        col = 0.1 * K * e + rng.normal(0, 0.1)
        return np.array([row, col])


for trial in range(3000):
    e0 = rng.uniform(500, 3000) * rng.choice([-1, 1])
    z_a = 0.0
    rig = Rig(e0)
    rig.d0_off = e0 + rng.normal(0, 2)       # true defocus = setting*1e9 + off
    try:
        z = mod._tilt_focus(rig, z_a)
    except Exception as ex:
        z = None
    if z is None:
        fails += 1
        continue
    final_true = z * 1e9 + rig.d0_off + rng.normal(0, 4)    # backlash
    errs.append(abs(final_true)); nimg.append(rig.n)
errs = np.array(errs)
print("trials 3000  None: %d   median |err| %.1f nm  95%% %.1f  99%% %.1f  max %.1f   P(>50) %.4f   images mean %.2f  (6:%d 8:%d 10+:%d)"
      % (fails, np.median(errs), np.percentile(errs, 95), np.percentile(errs, 99), errs.max(), (errs > 50).mean(),
         np.mean(nimg), sum(n == 6 for n in nimg), sum(n == 8 for n in nimg), sum(n >= 10 for n in nimg)))
