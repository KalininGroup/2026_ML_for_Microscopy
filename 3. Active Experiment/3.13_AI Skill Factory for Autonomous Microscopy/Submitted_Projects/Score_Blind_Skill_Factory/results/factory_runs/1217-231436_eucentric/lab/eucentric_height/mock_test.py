"""Offline logic test of try1/skill.py against a toy microscope (no twin). Tests sign handling, scale, convergence."""
import importlib.util, math, sys, time
import numpy as np
from types import SimpleNamespace as NS

spec = importlib.util.spec_from_file_location("sk", "results/factory_runs/1217-231436_eucentric/round1/eucentric_height/try1/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)


class Mock:
    def __init__(self, err0_um, kappa=1.0, sign=1.0, axis=0, seed=0, noise=1.0, bg=1377.0, density="real"):
        self.rng = np.random.default_rng(seed)
        self.z_eu = err0_um * -1e-6          # err = z - z_eu  -> err0 at z=0
        self.z_eu = -err0_um * 1e-6
        self.pos = NS(x=0.0, y=0.0, z=0.0, a=0.0)
        self.kappa, self.sign, self.axis, self.noise, self.bg = kappa, sign, axis, noise, bg
        self.intensity_v = 0.457
        self.mag = NS(nominal=98000.0)
        npart = 1600 if density == "real" else 400
        self.pp = self.rng.uniform(-4, 4, (npart, 2))       # um, sample coords
        self.pa = self.rng.uniform(0.15, 0.4, npart) * self.rng.choice([-1, 1], npart)
        mags = [NS(nominal=v) for v in (8300.0, 14000.0, 28500.0, 98000.0)]
        outer = self

        class Mg:
            available_values = mags
            @property
            def value(s): return outer.mag
            @value.setter
            def value(s, v): outer.mag = v
        class Op:
            magnification = Mg()
            @property
            def intensity(s): return outer.intensity_v
            @intensity.setter
            def intensity(s, v): outer.intensity_v = v
        class St:
            @property
            def position(s): return outer.pos
            def absolute_move(s, p):
                for k in ("x", "y", "z", "a"):
                    v = getattr(p, k, None)
                    if v is not None:
                        if k == "a":
                            v = v * (0.994 if v > 0 else 1.0)
                        setattr(outer.pos, k, v)
        class Ac:
            def acquire_camera_image(s, cam, n, t):
                return outer.image(n, t)
        self.optics = Op(); self.specimen = NS(stage=St()); self.acquisition = Ac()
        self.n_images = 0

    def image(self, n, t):
        self.n_images += 1
        px_nm = 4.18 * 28500 / self.mag.nominal
        if abs(self.intensity_v - 0.457) < 0.08:             # crossover: small bright spot
            yy, xx = np.mgrid[:n, :n]
            im = 1e5 * np.exp(-((yy - 250) ** 2 + (xx - 200) ** 2) / (2 * 30 ** 2)) + 20
            data = self.rng.poisson(im).astype(float)
        else:
            err_um = (self.pos.z - self.z_eu) * 1e6
            sh_um = self.kappa * self.sign * err_um * math.sin(self.pos.a)
            f = 1377.0 * (28500 / self.mag.nominal) ** 0 * self.bg / 1377.0
            yy, xx = np.mgrid[:n, :n]
            img = np.full((n, n), f)
            for (py, pxx), a in zip(self.pp, self.pa):
                cy = (py + (sh_um if self.axis == 0 else 0)) * 1000 / px_nm + n / 2
                cx = (pxx + (sh_um if self.axis == 1 else 0)) * 1000 / px_nm + n / 2
                if -14 < cy < n + 14 and -14 < cx < n + 14:
                    y0, y1 = int(max(cy - 15, 0)), int(min(cy + 16, n)); x0, x1 = int(max(cx - 15, 0)), int(min(cx + 16, n))
                    Y, X = np.mgrid[y0:y1, x0:x1]
                    r2 = (Y - cy) ** 2 + (X - cx) ** 2
                    img[y0:y1, x0:x1] += f * a * (np.exp(-r2 / (2 * 3.0 ** 2)) - 0.5 * np.exp(-r2 / (2 * 6.0 ** 2)))
            data = self.rng.poisson(np.clip(img, 0, None) * self.noise).astype(float) / self.noise
        return NS(data=data, metadata=NS(binary_result=NS(pixel_size=NS(x=px_nm * 1e-9))))


def run_case(err0, **kw):
    mk = Mock(err0, **kw)
    t0 = time.time()
    log = sk.run(mk)
    final_err = (mk.pos.z - mk.z_eu) * 1e6
    return final_err, mk.n_images, time.time() - t0, log


if __name__ == "__main__":
    cases = []
    for err0 in (-44.4, -36.9, 19.5, 5.0, 2.0, -0.3, 60.0):
        cases.append((err0, dict(kappa=1.0, sign=1.0, axis=0)))
    cases += [(-30.0, dict(kappa=0.6, sign=-1.0, axis=1)), (25.0, dict(kappa=1.8, sign=-1.0, axis=0)),
              (12.0, dict(kappa=1.0, sign=-1.0, axis=0, noise=0.3)), (-12.0, dict(kappa=1.0, sign=1.0, axis=1, noise=0.3, seed=3))]
    for err0, kw in cases:
        fe, ni, dt, log = run_case(err0, **kw)
        steps = [("cal" if s.get("cal") else "fine%d" % s["fine"], round(s["alpha"], 2), round(s["dz_um"], 3)) for s in log["steps"]]
        print("err0 %6.1f %-60s -> final err %7.3f  images %2d  %.1fs  ok=%s err=%s  %s" % (
            err0, kw, fe, ni, dt, log.get("ok"), log.get("error"), steps))
