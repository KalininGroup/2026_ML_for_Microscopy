"""Beam angle, stigmator and centring constants of solver.py, measured from images of practice cases only, as one would calibrate a microscope once.
No read-back of the beam (angle, Cs, probe size) and no truth: the twin handed to this script refuses them.

    python calibrate_images.py TASK FIRST LAST        twin on port 8300

alpha, STIG  five stigmator settings, each at three known focus steps. How fast the blur grows with the focus step gives the beam angle; how the
             astigmatism changes with the stigmator gives STIG. The focus step (AP_WD) is the only ruler.
KA           movement of the image with focus, for three aperture centrings (phase correlation)
KQ           movement of the image with the stigmator, for two stigmator centrings (phase correlation)
BLACK        grey level without signal: noise of image pairs against their mean grey, 16 patches, continued to zero noise"""
import os, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("KIT", HERE / "../../ext/MLM3_Challenges")).resolve()))
from mlm3.sem import Session, grab  # noqa: E402
import solver  # noqa: E402
from solver import FIELD, FINAL, Frame, fit, loss, motion  # noqa: E402


class Strict:
    """The twin without its truth and without the read-backs that a real SmartSEM does not have."""
    def __init__(self, twin): self._t = twin
    def __getattr__(self, n):
        if n.startswith("Twin"): raise PermissionError(n)
        return getattr(self._t, n)
    def Get(self, name, *a):
        if (name.startswith("AP_TWIN") and name != "AP_TWIN_CONDENSER") or name == "AP_PROBE_SIZE": raise PermissionError(name)
        return self._t.Get(name, *a)


def calibrate(task, seed, px=12.0, rate=2):
    tw = Strict(Session(task, seed).twin); kv = solver.TASKS[task][0]; wd = tw.Get("AP_WD")[1]
    path = "/tmp/s324cal_%s_%d.tif" % (task, os.getpid())
    put = lambda **k: [tw.Set("AP_" + n, float(v)) for n, v in k.items()]
    shot = lambda: grab(tw, path).astype(float)
    tw.Set("DP_APERTURE", 0); tw.Set("AP_TWIN_CONDENSER", FINAL[task]["cond"]); put(STIG_X=0, STIG_Y=0)
    tw.Set("DP_IMAGE_STORE", "512 * 384"); tw.Execute("CMD_SCANRATE%d" % rate); tw.Set("AP_MAG", FIELD / (512 * px * 1e-9))
    out = {}
    # beam angle and stigmator
    F = []
    for s in ((0, 0), (5, 0), (-5, 0), (0, 5), (0, -5)):
        put(STIG_X=s[0], STIG_Y=s[1])
        for dz in (-5.0, 0.0, 5.0):
            put(WD=wd + dz * 1e-6); f = Frame(shot(), px, dz, np.zeros(2), kv, None, group=(px, s), n_freq=3000); f.s = np.array(s, float); F.append(f)
    put(STIG_X=0, STIG_Y=0)
    def cost(v, soft):
        S = v[6:].reshape(2, 2)
        for f in F: f.alpha = v[0] * 1e-3; f.a = S @ f.s * 0.5
        return loss(np.array([*v[1:4], *(v[4:6] * 1e-3)]), F, soft)
    best = None
    for soft in (False, True):
        for a0 in (4.0, 7.0, 10.0):                                   # beam angle, mrad: three very different starts
            T = {}
            for s in {f.group for f in F}:
                g = [f for f in F if f.group == s]
                for f in g: f.alpha = a0 * 1e-3; f.a = np.zeros(2)
                T[s[1]] = fit(g, soft)[0]
            S = np.stack([(T[5, 0][1:3] - T[-5, 0][1:3]) / 5, (T[0, 5][1:3] - T[0, -5][1:3]) / 5], 1)    # 2 d(a) / d(stigmator) = line-focus separation per %
            t = np.mean(list(T.values()), 0)
            v = np.array([a0, *t[:3], *(t[3:] * 1e3), *S.ravel()])
            for _ in range(3):
                r = minimize(cost, v, args=(soft,), method="Nelder-Mead", options=dict(initial_simplex=v + np.vstack([np.zeros(10), np.diag([0.5, .3, .3, .3, 2, 2, .05, .05, .05, .05])]), maxiter=1500, xatol=1e-4, fatol=1e-2)); v = r.x
            if best is None or r.fun < best[0]: best = (r.fun, soft, v, a0)
    _, soft, v, a0 = best; out.update(alpha=v[0], stig=v[6:], soft=soft, start=a0, z=v[1], a=v[2:4])
    # aperture centring
    z = -v[1]; m = []
    for ax, ay in ((0, 0), (20, 0), (0, 20)):
        put(APERTURE_ALIGN_X=ax, APERTURE_ALIGN_Y=ay); im = []
        for d in (-4.0, 4.0): put(WD=wd + (z + d) * 1e-6); im.append(shot())
        m.append(motion(im[1], im[0]) * px * np.array([1, -1]) / 8.0)
    out["KA"] = np.stack([(m[1] - m[0]) / 20, (m[2] - m[0]) / 20], 1).ravel(); put(APERTURE_ALIGN_X=0, APERTURE_ALIGN_Y=0)
    # stigmator centring
    put(WD=wd + z * 1e-6); tw.Set("AP_MAG", FIELD / (512 * 6.0 * 1e-9)); m = []
    for c in (-10, 10):
        put(STIG_ALIGN_X=c, STIG_ALIGN_Y=c); im = []
        for e in (-2, 2): put(STIG_X=e, STIG_Y=e); im.append(shot())
        m.append(motion(im[1], im[0]) * 6.0 * np.array([1, -1]))
    out["KQ"] = (m[1] - m[0]) / 80; put(STIG_X=0, STIG_Y=0, STIG_ALIGN_X=0, STIG_ALIGN_Y=0)
    # black level
    tw.Execute("CMD_SCANRATE2"); a, b = shot(), shot(); H, W = a.shape; n = 48
    P = [(0.5 * (a[i:i + n, j:j + n] + b[i:i + n, j:j + n]).mean(), 0.5 * np.var(a[i:i + n, j:j + n] - b[i:i + n, j:j + n])) for i in range(0, H - n + 1, n) for j in range(0, W - n + 1, n)]
    x, y = np.array(P).T; k, c = np.polyfit(x, y, 1); out["black"] = -c / k; out["grey"] = (x.min(), x.max())
    return out


if __name__ == "__main__":
    task, R = sys.argv[1], []
    for seed in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
        if not 1 <= seed <= 60: sys.exit("practice cases 1-60 only")
        t0 = time.time(); r = calibrate(task, seed); R.append(r)
        print("CAL", task, seed, "alpha %.3f mrad, soft %s (start %g), stig" % (r["alpha"], r["soft"], r["start"]), np.round(r["stig"], 3), "KA", np.round(r["KA"], 3), "KQ", np.round(r["KQ"], 3),
              "black %.1f grey %.0f-%.0f" % (r["black"], *r["grey"]), "| z %.2f" % r["z"], np.round(r["a"], 2), "%.0f s" % (time.time() - t0), flush=True)
    for k in ("alpha", "stig", "KA", "KQ", "black"):
        q = np.array([r[k] for r in R]); print("MED", task, k, np.round(np.median(q, 0), 4).tolist(), "spread", np.round(np.std(q, 0), 4).tolist(), "n", len(R), flush=True)
