"""Calibrates the tip-sample force on distance curves and predicts the curves left out. Three models of growing detail, to see which addition the data support:
  first    5 numbers: stiffness, attraction, viscosity, amplitude scale, distance where contact begins; every phase shifted so that the free lever reads 90 degrees
  detuned  the same 5 numbers, but the phase is left as recorded: a free lever that reads 97 degrees is driven above its resonance
  loss     2 more numbers: an energy lost at every touch, and how close the tip must come for that
python fit_curves.py alscn|grating first|detuned|loss [seeds] [processes]      adds its result to curves_fit.json"""
import fcntl, json, pathlib, sys
from multiprocessing import Pool
import numpy as np
from scipy.optimize import differential_evolution
from data import CAL_CURVES, CAL_GRATING_CURVES, LEVER_CURVES, LEVER_GRATING, TEST_CURVES, TEST_GRATING_CURVES, curves, grating_curves
from twin import Loop, Sample, Twin

HERE = pathlib.Path(__file__).parent; R = 10.             # the tip radius is not measured: only H R and E sqrt(R) can be found, so R = 10 nm is a convention
BOUNDS = [(-1, 2.3), (-2.5, .5), (-1, 4), (.6, 1.1), (.2, 2), (-2, 2), (.2, 2.6)]
grid = lambda x, step: round(round(float(x) / step) * step, 2)                                              # distances on a grid, so that the force tables are reused


def sample(p):
    """p: log10 E, log10 H, log10 eta, scale (true nm per recorded nm of amplitude), gap (nm) [, log10 loss, reach (nm)]"""
    return Sample(10 ** p[0], R, 10 ** p[1], 10 ** p[2], grid(p[4], .1 if len(p) == 5 else .2), **(dict(loss=10 ** p[5], reach=grid(p[6], .4)) if len(p) > 5 else {}))


def load(which, shifted):
    """Curves as dicts z, A, phase, A0, free. shifted: the free phase is set to 90."""
    if which == "grating": C, cal, test, lever = grating_curves(), CAL_GRATING_CURVES, TEST_GRATING_CURVES, LEVER_GRATING
    else: C, cal, test, lever = [dict(c["approach"], A0=c["A0"], free=c["free"]) for c in curves()], CAL_CURVES, TEST_CURVES, LEVER_CURVES
    C = [dict(c, **{k: np.asarray(c[k])[np.argsort(c["z"])][::1 if which == "grating" else 4] for k in ("z", "A", "phase")}) for c in C]
    return [dict(c, free=90.) if shifted else dict(c, phase=c["phase"] + c["free"] - 90) for c in C], cal, test, lever


def detuning(free, lever): return np.tan(np.radians(free - 90)) * lever.f0 / 2 / lever.Q                    # Hz above resonance for a free phase


def simulate(p, c, lever, points=300):
    """z, amplitude in recorded nm, phase."""
    a = c["A0"] * p[3]; q = Twin(lever, sample(p), Loop(f_piezo=1e4), dt=2e-6).approach(a, start=max(a + 8, 1.05 * a + 5) + 4, stop=0., speed=1500. if a < 30 else 3000., points=points, detune=detuning(c["free"], lever), thermal=False)
    return q["z"], q["amplitude"] / p[3], q["phase"]


def compare(c, sim, coarse=.5):
    """One shift along z per curve (the zero of the measured distance is arbitrary), found on the amplitude only. Errors where the tip feels the surface: share of A0, degrees."""
    o = np.argsort(sim[0]); z, a, p = (q[o] for q in sim); u = c["A"] < .98 * c["A0"]; e = lambda s: np.abs(np.interp(c["z"] + s, z, a) - c["A"])[u].mean()
    s = min(np.arange(-10, 40, coarse), key=e); s = min(np.arange(s - coarse, s + coarse + .01, .1), key=e); return e(s) / c["A0"], np.abs(np.interp(c["z"] + s, z, p) - c["phase"])[u].mean(), s


def half(c, A, phase):
    """Regime: phase where the amplitude is between 40 and 60 % of the free one."""
    u = (A > .4 * c["A0"]) & (A < .6 * c["A0"]); return float(np.median(phase[u])) if u.any() else np.nan


def nearest(C, cal, i):
    """The calibration curve with the nearest free amplitude, stretched to this one."""
    c = C[min(cal, key=lambda j: (abs(C[j]["A0"] - C[i]["A0"]), j))]; q = C[i]["A0"] / c["A0"]; return c["z"] * q, c["A"] * q, c["phase"]


def fit(a):
    which, model, seed = a; C, cal, test, lever = load(which, model == "first"); B = BOUNDS[:5] if model != "loss" else BOUNDS
    def loss(p):
        """Amplitude error in units of 3 % of A0 plus phase error in units of 15 degrees, each capped at 2 so that one odd curve cannot drive the fit."""
        return float(np.mean([min(e / .03, 2) + min(f / 15, 2) for e, f, _ in (compare(C[i], simulate(p, C[i], lever)) for i in cal)]))
    r = differential_evolution(loss, B, popsize=10, maxiter=40, seed=seed, polish=False); p = r.x.tolist(); rows = []
    for i in test:
        s, n = simulate(p, C[i], lever), nearest(C, cal, i); e, f, _ = compare(C[i], s); g, h, _ = compare(C[i], n); rows.append([i, C[i]["A0"], 100 * e, f, 100 * g, h, half(C[i], C[i]["A"], C[i]["phase"]), half(C[i], s[1], s[2]), half(C[i], n[1], n[2])])
    m = np.array(rows); print(which, model, seed, "loss %.3f" % r.fun, np.round(p, 2), "held out: amplitude %.2f %%, phase %.1f; nearest curve %.2f %%, %.1f; right regime %d and %d of %d" % (*np.median(m[:, 2:6], 0), ((m[:, 6] > 90) == (m[:, 7] > 90)).sum(), ((m[:, 6] > 90) == (m[:, 8] > 90)).sum(), len(m)), flush=True)
    return dict(sample=which, model=model, seed=seed, loss=float(r.fun), p=p, columns="curve, A0, twin amplitude error %, twin phase error, nearest-curve amplitude error %, nearest-curve phase error, phase at half amplitude measured, twin, nearest curve", rows=rows)


def best(which, model="loss"):
    """Parameters of the fit with the lowest loss on the calibration curves."""
    return min((f for f in json.loads((HERE / "curves_fit.json").read_text()) if f["sample"] == which and f["model"] == model), key=lambda f: f["loss"])


if __name__ == "__main__":
    which, model = sys.argv[1:3]; seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 2) as pool: new = pool.map(fit, [(which, model, s) for s in range(seeds)], chunksize=1)
    f = HERE / "curves_fit.json"
    with open(HERE / ".lock", "w") as l:
        fcntl.flock(l, fcntl.LOCK_EX); old = [q for q in json.loads(f.read_text()) if (q["sample"], q["model"]) != (which, model)] if f.exists() else []; f.write_text(json.dumps(old + new))
