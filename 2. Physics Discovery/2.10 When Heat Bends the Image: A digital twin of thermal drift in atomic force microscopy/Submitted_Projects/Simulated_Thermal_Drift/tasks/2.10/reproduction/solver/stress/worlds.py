"""Random instruments, calibration runs and test programmes. Nothing here is visible to the estimators except
the sensor readings, the calibration drift readings and the re-visit readings."""
import numpy as np
from dataclasses import replace
from twin import *
from twin import _links

TRACK_SD = np.array([0.5, 0.5, 0.3])   # nm, reading a reference feature
SCAN_S, REVISIT_S, LATE_S = 512.0, 64.0, 900.0


def make_world(rng, extra=None):
    d = TwinParams()
    ln = lambda a, sd: a * np.exp(rng.normal(0, sd, np.shape(a)))
    G = np.triu(ln(d.G, 0.3)); G = G + G.T
    L = d.L * rng.normal(1, 0.3, d.L.shape) + (d.L != 0) * rng.normal(0, 0.3, d.L.shape)
    C = ln(d.C, 0.3)
    extra = bool(rng.random() < 0.5) if extra is None else extra
    ex_g, ex_tau, ex_L = rng.uniform(.02, .06), np.exp(rng.uniform(np.log(900), np.log(7200))), rng.normal(0, 1.0, 3)
    if extra:                                  # slow part hanging on the holder, unknown to every estimator
        G[HOLDER, EXTRA] = G[EXTRA, HOLDER] = ex_g
        C[EXTRA] = ex_g * ex_tau
        L[:, EXTRA] = ex_L
    W = np.clip(d.sens_W + (d.sens_W > 0) * rng.normal(0, .15, d.sens_W.shape), 0, None)
    W[1:3, STAGE] += rng.uniform(0, .15, 2)
    W = W / W.sum(1, keepdims=True) * rng.normal(1, .01, (4, 1))
    return replace(d, C=C, G=G, G_amb=ln(d.G_amb, 0.3), L=L, bimetal=-rng.uniform(4, 40), tip_mix=rng.uniform(.1, .5),
                   sens_W=W, sens_noise=rng.uniform(.01, .04), sens_bias=rng.normal(0, .1, 4),
                   room_amp=rng.uniform(0, .3), room_period=rng.uniform(1200, 5400), room_phase=rng.uniform(0, 6.28)), extra


def remount(p, rng):
    """Sample taken off and put back: contacts, lever arms and sensor offsets change a little."""
    G = p.G.copy()
    for a, b, sd in [(HOLDER, SAMPLE, .2), (STAGE, HOLDER, .1), (HOLDER, FRAME, .1)]:
        G[a, b] = G[b, a] = G[a, b] * np.exp(rng.normal(0, sd))
    return replace(p, G=G, L=p.L * rng.normal(1, .05, p.L.shape), sens_bias=rng.normal(0, .1, 4))


def random_programme(rng, mode, two_step=False):
    """value range: 5-30 K or 1-5 W; heating 60-900 s; final hold 1500-3000 s."""
    lo, hi = (5, 30) if mode == "temperature" else (1, 5)
    v = rng.uniform(lo, hi); heat, hold, cool = np.exp(rng.uniform(np.log(60), np.log(900))), rng.uniform(1500, 3000), rng.uniform(60, 900)
    t, y = [0, 60], [0, 0]
    if two_step:
        v1 = rng.uniform(lo, hi)
        t += [t[-1] + rng.uniform(60, 900)]; y += [v1]
        t += [t[-1] + rng.uniform(300, 1800)]; y += [v1]
    h0 = t[-1]
    t += [h0 + heat, h0 + heat + hold, h0 + heat + hold + cool, h0 + heat + hold + cool + 700]
    y += [v, v, 0, 0]
    pr = Programme(mode, tuple(map(float, t)), tuple(map(float, y)), f"{mode}{' two-step' if two_step else ''}")
    pr.starts = {"hold early": t[-4], "hold late": t[-4] + LATE_S, "heating": h0, "cooling": t[-3]}
    return pr


def calibration(p, rng):
    """Four runs: power, power, power, temperature, temperature; P1/P3/V3 are subsets of equal run length."""
    runs = []
    for mode in ["power"] * 3 + ["temperature"] * 2:
        pr = random_programme(rng, mode)
        s = simulate(p, pr, seed=int(rng.integers(2**31)))
        k = np.arange(0, len(s["t"]), 20)
        runs.append(dict(t=s["t"], sensors=s["sensors"], k=k, drift=s["drift"][k] + rng.normal(0, TRACK_SD, (len(k), 3))))
    return dict(P1=runs[:1], P3=runs[:3], V3=[runs[0]] + runs[3:])


def tests(p, rng):
    out = []
    for mode in ["temperature", "power"]:
        for j in range(4):
            pr = random_programme(rng, mode, two_step=j >= 2)
            s = simulate(p, pr, seed=int(rng.integers(2**31)))
            rv, pv = {}, {}
            for nm, t0 in pr.starts.items():
                tr = np.arange(0, SCAN_S + 1, REVISIT_S) + t0
                pre = np.arange(t0, 0, -REVISIT_S)[::-1]     # tracking a feature while waiting, before the scan
                pv[nm] = (pre, interp(s["t"], s["drift"], pre) + rng.normal(0, TRACK_SD, (len(pre), 3)))
                tr = np.concatenate([[t0 - 60], tr])        # the first one is only for the constant-rate arm
                rv[nm] = (tr, interp(s["t"], s["drift"], tr) + rng.normal(0, TRACK_SD, (len(tr), 3)))
            out.append(dict(mode=mode, prog=pr, t=s["t"], sensors=s["sensors"], revisits=rv, before=pv, truth=s["drift"]))
    return out


def interp(t, y, tq):
    return np.column_stack([np.interp(tq, t, y[:, i]) for i in range(y.shape[1])])
