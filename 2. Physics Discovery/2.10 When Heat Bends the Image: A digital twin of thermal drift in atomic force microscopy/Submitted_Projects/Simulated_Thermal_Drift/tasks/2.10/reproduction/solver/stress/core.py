"""Lean evaluation shared by the replay (repro.py) and the stress test (stress.py).
Draw order of the random generator is IDENTICAL to worlds.make_world / calibration / tests / remount (swarm210), so that
the same seed gives the same instruments, calibration programmes, test programmes and noise.
Only what is needed is simulated: the 3 calibration runs of recipe V3 (one power run + two temperature runs) and
the 4 temperature test programmes.  Runs that swarm210 simulated but never used (power runs 2 and 3 of the 5) only
consume random numbers here."""
import numpy as np
from twin import *
from worlds import make_world, remount, random_programme, TRACK_SD, SCAN_S, REVISIT_S, interp
from estimators import *

PHASES = ("hold early", "hold late")


def calibration_v3(p, rng, simulate_fn):
    """Same draws as worlds.calibration (5 runs), simulates only runs 0, 3, 4 = recipe V3."""
    runs = []
    for i, mode in enumerate(["power"] * 3 + ["temperature"] * 2):
        pr = random_programme(rng, mode)
        sd = int(rng.integers(2**31))
        n = len(np.arange(0, pr.duration + 1.0 / 2, 1.0))           # length simulate() gives
        k = np.arange(0, n, 20)
        noise = rng.normal(0, TRACK_SD, (len(k), 3))
        if i in (0, 3, 4):
            s = simulate_fn(p, pr, seed=sd, run_id=i)
            assert len(s["t"]) == n
            runs.append(dict(t=s["t"], sensors=s["sensors"], k=k, drift=s["drift"][k] + noise, dur=pr.duration))
    return dict(V3=runs)


def tests_temperature(p, rng, simulate_fn, modes=("temperature",)):
    """Same draws as worlds.tests for the temperature programmes (the power programmes come after them)."""
    out = []
    for mode in modes:
        for j in range(4):
            pr = random_programme(rng, mode, two_step=j >= 2)
            sd = int(rng.integers(2**31))
            s = simulate_fn(p, pr, seed=sd, run_id=10 + j + (4 if mode == "power" else 0))
            rv = {}
            for nm, t0 in pr.starts.items():
                tr = np.arange(0, SCAN_S + 1, REVISIT_S) + t0
                pre = np.arange(t0, 0, -REVISIT_S)[::-1]
                interp(s["t"], s["drift"], pre); rng.normal(0, TRACK_SD, (len(pre), 3))  # draws only (tracked-before arm not used)
                tr = np.concatenate([[t0 - 60], tr])
                rv[nm] = (tr, interp(s["t"], s["drift"], tr) + rng.normal(0, TRACK_SD, (len(tr), 3)))
            out.append(dict(mode=mode, prog=pr, t=s["t"], sensors=s["sensors"], revisits=rv, truth=s["drift"],
                            twostep=int(j >= 2)))
    return out


def d3(r):
    x = np.sqrt(np.mean(r ** 2, 0))
    return float(np.sqrt(np.sum(x ** 2))), x


def score_world(T, model, TP, phases=PHASES, extra_arms=False, wait=600.0, rng_extra=None):
    """Errors (3D, nm) of each arm for each phase for one test programme."""
    rows = []
    pred = model.predict(T["sensors"])
    for ph in phases:
        t0 = T["prog"].starts[ph]; tq = t0 + TP.ravel()
        rel = lambda y, a=t0: interp(T["t"], y, tq) - interp(T["t"], y, np.array([a]))
        d = rel(T["truth"]); tr, zr = T["revisits"][ph]
        est = {"none": 0 * d, "bank V3": rel(pred)}
        if extra_arms:
            est["revisits live"] = interp_live(tr, zr, tq)
            est["revisits after"] = interp_after(tr, zr, tq)
            est["rate ends"] = rate_ends(tr, zr, tq)
            est["fused bank V3 live"] = fuse(model, T["sensors"], tr[1:], zr[1:], tq, True)
            est["fused bank V3 after"] = fuse(model, T["sensors"], tr[1:], zr[1:], tq, False)
        for a, e in est.items():
            v, x = d3(d - e)
            rows.append(dict(phase=ph, arm=a, D3=v, X=x[0], Y=x[1], Z=x[2]))
        if extra_arms and ph == "hold early":
            # wait 10 min, then scan with no correction (and with the sensor correction on top)
            tw = t0 + wait; tqw = tw + TP.ravel()
            dw = interp(T["t"], T["truth"], tqw) - interp(T["t"], T["truth"], np.array([tw]))
            ew = interp(T["t"], pred, tqw) - interp(T["t"], pred, np.array([tw]))
            z2 = interp(T["t"], T["truth"], np.array([tw, tw + SCAN_S])) + rng_extra.normal(0, TRACK_SD, (2, 3))
            two = (tqw - tw)[:, None] * (z2[1] - z2[0]) / SCAN_S          # 2 re-visits after the wait, straight line
            for a, e in (("wait 10 min, none", 0 * dw), ("wait 10 min, bank V3", ew), ("wait 10 min, 2 re-visits", two)):
                v, x = d3(dw - e)
                rows.append(dict(phase=ph, arm=a, D3=v, X=x[0], Y=x[1], Z=x[2]))
    return rows
