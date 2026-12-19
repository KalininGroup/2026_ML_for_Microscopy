"""Offline closed-loop test of the local-magnification corrector on the replica (truth from reveal files or
from the scenario's sampling recipe)."""
import sys, json, time, numpy as np
sys.path.insert(0, "p11"); import ronch_model as rm, lmag, ronch_torch as rt

phi = rm.film()
def img(p):
    c = {"C1": p[0]*10, "A1": p[1:3]*10, "B2": p[3:5]*10, "A2": p[5:7]*10, "C3": p[7]*1e4, "A3": p[8:10]*1e4}
    return rm.ronch(c, phi)
def score(p):
    th = (np.arange(1, 25) / 24 * 0.03)[:, None]; ph = (np.arange(72) / 72 * 2 * np.pi)[None]
    c = {"C1": p[0]*10, "A1": p[1:3]*10, "B2": p[3:5]*10, "A2": p[5:7]*10, "C3": p[7]*1e4, "A3": p[8:10]*1e4}
    E = np.abs(rm.chi(c, th, ph)).max() / (np.pi / 4)
    return (100 if E <= 1 else round(100 * np.exp(-((E - 1) / 3) ** 2))), E
def draw(rng):
    sg = lambda: -1 if rng.random() < 0.5 else 1
    v = lambda m, a, n: [m*np.cos(np.radians(n*a)), m*np.sin(np.radians(n*a))]
    df = sg()*(2+rng.random()*38); C3 = sg()*(6+rng.random()*54)
    return np.array([df, *v(8+rng.random()*110, rng.random()*180, 2), *v(120+rng.random()*2400, rng.random()*360, 1),
                     *v(120+rng.random()*2400, rng.random()*120, 3), C3, *v(rng.random()*15, rng.random()*90, 4)])

def run(p_true, iters=6, verbose=True):
    knob = np.zeros(10); used = 0
    for it in range(iters):
        I0 = img(p_true + knob); used += 1
        # perturbation size: C1/A1 steps of 2 nm
        meas = []
        for k in (0, 1, 2):
            dp = np.zeros(10); dp[k] = 2.0
            meas.append((lmag.shifts(I0, img(p_true + knob + dp)), dp)); used += 1
        est, A, b, w = lmag.solve(meas)
        knob = knob - est
        s, E = score(p_true + knob)
        if verbose:
            print(f" it{it} used {used} score {s} E {E:.2f} resid", np.round(p_true + knob, 2), flush=True)
    return s

if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    for ep in range(int(sys.argv[2]) if len(sys.argv) > 2 else 2):
        p = draw(rng); print("episode", ep, np.round(p, 1))
        run(p)
