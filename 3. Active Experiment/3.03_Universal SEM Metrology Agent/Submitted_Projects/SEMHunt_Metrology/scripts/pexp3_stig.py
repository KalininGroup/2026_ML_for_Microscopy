"""Local page: can the hidden astigmatism be measured from three frames (power-spectrum ratios)?"""
import sys, json
import numpy as np
from plab import PAGE, setup
from semhunt.pagesim.page import PageSim
from semhunt.instrument import Limits, Tracked
from semhunt.trace import Trace
from semhunt.scope import Scope
from semhunt import vision as vi, physics as ph
task, spec, x, z, mag = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
kw = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
h = kw.pop("h", 0.3); res = kw.get("res", "1024x768")
with PageSim(PAGE) as sim:
    for seed in range(1, 7):
        ch = setup(sim, task, seed, specimen=spec)
        t = Tracked(sim, Limits.from_challenge(ch), Trace(None), timing="simulated")
        sc = Scope(t)
        sc.prepare(x, z, mag, **kw)
        A0 = np.array(ch["hidden"]["A0"])
        f0 = sc.grab("s0"); t.set(stigX=h); f1 = sc.grab("s1"); t.set(stigX=0.0, stigY=h); f2 = sc.grab("s2")
        c = t.controls
        alpha = ph.alpha_rad(float(c["spot"]), float(c["wd"]))
        cpx = 150 * alpha / f0.pix * (1024 / f0.img.shape[1] if f0.img.shape[1] != 1024 else 1)
        d1, i1 = vi.blur_var_diff(f1.img, f0.img); d2, i2 = vi.blur_var_diff(f2.img, f0.img)
        KV = 0.2381
        ax = (d1 / (KV * cpx ** 2) - h * h) / (2 * h); ay = (d2 / (KV * cpx ** 2) - h * h) / (2 * h)
        tr1 = KV * cpx ** 2 * (2 * A0[0] * h + h * h); tr2 = KV * cpx ** 2 * (2 * A0[1] * h + h * h)
        print(f"seed {seed} A0 {np.round(A0, 3)} est {ax:.3f} {ay:.3f} | dV meas {d1:.2f} {d2:.2f} model {tr1:.2f} {tr2:.2f} | c {cpx:.2f} px shape {f0.img.shape} bins {i1.get('bins')} {i2.get('bins')} khi {i1.get('k_hi')}")
