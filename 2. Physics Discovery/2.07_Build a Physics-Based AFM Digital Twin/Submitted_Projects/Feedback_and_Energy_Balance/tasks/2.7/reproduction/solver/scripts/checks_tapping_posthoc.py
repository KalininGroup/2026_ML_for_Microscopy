"""POST-HOC follow-ups of the tapping checks that failed their pre-registered criteria (T3 conservative, T4). Labelled post-hoc in the report. SIMULATED."""
import sys, os, json
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); sys.path.insert(0, ROOT); RES = os.path.join(ROOT, "results")
import numpy as np
from afm_twin import tapping as tp
OUT = {}
c = tp.Cantilever(); tip = tp.Tip(); mat = tp.Material()
# T3 conservative at finer steps
OUT["T3_conservative_by_dt"] = {}
for n in (256, 512, 1024):
    sw = tp.sweep_zc(c, tip, mat, np.arange(18.0, 5.9, -2.0), dt_per_period=n)
    OUT["T3_conservative_by_dt"][n] = float(max(abs(r["E_dis"]) for r in sw))
# T4 with the force-based definition (repulsive <=> net repulsive force F_peak > 0) from the stored points
d = json.load(open(os.path.join(RES, "checks_tapping.json")))["T4"]
n_ok = n_all = 0
for nm in ("A0_5nm", "A0_40nm"):
    for p in d[nm]["points"]:
        if not p["interacting"]: continue
        rep = p["F_peak"] > 1e-3; n_all += 1; n_ok += int(rep == (p["phase_deg"] < 90.0) and rep == (p["F_mean"] > 0))
        # attractive <=> no net repulsion: phase>90 and F_mean<0 ; repulsive: phase<90
OUT["T4_force_based_agreement"] = dict(n=n_all, n_ok=n_ok, fraction=n_ok/n_all)
# finer sweep for hysteresis (A0 = 5 nm set), 0.05 nm steps
cc = tp.Cantilever(k=40.0, f0_kHz=300.0, Q=400.0, A0=5.0)
zs = np.arange(6.5, 3.0-1e-9, -0.05); app = []; st = None
for z in zs:
    r, st = tp.steady(cc, tip, mat, z, state=st); app.append(r["A"])
ret = []
for z in zs[::-1][1:]:
    r, st = tp.steady(cc, tip, mat, z, state=st); ret.append(r["A"])
ra = dict(zip(np.round(zs, 3), app)); rr = dict(zip(np.round(zs[::-1][1:], 3), ret))
OUT["T4_fine_sweep_max_hysteresis_over_A0"] = float(max(abs(ra[z]-rr[z]) for z in rr if z in ra)/cc.A0)
json.dump(OUT, open(os.path.join(RES, "checks_tapping_posthoc.json"), "w"), indent=1); print(json.dumps(OUT, indent=1))
