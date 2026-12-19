"""No-fit prediction at two voltages with fine-tune v2: its 20-direction threshold map, its own 300 K threshold spread
(md_spread_ft2.json), MACE phonon velocities, no offset. 100 kV: jump-or-loss per 3-fold Si per frame vs the movie;
60 kV: σ per Si vs Susi 2014; 55 kV for the Tripathi 60/55 ratio. -> kv_nofit.json"""
import os, json, numpy as np
os.environ["VIB"] = ""; os.environ["MAP"] = "ft2_"
import kv60_check as K
sE = json.load(open("md_spread_ft2.json"))["pooled_sd"]; vr = K.vrms_of(K.PH)
x, w = np.polynomial.hermite_e.hermegauss(5); w = w / w.sum(); D = 6.33e5 * 1e-8
out = {}
for lab, nodes in (("no spread", [(0.0, 1.0)]), (f"spread {sE:.2f} eV", [(sE * xi, wi) for xi, wi in zip(x, w)])):
    s100 = sum(wi * np.mean([K.sig(1e5, f, d, vr) for f in K.fns]) for d, wi in nodes)
    s60 = sum(wi * 3 * np.mean([K.sig(6e4, f, d, vr) for f in K.fns]) for d, wi in nodes)
    s55 = sum(wi * 3 * np.mean([K.sig(5.5e4, f, d, vr) for f in K.fns]) for d, wi in nodes)
    p = 1 - np.exp(-3 * s100 * D)
    out[lab] = dict(sigma100_C_b=float(s100), p100=float(p), sigma60_Si_b=float(s60), sigma55_Si_b=float(s55),
                    ratio_60_55=float(s60 / s55) if s55 > 0 else None)
    print(f"{lab}: 100 kV p = {p:.3f} (movie 0.192, 0.162-0.223); 60 kV {s60:.3g} b/Si (Susi 0.389, 0.244-0.629); "
          f"60/55 ratio {out[lab]['ratio_60_55']} (Tripathi 9.9 ± 1.5)", flush=True)
json.dump(dict(s_E=sE, results=out), open("kv_nofit.json", "w"), indent=1)
