"""Probe-independent test of the threshold model with Tripathi et al. 2018 (Nano Lett. 18, 5319): stationary-probe Si
jumps need (8.9 ± 0.9) × 10^8 electrons per event at 60 kV and (8.8 ± 1.0) × 10^9 at 55 kV, so the cross-section ratio
σ(60 kV)/σ(55 kV) = 9.9 ± 1.5 (1σ) does not depend on the probe size or current. Both voltages sit in the vibrational
tail (E_max 11.6 / 10.5 eV), so the ratio tests how steeply the rate falls, i.e. the threshold and its spread.
Model: MACE angle map + δ + ε, ε ~ N(0, s_E), T_eff,z 410 K. -> kv55_ratio.json"""
import os, json, numpy as np
os.environ["VIB"] = ""
import kv60_check as K
vr = K.vrms_of(K.PH); x, w = np.polynomial.hermite_e.hermegauss(5); w = w / w.sum()
MEAS = (9.89, 1.5)
rows = []
for sE in (0.0, 0.5, 1.09):
    for d in (1.0, 1.39, 2.0):
        nodes = [(d, 1.0)] if sE == 0 else [(d + sE * xi, wi) for xi, wi in zip(x, w)]
        s = {kv: sum(wi * 3 * np.mean([K.sig(kv * 1e3, f, dd, vr) for f in K.fns]) for dd, wi in nodes) for kv in (55, 60)}
        r = s[60] / s[55] if s[55] > 0 else float("inf")
        rows.append(dict(s_E=sE, delta=d, sigma55_Si_b=float(s[55]), sigma60_Si_b=float(s[60]), ratio_60_55=float(r)))
        print(f"s_E {sE:.2f} eV, delta {d:.2f}: sigma 55 kV {s[55]:.3g}, 60 kV {s[60]:.3g} b/Si -> ratio {r:.1f} "
              f"(measured {MEAS[0]:.1f} ± {MEAS[1]:.1f})", flush=True)
json.dump(dict(measured_ratio=MEAS, T_eff_z=K.PH, rows=rows), open("kv55_ratio.json", "w"), indent=1)
