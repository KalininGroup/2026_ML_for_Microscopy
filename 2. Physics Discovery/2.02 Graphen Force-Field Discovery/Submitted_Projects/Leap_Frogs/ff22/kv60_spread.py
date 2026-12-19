"""60 kV tension vs a spread of the displacement threshold. Chirita Mihaila et al. (2019) find a Gaussian spread of
the pristine E_d of 0.5-1.0 eV from finite-temperature lattice configurations. A spread raises tail-limited rates
(60 kV: E_max 11.6 eV below every threshold) far more than 100 kV rates (E_max 20.1 eV above them). Here every
threshold of the MACE angle map is shifted by delta + eps, eps ~ N(0, s_E) (Gauss-Hermite, 5 nodes), velocity model
T_eff,z = 410 K (MACE phonons). Prints sigma at 60 kV (per Si) and 100 kV (per C). -> kv60_spread.json"""
import os, json, numpy as np
os.environ["VIB"] = ""
import kv60_check as K
vr = K.vrms_of(K.PH); x, w = np.polynomial.hermite_e.hermegauss(5); w = w / w.sum()
rows = []
for sE in (0.0, 0.5, 1.0):
    for d in ((0.5, 1.0, 2.04) if sE == 0 else (1.0, 2.04)):
        nodes = [(d, 1.0)] if sE == 0 else [(d + sE * xi, wi) for xi, wi in zip(x, w)]
        s60 = sum(wi * 3 * np.mean([K.sig(6e4, f, dd, vr) for f in K.fns]) for dd, wi in nodes)
        s100 = sum(wi * np.mean([K.sig(1e5, f, dd, vr) for f in K.fns]) for dd, wi in nodes)
        rows.append(dict(s_E=sE, delta=d, sigma60_Si_b=float(s60), sigma100_C_b=float(s100)))
        print(f"s_E {sE:.1f} eV, delta {d:.2f}: 60 kV {s60:.3g} b/Si (meas 0.39, 0.24-0.63), 100 kV {s100:.3g} b/C (movie ~11.3)", flush=True)
json.dump(dict(T_eff_z=K.PH, rows=rows), open("kv60_spread.json", "w"), indent=1)
