"""With the measured threshold spread (md_spread.json, pooled sd over directions), which Si-site offset δ does each
voltage need? 60 kV: Susi 2014 σ = 0.389 b per Si (95 %: 0.244-0.629); 100 kV: this movie, 11.25 b per C (jump or
loss; 68 %: 9.5-13.0 b per C from p 0.162-0.223). MACE angle map + δ + ε, ε ~ N(0, s_E), T_eff,z 410 K. -> kv60_joint.json"""
import os, json, numpy as np
os.environ["VIB"] = ""
import kv60_check as K
sE = float(os.environ.get("SE", json.load(open("md_spread.json"))["pooled_sd"]))
vr = K.vrms_of(K.PH); x, w = np.polynomial.hermite_e.hermegauss(5); w = w / w.sum()
rows = []
for d in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    nodes = [(d + sE * xi, wi) for xi, wi in zip(x, w)]
    s60 = sum(wi * 3 * np.mean([K.sig(6e4, f, dd, vr) for f in K.fns]) for dd, wi in nodes)
    s100 = sum(wi * np.mean([K.sig(1e5, f, dd, vr) for f in K.fns]) for dd, wi in nodes)
    rows.append(dict(delta=d, sigma60_Si_b=float(s60), sigma100_C_b=float(s100)))
    print(f"s_E {sE:.2f} eV, delta {d:.1f}: 60 kV {s60:.3g} b/Si (meas 0.389), 100 kV {s100:.3g} b/C (movie 11.25)", flush=True)
S60, S100, D = (np.array([r[k] for r in rows]) for k in ("sigma60_Si_b", "sigma100_C_b", "delta"))
inv = lambda S, t: float(np.interp(np.log(t), np.log(S[::-1]), D[::-1]))
res = dict(s_E=sE, rows=rows, delta_60kV=dict(mid=inv(S60, 0.389), lo=inv(S60, 0.629), hi=inv(S60, 0.244)),
           delta_100kV=dict(mid=inv(S100, 11.25), lo=inv(S100, 13.0), hi=inv(S100, 9.5)))
print("delta needed: 60 kV", res["delta_60kV"], "| 100 kV movie", res["delta_100kV"])
json.dump(res, open("kv60_joint.json", "w"), indent=1)
