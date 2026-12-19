"""Scan the 60 kV Si-jump cross-section (per Si = 3 x per C) against the Si-site offset delta added to the MACE angle map,
with the MACE phonon velocity spread (C next to Si, T_eff,z from phonon_vz.json). Inverts it at the Susi 2014 value
(0.389 b per Si, 95 %: 0.244-0.629). Writes kv60_scan.json. Run from ff22/."""
import json, numpy as np
import kv60_check as K   # reuses sig(), vrms_of(), the MACE map (fns) and PH; its own table print is skipped via VIB=""
vr = K.vrms_of(K.PH)
deltas = np.round(np.arange(0.0, 0.81, 0.1), 2)  # 0.8 already lies below the measured 95 % range
rows = []
for d in deltas:
    s60 = 3 * np.mean([K.sig(6e4, f, d, vr) for f in K.fns])
    rows.append(dict(delta=float(d), sigma_Si_60kV_b=float(s60))); print(d, s60, flush=True)
S = np.array([r["sigma_Si_60kV_b"] for r in rows])
inv = lambda s: float(np.interp(np.log(s), np.log(S[::-1]), deltas[::-1]))
out = dict(T_eff_z=K.PH, measured=dict(sigma=0.389, lo95=0.244, hi95=0.629, source="Susi 2014, 60 kV, 38 events"),
           delta_needed=dict(mid=inv(0.389), lo=inv(0.629), hi=inv(0.244)), rows=rows)
json.dump(out, open("kv60_scan.json", "w"), indent=1); print(out["delta_needed"])
