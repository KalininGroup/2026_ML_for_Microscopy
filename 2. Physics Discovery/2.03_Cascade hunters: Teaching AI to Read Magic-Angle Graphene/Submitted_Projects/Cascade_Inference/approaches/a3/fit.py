"""Fit training-derived feature biases and robust scales on the fitting partition [0, 1032).

Usage: .venv/bin/python approaches/a3/fit.py REFS.npz TRAIN.npz OUT.json

For every feature j and draw i with generating reference p_i: residual r_ij = f_j(Y_i) - mu_{p_i j}.
bias b_j = median_i r_ij; scale s_j = max(1.4826 * MAD_i(r_ij), floor_j) with resolution floors below.
Also stores availability (overall and by level x profile) and the pairwise-complete correlation of standardized
residuals used by the regularized distance of a3/alternative.
"""
import json
import sys

import numpy as np

FLOORS = {}
FLOORS.update(dict.fromkeys(("R1", "R2", "D1", "W1", "B0", "W0"), 0.3))        # V (~ one third of a 1 V column)
FLOORS.update(dict.fromkeys(("P1", "b0", "w0"), 0.02))                          # fraction of a ~10 V cycle
FLOORS.update({"rr": 0.01})                                                     # ratio of ~13 V to ~24 V
FLOORS.update(dict.fromkeys(("epin", "e55", "e70", "e85", "de55", "de70", "de85", "dep1", "dep2", "J1", "J2",
                             "S1", "S2", "medabsE"), 0.5))                      # meV (bias step 0.8 meV)
FLOORS.update(dict.fromkeys(("La", "Lb", "Lall"), 0.005))
FLOORS.update(dict.fromkeys(("Aa", "Ab", "Aall"), 0.01))
FLOORS.update({"pinfrac": 0.01})


def template_index(refs, theta, eps, w0w1):
    key = {(round(a, 3), round(b, 3), round(c, 3)): i
           for i, (a, b, c) in enumerate(zip(refs["theta"], refs["eps"], refs["w0w1"]))}
    return np.array([key[(round(a, 3), round(b, 3), round(c, 3))] for a, b, c in zip(theta, eps, w0w1)])


def residuals(refs, tr):
    names = list(tr["features"])
    assert names == list(refs["features"])
    p = template_index(refs, tr["theta"], tr["eps"], tr["w0w1"])
    return names, tr["F"] - refs["mu"][p], p


def main(refs_path, train_path, out_path):
    refs, tr = np.load(refs_path), np.load(train_path)
    names, R, _ = residuals(refs, tr)
    lv, pr = tr["level"], tr["profile"]
    out = {"features": {}, "n": int(len(R)), "index_range": [int(tr["index"].min()), int(tr["index"].max()) + 1]}
    for j, k in enumerate(names):
        r = R[:, j]
        ok = np.isfinite(r)
        entry = {"avail": float(ok.mean()), "n": int(ok.sum()), "floor": FLOORS[k]}
        if ok.sum() >= 10:
            b = float(np.median(r[ok]))
            mad = float(1.4826 * np.median(np.abs(r[ok] - b)))
            entry.update(bias=b, mad=mad, scale=max(mad, FLOORS[k]))
        entry["avail_by"] = {f"{a}/{b}": float(np.isfinite(r[(lv == a) & (pr == b)]).mean())
                             for a in ("easy", "medium", "hard")
                             for b in ("noisy-tip", "warm-broad", "miscalibrated", "mixed")
                             if ((lv == a) & (pr == b)).any()}
        out["features"][k] = entry
    usable = [k for k in names if "scale" in out["features"][k]]
    Z = np.column_stack([(R[:, names.index(k)] - out["features"][k]["bias"]) / out["features"][k]["scale"]
                         for k in usable])
    Z = np.clip(Z, -4, 4)
    C = np.eye(len(usable))
    for a in range(len(usable)):
        for b in range(a + 1, len(usable)):
            ok = np.isfinite(Z[:, a]) & np.isfinite(Z[:, b])
            if ok.sum() >= 30:
                c = np.corrcoef(Z[ok, a], Z[ok, b])[0, 1]
                C[a, b] = C[b, a] = float(c) if np.isfinite(c) else 0.0
    out["corr_names"], out["corr"] = usable, np.round(C, 6).tolist()
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    for k in names:
        e = out["features"][k]
        print(f"{k:8s} avail {e['avail']:.3f}  bias {e.get('bias', float('nan')):9.4f}  "
              f"MAD-scale {e.get('mad', float('nan')):8.4f}  floor {e['floor']}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
