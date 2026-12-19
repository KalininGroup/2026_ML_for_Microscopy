"""EXPLORATORY, after the final test, on fresh worlds (seed 3000). Not part of the pass/fail claims.
Temperature programmes, early-hold scans, 3D drift error (nm), mean over worlds."""
import itertools, json
import numpy as np
from estimators import *
from worlds import *
from evaluate import TP
N = 24
err = {}
def add(k, w, v): err.setdefault(k, {}).setdefault(w, []).append(v)
prev = None
for w in range(N):
    rng = np.random.default_rng([3000, w]); p, _ = make_world(rng); cal = calibration(p, rng); q = remount(p, rng)
    M = {("sensors",) + s: Linear(lambda r, c: f_bank(r, c) if 0 else np.hstack([lag(r[:, list(c["sensors"])], c["smooth"])] + [lag(r[:, list(c["sensors"])].mean(1, keepdims=True), t) for t in c["bank"]]),
                                  cal["V3"], {**CFG, "sensors": s}) for n in (1, 2, 3, 4) for s in itertools.combinations(range(4), n)}
    full = M[("sensors", 0, 1, 2, 3)]
    for tag, inst in [("", q), ("same mounting", p)]:
        for T in tests(inst, np.random.default_rng([3001, w])):
            if T["mode"] != "temperature": continue
            t0 = T["prog"].starts["hold early"]; tq = t0 + TP.ravel()
            rel = lambda y: interp(T["t"], y, tq) - interp(T["t"], y, np.array([t0]))
            d = rel(T["truth"]); E = lambda e: float(np.sqrt(np.mean(np.sum((d - e) ** 2, 1))))
            if tag:
                add("calibrated, not re-mounted", w, E(rel(full.predict(T["sensors"])))); continue
            add("none", w, E(0 * d))
            for k, m in M.items(): add("S" + "".join(str(i + 1) for i in k[1:]), w, E(rel(m.predict(T["sensors"]))))
            if prev is not None: add("calibration of another instrument", w, E(rel(prev.predict(T["sensors"]))))
            r2 = np.random.default_rng([3002, w])
            for step in (32, 64, 128, 256, 512):
                tr = t0 + np.arange(0, 513, step); pre = np.concatenate([[t0 - 60], tr])
                z = interp(T["t"], T["truth"], pre) + r2.normal(0, TRACK_SD, (len(pre), 3))
                add(f"every {step} s: re-visits only, live", w, E(interp_live(pre, z, tq)))
                i = np.searchsorted(tr, tq, side="right") - 1
                add(f"every {step} s: last re-visit value only, live", w, E(z[1:][i] - z[1]))
                add(f"every {step} s: sensors + re-visits, live", w, E(fuse(full, T["sensors"], tr, z[1:], tq, True)))
                add(f"every {step} s: re-visits only, after", w, E(interp_after(pre, z, tq)))
                add(f"every {step} s: sensors + re-visits, after", w, E(fuse(full, T["sensors"], tr, z[1:], tq, False)))
    prev = full
out = {}
for k, v in err.items():
    m = np.array([np.mean(x) for x in v.values()]); b = m[np.random.default_rng(0).integers(0, len(m), (5000, len(m)))].mean(1)
    out[k] = [round(float(x), 2) for x in (m.mean(), np.quantile(b, .025), np.quantile(b, .975), np.median(m))]
    print("%-45s mean %7.2f [%6.2f, %6.2f] median %6.2f" % (k, *out[k]))
json.dump(out, open("results/explore.json", "w"), indent=1)
