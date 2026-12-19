import json, numpy as np, collections
from v3lib import *
import controller as C
U = dev_units(); IDX = C.index(U)
# (a) dwell rescue at 20 kV, unique units
res = []
for tr, te in folds_double(U):
    E, m = fit_estimators(tr)
    for u in te:
        if u["voltage"] != 20000: continue
        r = C.control(u, E, m, IDX, allow_kv=False)
        res.append(dict(trace=">".join(r["trace"]), err=abs(r["est"] - u["ref"]) * 100, accepted=r["accepted"], specimen=u["specimen"], cost=r["cost"]))
rej = [r for r in res if r["trace"] != "low@20>accept"]
resc = [r for r in rej if r["trace"].endswith("accept")]
print(f"(a) 20 kV unique units: {len(res)}; rejected by cheap gate {len(rej)}; rescued by dwell {len(resc)} (correct {sum(r['err']<=5 for r in resc)}); "
      f"mean cost {np.mean([r['cost'] for r in res]):.1f}x")
print("    ", fmt(outcomes(res), "20 kV start, gate + dwell (unique)"))
# (b) missing units
for split in ("dev", "lockbox"):
    sk = json.load(open(f"extra/{split}/processed/index.json"))["skipped"]
    print(f"(b) {split}: skipped {len(sk)}:", sk)
# (c) paired differences: same instrument+region
def paired(UU, label):
    by = {(u["inst"], u["region"], u["voltage"]): u for u in UU}
    E, m = fit_estimators(UU)   # descriptive only: same fixed estimator for all views
    def e_low(u): return abs(u["low"]["G0.45"] - u["ref"]) * 100
    def e_high(u): return abs(u["high"]["G0.45"] - u["ref"]) * 100
    print(f"\n(c) {label}: paired absolute-error changes, two-class Otsu at 0.45 um (positive = improvement)")
    for v in (5000, 10000, 20000):
        d = [e_low(u) - e_high(u) for (i, r, vv), u in by.items() if vv == v]
        if d: print(f"    dwell low->high at {v//1000:2d} kV: median paired diff {np.median(d):+.1f} pp, improved >2pp {sum(x>2 for x in d)}, worsened >2pp {sum(x<-2 for x in d)}, n={len(d)}")
    for a, b in ((5000, 20000), (10000, 20000), (5000, 10000)):
        d = [e_low(by[(i, r, a)]) - e_low(by[(i, r, b)]) for (i, r, vv) in by if vv == a and (i, r, b) in by]
        if d: print(f"    voltage {a//1000}->{b//1000} kV (low dwell): median paired diff {np.median(d):+.1f} pp, improved >2pp {sum(x>2 for x in d)}, worsened >2pp {sum(x<-2 for x in d)}, n={len(d)}")
    for s in sorted({u["specimen"] for u in UU}):
        d = [e_low(by[(i, r, 5000)]) - e_low(by[(i, r, 20000)]) for (i, r, vv) in by if vv == 5000 and (i, r, 20000) in by and by[(i, r, vv)]["specimen"] == s]
        dd = [e_low(u) - e_high(u) for (i, r, vv), u in by.items() if u["specimen"] == s]
        if d: print(f"      {s:12s} 5->20 kV median {np.median(d):+.1f} (n={len(d)}) | dwell, all kV, median {np.median(dd):+.1f} (n={len(dd)})")
paired(U, "DEVELOPMENT (Helios NanoLab, Zeiss, VEGA3)")
paired(load("lockbox"), "LOCKBOX instrument (Helios G4 PFIB), descriptive")
