"""Track T: does the map radius beat 18 nm if the reader also knows that the tip changed? Cross-fitted between lists."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3_radius_readers import fit, rms
if __name__ == "__main__":
    D = {}
    for name in ("tune", "tune_sparse"):
        z = dict(np.load(Path(sys.argv[1]) / f"{name}.npz"))
        z["map"] = fit(z["kernel"], z["pixel"], np.full(len(z["radius"]), 15.))
        D[name] = z
    def boot(a, b, entry, n=2000):
        """95 % range over scans of rmse(a) - rmse(b)"""
        rng = np.random.default_rng(0); u, inv = np.unique(entry, return_inverse=True)
        A, B, N = (np.bincount(inv, w) for w in (a**2, b**2, np.ones(len(a))))
        k = rng.integers(0, len(u), (n, len(u)))
        d = np.sqrt(A[k].sum(1)/N[k].sum(1)) - np.sqrt(B[k].sum(1)/N[k].sum(1))
        return np.percentile(d, [2.5, 97.5]).round(2)
    for name, z in D.items():
        t, p = z["radius"], z["map"]
        print(f"\n{name}: share map < 4 nm {np.mean(p<4):.2f}; truth there mean {t[p<4].mean():.1f} min {t.min():.1f}; RMSE map<4 {rms((p-t)[p<4]):.1f}, map>=4 {rms((p-t)[p>=4]):.2f} (18 nm there {rms((18-t)[p>=4]):.2f})")
        for lo, hi in ((0,1),(1,3),(3,10),(10,99)):
            m = (z["relief"]>=lo)&(z["relief"]<hi); print(f"   relief {lo}-{hi}: n {m.sum()} map {rms((p-t)[m]):.2f} const {rms((18-t)[m]):.2f}")
    thr = lambda z, c: np.where(z["map"] < c, 18., z["map"])
    def feats(z):
        p, e, q = z["map"], z["log_err"], z["probs"]
        return np.c_[np.ones(len(p)), p, p < 4, e, p*e, q[:, 0], p*q[:, 0], np.log(z["ptp"]+1)]
    for te, tr in (("tune", "tune_sparse"), ("tune_sparse", "tune")):
        a, b = D[tr], D[te]; t = b["radius"]
        cs = np.arange(2, 19); c = cs[np.argmin([rms(thr(a, k)-a["radius"]) for k in cs])]
        w = np.linalg.lstsq(feats(a), a["radius"], rcond=None)[0]
        print(f"\nscored on {te}, settings from {tr}: const18 {rms(18-t):.2f}")
        for lab, p in ((f"fallback 18 below c={c}", thr(b, c)), ("fixed c=4", thr(b, 4)), ("linear calibration", np.clip(feats(b) @ w, 2, 60))):
            print(f"  {lab:26s} RMSE {rms(p-t):.2f}  diff to const18, 95% over scans {boot(p-t, 18-t, b['entry'])}")
