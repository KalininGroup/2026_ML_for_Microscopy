"""Every kept measure of the training runs against the tube that really is there. python check_measures.py FOLDER SEED (train/ only)"""
import pathlib, sys
import numpy as np, temtwin
from multiprocessing import Pool
from scope_modes import N
KIT = pathlib.Path("../../ext/tem_cnt_data/train")
def one(s):
    m = np.load(f"{sys.argv[1]}/train_{s}_meas.npy"); scope, truth = temtwin.open(f"train-{s}", samples=[(KIT / f"{s}.toml").read_text()], seed=int(sys.argv[2]), n=N); out = []
    for q in m:
        x, y = q[1] * 1e-6, q[2] * 1e-6; g = {}
        for t in truth.tubes(x - 2e-7, y - 2e-7, x + 2e-7, y + 2e-7): g.setdefault(t["bundle"] or t["strand"], []).append(t)
        best = None
        for ts in g.values():
            dist = 1e9
            for t in ts:
                a, b = np.array(t["a"])[:2], np.array(t["b"])[:2]; u = np.clip(((np.array([x, y]) - a) @ (b - a)) / max((b - a) @ (b - a), 1e-30), 0, 1); dist = min(dist, np.hypot(*(a + u * (b - a) - [x, y])) - t["outer"] / 2)
            d = {t["strand"]: t["outer"] * 1e9 for t in ts}
            if best is None or dist < best[0]: best = (dist, np.mean(np.log(list(d.values()))), len(d))
        if best: out.append((int(s[1:]), q[0], best[0] * 1e9, best[1], best[2], q[3], q[7], q[8], q[9], q[10]))   # sample, t, distance nm, true ln d, true n, survey ln d, zoom ln d, error, n, area
    return out
if __name__ == "__main__":
    S = [f.stem for f in KIT.glob("*.toml")]
    with Pool(33) as p: A = np.array([r for q in p.map(one, S, chunksize=1) for r in q])
    np.save(f"{sys.argv[1]}/checked.npy", A); print("measures", len(A), "within 30 nm", (A[:, 2] < 30).mean().round(3))
    A = A[A[:, 2] < 30]; e = A[:, 6] - A[:, 3]; d = np.exp(A[:, 3]); single = A[:, 4] == 1
    for lo, hi in ((.3, .6), (.6, .9), (.9, 1.3), (1.3, 1.8), (1.8, 2.6), (2.6, 4), (4, 6), (6, 9), (9, 13), (13, 20), (20, 60)):
        for nm, k in (("single", single), ("bundle", ~single)):
            q = k & (d >= lo) & (d < hi)
            if q.sum() > 5: print(f"{lo}-{hi} nm {nm} n {q.sum()} bias {np.median(e[q]):+.3f} mean {e[q].mean():+.3f} mad-sd {1.4826*np.median(abs(e[q]-np.median(e[q]))):.3f} |e|>.2 {(abs(e[q])>.2).mean():.2f} declared {np.median(A[q,7]):.3f} z>3 {(abs(e[q])>3*1.3*A[q,7].clip(.0154)).mean():.2f} n read {np.median(A[q,8]):.1f} true {np.median(A[q,4]):.0f} tubes wrong as bundle {(A[q,8].round()>1).mean():.2f}")
    print("CHECK DONE")
