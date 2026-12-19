"""i1: offline dark-body rod measurement on tile 0 at working defocus (seeds with pickles h1_*.pkl).
For every detected dark bar: width at several depth fractions and moment width, vs the truth of the nearest true particle."""
import sys, pickle, math
import numpy as np
from scipy import ndimage as ndi

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
n = 1024


def load(seed):
    D = pickle.load(open(LAB + "h1_%d.pkl" % seed, "rb"))
    res = D["res"]; M = np.array(res["image_to_stage"]); pxn = res["pixel_nm"]
    x0, y0 = res["x0y0"]
    T = D["T"]
    for p in T:
        v = np.array([p["x"] - x0 * 1e9, p["y"] - y0 * 1e9])
        p["pix"] = v @ np.linalg.inv(M) / pxn + (n - 1) / 2
        p["asp"] = p["size"]["L"] / p["size"]["d"] if "L" in p["size"] else 1.0
    return D, T, pxn


def bars(x, pxn, k=4.0, depth=0.15, minpx=8):
    s = ndi.gaussian_filter(x, 1.0)
    r = s - ndi.gaussian_filter(s, 15)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    lab, nl = ndi.label(ndi.binary_closing(r < -k * sig, iterations=1))
    out = []
    for i, ss in enumerate(ndi.find_objects(lab), start=1):
        ra, rb = max(ss[0].start - 6, 0), min(ss[0].stop + 6, n)
        ca, cb = max(ss[1].start - 6, 0), min(ss[1].stop + 6, n)
        sub = lab[ra:rb, ca:cb] == i
        if sub.sum() < minpx:
            continue
        rs = r[ra:rb, ca:cb]
        v = float(np.percentile(rs[sub], 20))
        res = {}
        for fr in (0.15, 0.3, 0.5):
            l2, _ = ndi.label(rs < fr * v)
            ids = np.unique(l2[sub]); ids = ids[ids > 0]
            if ids.size == 0:
                res[fr] = None; continue
            m3 = np.isin(l2, ids)
            rr, cc = np.nonzero(m3); rr = rr + ra; cc = cc + ca
            if rr.min() <= 1 or cc.min() <= 1 or rr.max() >= n - 2 or cc.max() >= n - 2:
                res[fr] = None; continue
            r0, c0 = rr.mean(), cc.mean()
            ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([rr - r0, cc - c0]))))[::-1]
            res[fr] = (r0, c0, math.sqrt(12 * max(ev[0], 1e-6)) * pxn, math.sqrt(12 * max(ev[1], 1e-6)) * pxn, m3.sum())
        if res[0.15] is None:
            continue
        out.append((res, v / sig))
    return out


if __name__ == "__main__":
    for seed in [int(a) for a in sys.argv[1:]]:
        D, T, pxn = load(seed)
        x = D["preps"][0].astype(float)
        B = bars(x, pxn)
        print("seed", seed, D["params"], "bars", len(B))
        P = np.array([p["pix"] for p in T]);
        rows = []
        for res, dep in B:
            r0, c0 = res[0.15][0], res[0.15][1]
            dist = np.hypot(P[:, 0] - r0, P[:, 1] - c0) * pxn
            j = int(np.argmin(dist))
            p = T[j]
            if dist[j] > 20:
                rows.append((None, dep, res)); continue
            rows.append((p, dep, res))
        rod_rows = [(p, dep, res) for p, dep, res in rows if p is not None and p["shape"] == "rod"]
        print("  matched to rods:", len(rod_rows), "matched to other:", sum(1 for p, _, _ in rows if p is not None and p["shape"] != "rod"), "unmatched:", sum(1 for p, _, _ in rows if p is None))
        print("  true particles by shape in image:", {s: sum(1 for p in T if p["shape"] == s and 10 < p["pix"][0] < n - 10 and 10 < p["pix"][1] < n - 10) for s in set(q["shape"] for q in T)})
        for fr in (0.15, 0.3, 0.5):
            Wm = np.array([res[fr][3] if res[fr] else np.nan for p, dep, res in rod_rows])
            Lm = np.array([res[fr][2] if res[fr] else np.nan for p, dep, res in rod_rows])
            Wt = np.array([p["size"]["d"] for p, _, _ in rod_rows]); Lt = np.array([p["size"]["L"] for p, _, _ in rod_rows])
            ok = ~np.isnan(Wm)
            print("  frac %.2f: W/d_true median %.3f (IQR %.3f-%.3f); W-d median %.1f nm; L/L_true median %.3f (IQR %.3f-%.3f)" % (
                fr, np.median(Wm[ok] / Wt[ok]), *np.percentile(Wm[ok] / Wt[ok], [25, 75]), np.median(Wm[ok] - Wt[ok]),
                np.median(Lm[ok] / Lt[ok]), *np.percentile(Lm[ok] / Lt[ok], [25, 75])))
        # how many true wanted rods are found at all
        lo, hi = D["params"]["size_nm"]; a0, a1 = D["params"]["aspect"]
        want = [p for p in T if lo <= p["eqd"] <= hi and a0 <= p["asp"] <= a1 and 10 < p["pix"][0] < n - 10 and 10 < p["pix"][1] < n - 10]
        got = 0
        for p in want:
            for res, dep in B:
                if math.hypot(res[0.15][0] - p["pix"][0], res[0.15][1] - p["pix"][1]) * pxn < 20:
                    got += 1; break
        print("  wanted in tile:", len(want), "with a bar within 20 nm:", got)
        print("  sample wanted truths (d,L):", [(round(p["size"]["d"], 1), round(p["size"]["L"], 1)) for p in want[:8]])
