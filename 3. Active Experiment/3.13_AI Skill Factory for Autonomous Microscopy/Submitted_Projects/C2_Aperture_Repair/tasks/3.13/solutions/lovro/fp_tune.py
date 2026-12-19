"""Dev: segment particles in a find_particles frame and compare size/shape estimates with the truth."""
import numpy as np, json, sys
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

def segment(im, px_nm, thr=0.06, min_area_nm2=40.0):
    r = im / ndi.gaussian_filter(im, 150 / px_nm) - 1
    rs = ndi.gaussian_filter(r, 0.8)
    mask = rs < -thr
    mask = ndi.binary_opening(mask, iterations=1)
    lab, n = ndi.label(mask)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None: continue
        w = lab[sl] == i
        A = w.sum() * px_nm ** 2
        if A < min_area_nm2: continue
        ys, xs = np.nonzero(w); ys = ys + sl[0].start; xs = xs + sl[1].start
        cy, cx = ys.mean(), xs.mean()
        cov = np.cov(np.c_[xs, ys].T) if len(xs) > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        major, minor = 4 * np.sqrt(max(ev[0], 1e-6)) * px_nm, 4 * np.sqrt(max(ev[1], 1e-6)) * px_nm
        dark = float(-r[ys, xs].mean())
        out.append(dict(row=cy, col=cx, area=A, major=major, minor=minor, ar=major / max(minor, 1e-6), dark=dark))
    return out

def d_eq(p):
    """volume-equivalent diameter from the projection, by class"""
    if p["cls"] == "rod":
        d = p["minor"]; L = max(p["major"], d)
        return (1.5 * d * d * L) ** (1 / 3)
    if p["cls"] == "cube":
        return 1.2407 * np.sqrt(p["area"])
    return 2 * np.sqrt(p["area"] / np.pi)

def classify(p):
    if p["ar"] >= 2.0: return "rod"
    return "sphere" if p["dark"] > 0.35 else "cube"

if __name__ == "__main__":
    f = sys.argv[1]; th = np.radians(float(sys.argv[2]))
    d = np.load(f); im = d["im"].astype(float); px = float(d["px"]) * 1e9; c = d["centre"]; n = im.shape[0]
    P = json.loads(str(d["P"]))
    X = np.array([[p["x_nm"], p["y_nm"]] for p in P])
    dx, dy = (X[:, 0] - c[0]) / px, (X[:, 1] - c[1]) / px
    u = np.cos(th) * dx - np.sin(th) * dy; v = np.sin(th) * dx + np.cos(th) * dy
    T = np.c_[n / 2 - v, n / 2 + u]
    S = segment(im, px)
    S = [s for s in S if 400 < s["row"] < n - 400 and 400 < s["col"] < n - 400]
    tree = cKDTree(T)
    rows = []
    for s in S:
        dd, j = tree.query([s["row"], s["col"]])
        if dd * px < 0.5 * P[j]["equivalent_diameter_nm"] + 5:
            rows.append((s, P[j]))
    print("segments", len(S), "matched", len(rows))
    import collections
    for pop in ("MgO cube", "Au sphere", "ZnO rod"):
        sub = [(s, p) for s, p in rows if p["population"] == pop]
        if not sub: continue
        ar = np.array([s["ar"] for s, _ in sub]); dk = np.array([s["dark"] for s, _ in sub])
        print(f"{pop:10s} n={len(sub)} ar {np.percentile(ar,[10,50,90]).round(2)} dark {np.percentile(dk,[10,50,90]).round(3)} "
              f"sqrtA/deq {np.median([np.sqrt(s['area'])/p['equivalent_diameter_nm'] for s,p in sub]):.2f} minor/deq {np.median([s['minor']/p['equivalent_diameter_nm'] for s,p in sub]):.2f}")
    inside = ((T[:, 0] > 400) & (T[:, 0] < n - 400) & (T[:, 1] > 400) & (T[:, 1] < n - 400))
    print("truth inside", inside.sum(), collections.Counter(P[i]["population"] for i in np.nonzero(inside)[0]))
