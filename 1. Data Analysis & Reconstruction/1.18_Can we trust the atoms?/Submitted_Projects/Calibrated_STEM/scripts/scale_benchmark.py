"""Procedural benchmark for label-free scale estimation (POST-HOC, declared).

Generates STEM-like images of lattices with and without a basis — square, hexagonal,
rectangular, honeycomb, two-sublattice perovskite-like [001] and dumbbell lattices — with random
rotation, nearest-column spacing 4-40 px, probe width, dose, background ramp and vacuum regions,
and known column positions. Compares estimators of the nearest-column distance:

* ``period``: frozen spectral-period estimator (scale.dominant_period)
* ``acf``: post-hoc 2-D autocorrelation estimator (scale.column_spacing)

Also checks both on ParticleLocSeg ladder *validation* images (references allowed there).
No Wei data are read. Output: outputs/scale_benchmark.json
"""

import json

import numpy as np
from scipy.spatial import cKDTree

from trustatoms.data import ROOT, load_split
from trustatoms.scale import column_spacing, column_spacing_peaks, dominant_period

KINDS = ["square", "hexagonal", "rectangular", "honeycomb", "perovskite", "dumbbell"]


def lattice(kind, rng):
    """Unit cell vectors (in units of the nearest-column distance) and basis (pos, weight)."""
    if kind == "square":
        return np.array([[1, 0], [0, 1.0]]), [((0, 0), 1.0)]
    if kind == "hexagonal":
        return np.array([[1, 0], [0.5, np.sqrt(3) / 2]]), [((0, 0), 1.0)]
    if kind == "rectangular":
        return np.array([[1, 0], [0, rng.uniform(1.3, 1.8)]]), [((0, 0), 1.0)]
    if kind == "honeycomb":  # NN = a/sqrt(3) -> a = sqrt(3)
        a = np.sqrt(3)
        A = np.array([[a, 0], [a / 2, a * np.sqrt(3) / 2]])
        return A, [((0, 0), 1.0), ((A[0] + A[1]) / 3, rng.uniform(0.5, 1.0))]
    if kind == "perovskite":  # A corners, B centre (weaker): NN = a/sqrt(2)
        a = np.sqrt(2)
        return np.array([[a, 0], [0, a]]), [((0, 0), 1.0), ((a / 2, a / 2), rng.uniform(0.25, 0.7))]
    if kind == "dumbbell":  # pairs separated by 1 (NN) in a cell of 2.2-3.2 NN
        a = rng.uniform(2.2, 3.2)
        b = a * rng.uniform(1.2, 1.7)
        return np.array([[a, 0], [0, b]]), [((0, 0), 1.0), ((0, 1.0), rng.uniform(0.4, 1.0))]
    raise KeyError(kind)


def simulate(kind, rng, size=None):
    size = size or int(rng.choice([256, 384, 512]))
    nn = float(np.exp(rng.uniform(np.log(4), np.log(40))))
    A, basis = lattice(kind, rng)
    th = rng.uniform(0, np.pi)
    Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    A = A @ Rm.T * nn
    n = int(size / np.min(np.linalg.norm(A, axis=1))) + 4
    ij = np.stack(np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1)), -1).reshape(-1, 2)
    off = rng.uniform(0, size, 2)
    pts, wts = [], []
    for p, wgt in basis:
        q = ij @ A + (np.asarray(p, float) @ Rm.T) * nn + off
        pts.append(q)
        wts.append(np.full(len(q), wgt))
    pts, wts = np.concatenate(pts), np.concatenate(wts)
    m = (pts[:, 0] > -5) & (pts[:, 0] < size + 5) & (pts[:, 1] > -5) & (pts[:, 1] < size + 5)
    pts, wts = pts[m], wts[m]
    if rng.random() < 0.35:  # particle on vacuum / amorphous support: keep a half-plane
        nvec = rng.normal(size=2)
        nvec /= np.linalg.norm(nvec)
        keep = (pts - size / 2) @ nvec < rng.uniform(-0.2, 0.3) * size
        pts, wts = pts[keep], wts[keep]
    sig = nn * rng.uniform(0.15, 0.35)
    peak = float(np.exp(rng.uniform(np.log(1.5), np.log(150))))
    img = np.zeros((size, size))
    yy, xx = np.mgrid[0:size, 0:size]
    r = int(np.ceil(4 * sig))
    for (x, y), wgt in zip(pts, wts):
        x0, x1 = max(0, int(x) - r), min(size, int(x) + r + 2)
        y0, y1 = max(0, int(y) - r), min(size, int(y) + r + 2)
        if x0 >= x1 or y0 >= y1:
            continue
        img[y0:y1, x0:x1] += wgt * np.exp(-((xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2) / (2 * sig**2))
    ramp = rng.uniform(0, 0.3) * (xx / size) + rng.uniform(0, 0.2)
    lam = peak * (img + ramp)
    obs = rng.poisson(lam).astype(float) + rng.normal(0, rng.uniform(0, 1.0), lam.shape)
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < size) & (pts[:, 1] >= 0) & (pts[:, 1] < size)
    p_in = pts[inside]
    true_nn = float(np.median(cKDTree(p_in).query(p_in, 2)[0][:, 1])) if len(p_in) > 2 else nn
    return obs, true_nn, {"kind": kind, "nn": nn, "sigma": sig, "peak": peak, "size": size}


def summarise(rows, key):
    r = np.array([x[key] / x["true_nn"] for x in rows])
    ok = (r > 0.8) & (r < 1.25)
    return {"n": len(rows), "frac_ok": float(ok.mean()), "median_ratio": float(np.median(r)),
            "frac_too_large": float((r >= 1.25).mean()), "frac_too_small": float((r <= 0.8).mean())}


def main(n_per_kind=50, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for kind in KINDS:
        for _ in range(n_per_kind):
            img, true_nn, meta = simulate(kind, rng)
            meta.update(true_nn=true_nn, period=dominant_period(img), acf=column_spacing(img), peaks=column_spacing_peaks(img))
            rows.append(meta)
    out = {"procedural": {}, "particlelocseg_validation": {}}
    for kind in KINDS + ["all"]:
        rr = [x for x in rows if kind in ("all", x["kind"])]
        out["procedural"][kind] = {k: summarise(rr, k) for k in ("period", "acf", "peaks")}
    lowdose = [x for x in rows if x["peak"] < 5]
    out["procedural"]["low_dose_peak<5"] = {k: summarise(lowdose, k) for k in ("period", "acf", "peaks")}
    # ParticleLocSeg validation (allowed): every 4th image
    vrows = []
    for i, (r, im, ref) in enumerate(load_split("ladder-all", "validation")):
        if i % 4 or len(ref) < 3:
            continue
        vrows.append({"true_nn": float(np.median(cKDTree(ref).query(ref, 2)[0][:, 1])),
                      "period": dominant_period(im), "acf": column_spacing(im), "peaks": column_spacing_peaks(im)})
    out["particlelocseg_validation"] = {k: summarise(vrows, k) for k in ("period", "acf", "peaks")}
    (ROOT / "outputs" / "scale_benchmark.json").write_text(json.dumps(out, indent=1))
    for k, v in out["procedural"].items():
        print(f"{k:16s} period ok {v['period']['frac_ok']:.2f} (med {v['period']['median_ratio']:.2f}) | "
              f"acf ok {v['acf']['frac_ok']:.2f} | peaks ok {v['peaks']['frac_ok']:.2f} (med {v['peaks']['median_ratio']:.2f}, small {v['peaks']['frac_too_small']:.2f}, large {v['peaks']['frac_too_large']:.2f})")
    v = out["particlelocseg_validation"]
    print(f"PLS validation   period ok {v['period']['frac_ok']:.2f} | acf ok {v['acf']['frac_ok']:.2f} | peaks ok {v['peaks']['frac_ok']:.2f} (n={v['acf']['n']})")


if __name__ == "__main__":
    main()
