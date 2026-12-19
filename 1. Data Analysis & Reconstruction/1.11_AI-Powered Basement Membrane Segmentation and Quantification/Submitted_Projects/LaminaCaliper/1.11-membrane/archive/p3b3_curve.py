"""P3b3: extract the membrane as long smooth curves from the probability map (no component deletion).

  python p3b3_curve.py                                  # all 5 TRAIN images, leave-one-image-out
  python p3b3_curve.py --only "TEM 17" --out DIR        # smoke run: builds paths for one image, no fitting

Criteria, grid and definitions: results/p3b_curve/p3b3_criteria.json (written before the first run).
Every threshold is fitted on the other 4 images and applied to the 5th. TEST is never loaded.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.draw import line as draw_line
from skimage.morphology import skeletonize

import detector_v5_rf as C
import metric_v2 as M
from profile_check import trace_segments

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results" / "p3_v6"
OUT = ROOT / "results" / "p3b_curve"
FIG = ROOT / "results" / "figures_final" / "13c_curve.png"
SEED = 0
TOL_NM = 50
RIDGE_SIGMA_NM = 40
BAND_NM = (150, 500)
EXTRACT = [(e, t) for e in ("skel", "ridge") for t in (0.5, 0.9, 0.99)]
JOINS = [(g, a) for g in (100, 300) for a in (30, 60)]
FILTERS = list(itertools.product((500, 1000, 1500, 2000, 3000), (np.inf, 8, 5, 3, 2), (0, 0.99, 0.999),
                                 (0, 0.25, 0.5, 0.75, 1.0)))
S8 = np.ones((3, 3))


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "[P3B3]", *a, flush=True)


# ---------------------------------------------------------------- candidates
def load(name):
    assert name in C.TRAIN, f"{name} is not a TRAIN image"
    img, mask, px = C.load_native(name)
    img5, m5, p5 = C.to5(img, mask, px)
    prob = np.load(P3 / f"oof_plain_{name.replace(' ', '_')}.npy")
    assert prob.shape == m5.shape
    before = C.clean(prob >= 0.9, p5)
    gt = M.skel(m5, p5)
    gt_pts = np.argwhere(gt)
    return dict(name=name, px_native=px, img=img5.astype(float), mask=m5, p5=p5, prob=prob, before=before, gt=gt,
                gt_pts=gt_pts, d_gt=ndi.distance_transform_edt(~gt) * p5,
                grad2=ndi.gaussian_gradient_magnitude(img5.astype(float), 2) ** 2, std=float(img5.std()))


def ridge_pixels(prob, t, p5):
    """Ridge of the smoothed logit: local maximum across the direction of strongest negative curvature."""
    q = np.clip(prob.astype(float), 1e-6, 1 - 1e-6)
    z = np.log(q / (1 - q))
    s = RIDGE_SIGMA_NM / p5
    G = ndi.gaussian_filter(z, s)
    hrr = ndi.gaussian_filter(z, s, order=(2, 0))
    hcc = ndi.gaussian_filter(z, s, order=(0, 2))
    hrc = ndi.gaussian_filter(z, s, order=(1, 1))
    lam = (hrr + hcc) / 2 - np.sqrt(((hrr - hcc) / 2) ** 2 + hrc ** 2)
    nr, nc = hrc, lam - hrr                               # eigenvector of the smaller eigenvalue
    flat = np.hypot(nr, nc) < 1e-12
    nr, nc = np.where(flat, (hrr <= hcc) * 1.0, nr), np.where(flat, (hrr > hcc) * 1.0, nc)
    norm = np.hypot(nr, nc)
    nr, nc = nr / norm, nc / norm
    rr, cc = np.nonzero((prob >= t) & (lam < 0))
    keep = np.ones(len(rr), bool)
    for sgn in (1, -1):
        side = ndi.map_coordinates(G, [rr + sgn * nr[rr, cc], cc + sgn * nc[rr, cc]], order=1, mode="nearest")
        keep &= G[rr, cc] >= side
    out = np.zeros(prob.shape, bool)
    out[rr[keep], cc[keep]] = True
    return out


def segments_of(d, extractor, t):
    if extractor == "skel":
        sk = skeletonize(d["prob"] >= t)
    else:
        sk = skeletonize(ndi.binary_dilation(ridge_pixels(d["prob"], t, d["p5"]), structure=S8))
    return trace_segments(sk)[0]


def outward(seg, end, p5):
    """Unit vector pointing out of the segment at end 0 or 1, from about 100 nm inside."""
    k = min(len(seg) - 1, max(1, int(round(100 / p5))))
    a, b = (seg[0], seg[k]) if end == 0 else (seg[-1], seg[-1 - k])
    v = (a - b).astype(float)
    return v / (np.linalg.norm(v) + 1e-12)


def join(segments, p5, gap_nm, angle_deg):
    """Link segment ends that continue one another; return ordered pixel paths."""
    n = len(segments)
    if n == 0:
        return []
    ends = np.array([s[0 if e == 0 else -1] for s in segments for e in (0, 1)], float)
    vec = np.array([outward(s, e, p5) for s in segments for e in (0, 1)])
    r = gap_nm / p5
    from scipy.spatial import cKDTree
    cand = []
    lim = np.radians(angle_deg)
    for i, j in cKDTree(ends).query_pairs(r):
        if i // 2 == j // 2:
            continue
        turn = np.arccos(np.clip(-vec[i] @ vec[j], -1, 1))
        w = ends[j] - ends[i]
        dist = np.linalg.norm(w)
        off = 0.0 if dist <= 6 else max(np.arccos(np.clip(vec[i] @ w / dist, -1, 1)),
                                        np.arccos(np.clip(-vec[j] @ w / dist, -1, 1)))
        if turn <= lim and off <= lim:
            cand.append((turn + off + dist / r, i, j))
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    link = {}
    for _, i, j in sorted(cand):
        if i in link or j in link or find(i // 2) == find(j // 2):
            continue
        link[i], link[j] = j, i
        parent[find(i // 2)] = find(j // 2)
    paths, used = [], set()
    for start in range(2 * n):
        if start in link or start // 2 in used:
            continue
        parts, end = [], start
        while True:
            s, e = end // 2, end % 2
            used.add(s)
            parts.append(segments[s] if e == 0 else segments[s][::-1])
            other = 2 * s + (1 - e)
            if other not in link:
                break
            end = link[other]
        paths.append(np.vstack(parts))
    return paths


def resample(path, step_px):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    t = np.arange(0, s[-1] + 1e-9, step_px)
    return np.c_[np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])], float(s[-1])


def draw(path, shape):
    rr, cc = [], []
    for (r0, c0), (r1, c1) in zip(path[:-1], path[1:]):
        r, c = draw_line(int(r0), int(c0), int(r1), int(c1))
        rr.append(r)
        cc.append(c)
    flat = np.unique(np.ravel_multi_index((np.concatenate(rr), np.concatenate(cc)), shape))
    return np.unravel_index(flat, shape)


def side_difference(d, smooth, step_px):
    """D: how different the tissue is on the two sides of the path."""
    p5, img = d["p5"], d["img"]
    pts = smooth[::max(1, int(round(50 / p5 / step_px)))]
    tang = np.gradient(smooth, axis=0)[::max(1, int(round(50 / p5 / step_px)))]
    nrm = np.c_[-tang[:, 1], tang[:, 0]]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    off = np.arange(BAND_NM[0], BAND_NM[1] + 1, 25) / p5
    stats = []
    for sgn in (1, -1):
        xy = pts[:, None, :] + sgn * off[None, :, None] * nrm[:, None, :]
        r, c = np.round(xy[..., 0]).astype(int).ravel(), np.round(xy[..., 1]).astype(int).ravel()
        ok = (r >= 0) & (r < img.shape[0]) & (c >= 0) & (c < img.shape[1])
        if ok.sum() < 20:
            return 0.0, {}
        v = img[r[ok], c[ok]]
        stats.append((v.mean(), v.std() + 1e-6, d["grad2"][r[ok], c[ok]].mean() + 1e-6))
    (m1, s1, g1), (m2, s2, g2) = stats
    parts = dict(d_mean=abs(m1 - m2) / d["std"], d_std=abs(np.log(s1 / s2)), d_grad=abs(np.log(g1 / g2)))
    return float(sum(parts.values())), parts


def describe(d, paths):
    """Features of every path long enough to count, plus what the fast score needs."""
    from scipy.spatial import cKDTree
    p5 = d["p5"]
    tree = cKDTree(d["gt_pts"])
    out = []
    for path in paths:
        if len(path) < 3:
            continue
        step_px = 10 / p5
        dense, _ = resample(path, step_px)
        if len(dense) < 3:
            continue
        smooth = np.c_[[ndi.gaussian_filter1d(dense[:, i], 50 / p5 / step_px, mode="nearest") for i in (0, 1)]].T
        coarse, length_px = resample(smooth, 100 / p5)
        length = float(np.hypot(*np.diff(dense, axis=0).T).sum() * p5)
        if length < 500:
            continue
        h = np.unwrap(np.arctan2(*np.diff(coarse, axis=0).T))
        curv = float(np.abs(np.diff(h)).sum() / (len(h) * 0.1)) if len(h) > 1 else 0.0
        rr, cc = draw(path, d["prob"].shape)
        D, parts = side_difference(d, smooth, step_px)
        near = tree.query_ball_point(np.c_[rr, cc], TOL_NM / p5)
        covered = np.unique(np.fromiter(itertools.chain.from_iterable(near), int))
        hit = d["d_gt"][rr, cc] <= TOL_NM
        out.append(dict(rr=rr, cc=cc, length=length, curv=curv, prob=float(d["prob"][rr, cc].mean()), D=D,
                        n=len(rr), n_hit=int(hit.sum()), covered=covered, **parts))
    return out


# ---------------------------------------------------------------- fast score and fitting
def score_grid(d, paths):
    """F1@50 of every filter setting, from per-path counts (same definition as metric_v2)."""
    n_gt = len(d["gt_pts"])
    F = np.zeros(len(FILTERS))
    if not paths:
        return F
    L = np.array([p["length"] for p in paths])
    K = np.array([p["curv"] for p in paths])
    Pm = np.array([p["prob"] for p in paths])
    D = np.array([p["D"] for p in paths])
    n = np.array([p["n"] for p in paths])
    h = np.array([p["n_hit"] for p in paths])
    cov = np.zeros((len(paths), n_gt), bool)
    for i, p in enumerate(paths):
        cov[i, p["covered"]] = True
    cache = {}
    for k, (lmin, kmax, pmin, dmin) in enumerate(FILTERS):
        keep = (L >= lmin) & (K <= kmax) & (Pm >= pmin) & (D >= dmin)
        key = keep.tobytes()
        if key not in cache:
            if keep.any():
                prec = h[keep].sum() / n[keep].sum()
                rec = cov[keep].any(0).mean()
                cache[key] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            else:
                cache[key] = 0.0
        F[k] = cache[key]
    return F


def render(shape, paths):
    m = np.zeros(shape, bool)
    for p in paths:
        m[p["rr"], p["cc"]] = True
    return ndi.binary_dilation(m, iterations=2)


def exact(d, pred):
    f = M.centreline_f1(pred, d["mask"], d["p5"], TOL_NM)
    return (float(np.nan_to_num(f["f1"])), float(np.nan_to_num(f["recall"])), float(np.nan_to_num(f["precision"])))


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return np.nan
    neg = np.sort(neg)
    return float((np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")).mean() / (2 * len(neg)))


# ---------------------------------------------------------------- figure
def figure(data, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    blue, aqua = "#257de0", "#00b894"
    fig, ax = plt.subplots(2, 5, figsize=(25, 12.4), facecolor="white")
    for j, (d, r) in enumerate(zip(data, results)):
        for i, (m, lab, f1, rec) in enumerate(((d["before"], "before", r["f1_before"], r["recall_before"]),
                                              (r["after_mask"], "after", r["f1_after"], r["recall_after"]))):
            rgb = np.repeat(np.clip(d["img"] / 255, 0, 1)[..., None], 3, axis=2)
            shown = ndi.binary_dilation(m, iterations=2) if i else m
            rgb[shown] = 0.4 * rgb[shown] + 0.6 * np.array(to_rgb(aqua))
            rgb[d["mask"]] = 0.45 * rgb[d["mask"]] + 0.55 * np.array(to_rgb(blue))
            a = ax[i, j]
            a.imshow(rgb, interpolation="antialiased")
            a.set_axis_off()
            a.set_title(f"{d['name']} ({d['px_native']:.2f} nm/px), {lab}\nF1 {f1:.2f}, recall {rec:.2f}", fontsize=13)
    fig.legend(handles=[Patch(color=blue, label="annotated by expert"), Patch(color=aqua, label="prediction / extracted curves")],
               loc="lower center", ncol=2, frameon=False, fontsize=14)
    fig.suptitle("Curve extraction, TRAIN images; thresholds for each image fitted on the other four", fontsize=16)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.89, bottom=0.05, wspace=0.03, hspace=0.16)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="one TRAIN image (smoke run: no fitting)")
    ap.add_argument("--out", help="output directory (required with --only)")
    args = ap.parse_args()
    assert not args.only or args.out, "--only needs --out"
    out = Path(args.out) if args.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    crit_path = OUT / "p3b3_criteria.json"
    crit = json.load(open(crit_path))
    assert crit["written_before_running"], "criteria must exist first"
    np.random.seed(SEED)
    images = [args.only] if args.only else C.TRAIN
    log("start; args", sys.argv[1:], "seed", SEED, "images", images,
        f"{len(EXTRACT)} extractors x {len(JOINS)} joins x {len(FILTERS)} filters")

    data, paths, scores = [], [], []
    for name in images:
        d = load(name)
        data.append(d)
        per, sc = {}, []
        for e, t in EXTRACT:
            segs = segments_of(d, e, t)
            for g, a in JOINS:
                per[(e, t, g, a)] = describe(d, join(segs, d["p5"], g, a))
                sc.append(score_grid(d, per[(e, t, g, a)]))
            log(f"{name}: {e} t={t}: {len(segs)} segments, {len(per[(e, t, JOINS[0][0], JOINS[0][1])])} paths >= 500 nm")
        paths.append(per)
        scores.append(np.array(sc))                       # (extract x join, filters)
    S = np.array(scores)
    configs = [(e, t, g, a) for (e, t), (g, a) in itertools.product(EXTRACT, JOINS)]
    if args.only:
        log(f"smoke: best setting on {args.only} itself F1 {S.max():.3f} (not a result: no held-out image)")
        return

    rows, results, segrows = [], [], []
    for i, d in enumerate(data):
        train = [k for k in range(len(data)) if k != i]
        assert i not in train
        mean = S[train].mean(0)
        c, f = np.unravel_index(np.argmax(mean), mean.shape)   # first maximum = least aggressive
        e, t, g, a = configs[c]
        lmin, kmax, pmin, dmin = FILTERS[f]
        cand = paths[i][configs[c]]
        kept = [p for p in cand if p["length"] >= lmin and p["curv"] <= kmax and p["prob"] >= pmin and p["D"] >= dmin]
        after = render(d["prob"].shape, kept)
        f0, r0, p0 = exact(d, d["before"])
        f1, r1, p1 = exact(d, after)
        on = np.array([p["n_hit"] / p["n"] >= 0.5 for p in cand], bool)
        is_kept = np.array([any(p is q for q in kept) for p in cand], bool)
        D = np.array([p["D"] for p in cand])
        row = dict(image=d["name"], px_nm_native=round(d["px_native"], 3), f1_before=f0, recall_before=r0,
                   precision_before=p0, f1_after=f1, recall_after=r1, precision_after=p1, f1_change=f1 - f0,
                   recall_change=r1 - r0, extractor=e, t=t, gap_nm=g, angle_deg=a, min_len_nm=lmin,
                   max_curv=kmax, min_prob=pmin, min_D=dmin, fit_mean_f1_other4=float(mean[c, f]),
                   fitted_on=" ".join(data[k]["name"] for k in train), fast_score_heldout=float(S[i, c, f]),
                   n_paths=len(cand), n_kept=int(is_kept.sum()), n_on_annotation=int(on.sum()),
                   D_median_kept=float(np.median(D[is_kept])) if is_kept.any() else np.nan,
                   D_median_rejected=float(np.median(D[~is_kept])) if (~is_kept).any() else np.nan,
                   D_median_on=float(np.median(D[on])) if on.any() else np.nan,
                   D_median_off=float(np.median(D[~on])) if (~on).any() else np.nan,
                   D_auc_on_vs_off=auc(D[on], D[~on]))
        for part in ("d_mean", "d_std", "d_grad"):
            v = np.array([p.get(part, 0.0) for p in cand])
            row[f"auc_{part}"] = auc(v[on], v[~on])
        rows.append(row)
        results.append(dict(row, after_mask=after))
        segrows += [dict(image=d["name"], length_nm=p["length"], curv=p["curv"], prob=p["prob"], D=p["D"],
                         d_mean=p.get("d_mean"), d_std=p.get("d_std"), d_grad=p.get("d_grad"),
                         on_annotation=bool(o), kept=bool(k)) for p, o, k in zip(cand, on, is_kept)]
        np.save(out / f"curve_{d['name'].replace(' ', '_')}.npy", after)
        log(f"held out {d['name']}: {e} t={t} gap={g} angle={a} L>={lmin} K<={kmax} P>={pmin} D>={dmin}; "
            f"F1 {f0:.3f} -> {f1:.3f}, recall {r0:.3f} -> {r1:.3f} (fit on other 4: {mean[c, f]:.3f})")

    T = pd.DataFrame(rows)
    T.to_csv(out / "curve.csv", index=False, float_format="%.5g")
    pd.DataFrame(segrows).to_csv(out / "segments.csv", index=False, float_format="%.5g")
    figure(data, results, FIG)

    counted = np.where(T.recall_change < -0.05, np.minimum(T.f1_before, T.f1_after), T.f1_after)
    grp = lambda col: {"3.38": float(T[T.px_nm_native < 4.5][col].mean()), "5.51": float(T[T.px_nm_native > 4.5][col].mean())}
    crit["results"] = {
        "filled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mean_f1_before": round(float(T.f1_before.mean()), 4), "mean_f1_after": round(float(T.f1_after.mean()), 4),
        "mean_f1_after_counted": round(float(counted.mean()), 4),
        "group_means_before": grp("f1_before"), "group_means_after": grp("f1_after"),
        "G1": "PASS" if counted.mean() >= 0.476 else "FAIL",
        "G2": "PASS" if (T.f1_change >= -0.05).all() else "FAIL",
        "G2_change_per_image": dict(zip(T.image, T.f1_change.round(3))),
        "G3_recall_before_after": {r.image: [round(r.recall_before, 3), round(r.recall_after, 3)] for r in T.itertuples()},
        "G4_fitted_per_fold": json.loads(T[["image", "extractor", "t", "gap_nm", "angle_deg", "min_len_nm", "max_curv",
                                            "min_prob", "min_D"]].astype({"max_curv": str}).to_json(orient="records")),
        "G5_D_auc_on_vs_off": dict(zip(T.image, T.D_auc_on_vs_off.round(3))),
        "G5_D_median_kept_rejected": {r.image: [round(r.D_median_kept, 3), round(r.D_median_rejected, 3)] for r in T.itertuples()}}
    json.dump(crit, open(crit_path, "w"), indent=1)
    log("end; files written:", out / "curve.csv", out / "segments.csv", out / "curve_TEM_*.npy", FIG, crit_path)


if __name__ == "__main__":
    main()
