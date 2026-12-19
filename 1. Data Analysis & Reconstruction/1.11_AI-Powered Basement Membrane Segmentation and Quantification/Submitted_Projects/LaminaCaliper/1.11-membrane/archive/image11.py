"""What makes TEM 11 different? Same measurements on all 5 TRAIN images. Description only, nothing is fitted.

  python image11.py

Definitions and outlier rule: results/p3b_curve2/image11_criteria.json (written before the run). TEST is never loaded.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

import p3b3_curve as P3B
import p3b4_curve as Q
import separation as sep

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "p3b_curve2"
FIG = ROOT / "results" / "figures_final" / "19_image11.png"
IMAGES = Q.IMAGES
FOCUS = "TEM 11"
COMMON = ("ridge", 0.9, 100, 30)
FOLD11 = ("ridge", 0.5, 100, 30)
S8 = np.ones((3, 3))


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "[IMG11]", *a, flush=True)


def med_iqr(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan
    return float(np.median(v)), float(np.percentile(v, 75) - np.percentile(v, 25))


def measure_image(name):
    d = P3B.load(name)
    img, mask, px = P3B.C.load_native(name)
    m, paths = {}, {}
    fam = lambda f, k, v: m.__setitem__((f, k), float(v))

    # image
    tile = int(round(1000 / px))
    tiles = [img[r:r + tile, c:c + tile] for r in range(0, img.shape[0] - tile + 1, tile)
             for c in range(0, img.shape[1] - tile + 1, tile)]
    local = [t.std() / max(t.mean(), 1) for t in tiles]
    noise = sep.noise_px(img)
    p5_95 = np.percentile(img, 95) - np.percentile(img, 5)
    fam("image", "contrast std/mean", img.std() / img.mean())
    fam("image", "grey range p95-p5", p5_95)
    for k, v in zip(("local contrast, median", "local contrast, IQR"), med_iqr(local)):
        fam("image", k, v)
    fam("image", "noise, native px (grey)", noise)
    fam("image", "noise, 5.51 nm grid (grey)", sep.noise_px(d["img"]))
    fam("image", "noise / grey range", noise / p5_95)

    # membrane darkness, per 1 um of annotated centreline
    sk = skeletonize(mask)
    dist_out = ndi.distance_transform_edt(~mask) * px
    ring = (dist_out >= 100) & (dist_out <= 400)
    pts = np.argwhere(sk)
    cells = {}
    for p in pts:
        cells.setdefault((p[0] // tile, p[1] // tile), []).append(p)
    dark, std = [], img.std()
    for (r, c), q in cells.items():
        if len(q) * px < 300:
            continue
        sl = (slice(r * tile, (r + 1) * tile), slice(c * tile, (c + 1) * tile))
        if mask[sl].any() and ring[sl].any():
            dark.append((img[sl][ring[sl]].mean() - img[sl][mask[sl]].mean()) / std)
    for k, v in zip(("darkness vs surroundings, median", "darkness vs surroundings, IQR"), med_iqr(dark)):
        fam("membrane", k, v)
    sep.RULE = "b"
    rows = sep.analyse_arrays(name, img, mask, px)[0]
    depth = [(r["depth_left"] + r["depth_right"]) / 2 / r["sigma"] for r in rows if r["readable"]]
    for k, v in zip(("dark-line depth / noise, median", "dark-line depth / noise, IQR"), med_iqr(depth)):
        fam("membrane", k, v)
    fam("membrane", "readable points %", 100 * np.mean([r["readable"] for r in rows]))

    # annotation
    lab, n = ndi.label(sk, structure=S8)
    plen = ndi.sum(sk, lab, np.arange(1, n + 1)) * px / 1000
    length = sk.sum() * px / 1000
    field = img.size * (px / 1000) ** 2
    fam("annotation", "length, um", length)
    fam("annotation", "length per um2, 1/um", length / field)
    fam("annotation", "share of image, %", 100 * mask.mean())
    fam("annotation", "pieces", n)
    fam("annotation", "piece length, median um", np.median(plen))
    comp = lab[pts[:, 0], pts[:, 1]]
    near = cKDTree(pts).query_ball_point(pts, 500 / px)
    fam("annotation", "another piece within 500 nm, % of length",
        100 * np.mean([np.any(comp[idx] != comp[i]) for i, idx in enumerate(near)]))

    # detector (no filter)
    on = d["prob"][d["gt"]]
    f1, rec, prec = P3B.exact(d, d["before"])
    fam("detector", "probability on annotation, median", np.median(on))
    fam("detector", "annotation with probability >= 0.9, %", 100 * np.mean(on >= 0.9))
    fam("detector", "no-filter F1", f1)
    fam("detector", "no-filter recall", rec)
    fam("detector", "no-filter precision", prec)
    fam("detector", "predicted area, % of image", 100 * d["before"].mean())

    # segments, two constructions applied to every image
    for label, (e, t, g, a) in (("common", COMMON), ("fold11", FOLD11)):
        segs = P3B.segments_of(d, e, t)
        P = Q.describe(d, P3B.join(segs, d["p5"], g, a))
        paths[label] = P
        L = np.array([p["length_um"] for p in P])
        y = np.array([p["label"] for p in P], bool)
        f = f"segments ({label})"
        fam(f, "raw segments", len(segs))
        fam(f, "raw segments per um2", len(segs) / field)
        fam(f, "paths >= 500 nm", len(P))
        for k, v in zip(("path length, median um", "path length, IQR um"), med_iqr(L)):
            fam(f, k, v)
        fam(f, "paths on annotation, % by count", 100 * y.mean())
        fam(f, "paths on annotation, % by length", 100 * L[y].sum() / L.sum())
        for cls, sel in (("membrane", y), ("other", ~y)):
            for feat in Q.FEATURES:
                v = [p[feat] for p, s in zip(P, sel) if s]
                fam(f"features ({label})", f"{cls} {feat}, median", np.median(v) if v else np.nan)
    log(name, "measured:", len(m), "numbers")
    return d, m, paths


def outliers(values):
    """values: one number per image. Returns for each image (is_outlier, gap / spread of the others)."""
    out = []
    for i, v in enumerate(values):
        others = np.delete(values, i)
        spread = others.max() - others.min()
        gap = v - others.max() if v > others.max() else (others.min() - v if v < others.min() else 0.0)
        ratio = gap / spread if spread > 0 else (np.inf if gap > 0 else 0.0)
        out.append((bool(ratio > 0.5), float(ratio)))
    return out


def fold11_scores(paths):
    """Scores of the SAVED TEM 11 fold model on TEM 11's paths (no fitting), with each feature's share."""
    r = pd.read_csv(OUT / "curve2.csv").set_index("image").loc[FOCUS]
    assert (r.clf_extractor, r.clf_t, r.clf_gap_nm, r.clf_angle_deg) == FOLD11
    X = np.array([[p[f] for f in Q.FEATURES] for n in IMAGES if n != FOCUS for p in paths[n]["fold11"]])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    coef = np.array([r[f"coef_{f}"] for f in Q.FEATURES])
    cut, b = float(r.clf_prob_cut), float(r.intercept)
    out = {}
    for n in IMAGES:
        T = np.array([[p[f] for f in Q.FEATURES] for p in paths[n]["fold11"]])
        contrib = (T - mu) / sd * coef
        score = 1 / (1 + np.exp(-(contrib.sum(1) + b)))
        out[n] = dict(contrib=contrib, score=score, y=np.array([p["label"] for p in paths[n]["fold11"]], bool))
    saved = pd.read_csv(OUT / "segments2.csv")
    saved = saved[saved.image == FOCUS]
    assert np.array_equal(out[FOCUS]["score"] >= cut, saved.kept.values), "does not reproduce the saved kept paths"
    return out, cut


def figure(table, paths, scores, cut, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    red, grey, ink = "#ec4647", "#666666", "#191919"
    mark = {n: ("s" if n in ("TEM 17", "TEM 26") else "o") for n in IMAGES}
    show = table[table.family.isin(["image", "membrane", "annotation", "detector"])
                 | table.measurement.isin(["raw segments per um2", "paths on annotation, % by count",
                                           "path length, median um"]) & (table.family == "segments (common)")]
    ncol = 6
    nrow = int(np.ceil(len(show) / ncol))
    fig = plt.figure(figsize=(21, 2.35 * nrow + 5.2), facecolor="white")
    gs = fig.add_gridspec(nrow + 2, ncol, height_ratios=[1] * nrow + [1.15, 1.15], hspace=0.95, wspace=0.3,
                          left=0.035, right=0.99, top=1 - 0.9 / (2.35 * nrow + 5.2), bottom=0.035)
    for k, row in enumerate(show.itertuples()):
        a = fig.add_subplot(gs[k // ncol, k % ncol])
        for i, n in enumerate(IMAGES):
            v = getattr(row, n.replace(" ", "_"))
            a.plot(i, v, mark[n], ms=9, color=red if n == FOCUS else grey)
        a.set_xticks(range(5), [n[4:] for n in IMAGES], fontsize=8)
        a.set_xlim(-0.5, 4.5)
        a.margins(y=0.2)
        a.tick_params(labelsize=8)
        a.spines[["top", "right"]].set_visible(False)
        flag = "  (11 outlier)" if row.TEM_11_outlier else ""
        a.set_title(row.measurement.replace("another piece within 500 nm, % of length", "neighbour line < 500 nm, %") + flag, fontsize=9, color=red if row.TEM_11_outlier else ink, loc="left")
    for j, feat in enumerate(Q.FEATURES):
        a = fig.add_subplot(gs[nrow, j])
        for i, n in enumerate(IMAGES):
            P = paths[n]["common"]
            for y, off, col in ((True, -0.17, "#257de0"), (False, 0.17, "#f47230")):
                v = [p[feat] for p in P if p["label"] == y]
                a.plot(np.full(len(v), i + off), v, ".", ms=4, color=col, alpha=0.6)
                if v:
                    a.plot([i + off - 0.14, i + off + 0.14], [np.median(v)] * 2, color=ink, lw=2)
        a.set_xticks(range(5), [n[4:] for n in IMAGES], fontsize=8)
        a.get_xticklabels()[0].set_color(red)
        a.tick_params(labelsize=8)
        a.set_title(f"{feat} (blue membrane, orange other)", fontsize=9, loc="left")
        a.spines[["top", "right"]].set_visible(False)
    a = fig.add_subplot(gs[nrow + 1, :3])
    x = np.arange(len(Q.FEATURES))
    for i, n in enumerate(IMAGES):
        s = scores[n]
        v = s["contrib"][s["y"]].mean(0)
        a.bar(x + (i - 2) * 0.16, v, 0.15, color=red if n == FOCUS else ["#888888", "#aaaaaa", "#c4c4c4", "#dddddd"][i - 1],
              label=n)
    a.axhline(0, color=grey, lw=1)
    a.set_xticks(x, Q.FEATURES, fontsize=9)
    a.set_title("TEM 11 fold's classifier: what each feature adds to the score of MEMBRANE paths (mean)", fontsize=10, loc="left")
    a.legend(frameon=False, fontsize=8, ncol=5)
    a.spines[["top", "right"]].set_visible(False)
    a = fig.add_subplot(gs[nrow + 1, 3:])
    for i, n in enumerate(IMAGES):
        s = scores[n]
        for y, off, col in ((True, -0.17, "#257de0"), (False, 0.17, "#f47230")):
            v = s["score"][s["y"] == y]
            a.plot(np.full(len(v), i + off), v, ".", ms=5, color=col, alpha=0.6)
    a.axhline(cut, color=ink, ls="--", lw=1)
    a.text(4.45, cut + 0.02, f"cut {cut:.2f}", ha="right", fontsize=9)
    a.set_xticks(range(5), [n[4:] for n in IMAGES], fontsize=9)
    a.get_xticklabels()[0].set_color(red)
    a.set_title("TEM 11 fold's classifier: score of every path (only TEM 11 was held out from it)", fontsize=10, loc="left")
    a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("What makes TEM 11 different? All 5 TRAIN images, same measurements. Red = TEM 11; "
                 "squares 3.38 nm/px, circles 5.51 nm/px", fontsize=14, x=0.01, ha="left")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    crit_path = OUT / "image11_criteria.json"
    crit = json.load(open(crit_path))
    assert crit["written_before_running"], "criteria must exist first"
    log("start; images", IMAGES)
    values, paths = {}, {}
    for n in IMAGES:
        _, values[n], paths[n] = measure_image(n)
    keys = list(values[FOCUS])
    rows, count = [], {n: 0 for n in IMAGES}
    by_family = {}
    for fam, k in keys:
        v = np.array([values[n].get((fam, k), np.nan) for n in IMAGES])
        o = outliers(v) if np.isfinite(v).all() else [(False, np.nan)] * 5
        i = IMAGES.index(FOCUS)
        for j, n in enumerate(IMAGES):
            count[n] += o[j][0]
            by_family.setdefault(fam, {m: 0 for m in IMAGES})[n] += o[j][0]
        others = np.delete(v, i)
        nearest = IMAGES[1 + int(np.argmin(np.abs(others - v[i])))]
        rows.append(dict(family=fam, measurement=k, **{n.replace(" ", "_"): x for n, x in zip(IMAGES, v)},
                         TEM_11_rank_low_to_high=int((v < v[i]).sum() + 1), TEM_11_outlier=o[i][0],
                         TEM_11_gap_over_others_spread=o[i][1], nearest_image=nearest,
                         TEM_11_over_nearest=float(v[i] / v[IMAGES.index(nearest)]) if v[IMAGES.index(nearest)] else np.nan,
                         outlier_images=" ".join(n[4:] for n, (f, _) in zip(IMAGES, o) if f)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "image11.csv", index=False, float_format="%.4g")
    scores, cut = fold11_scores(paths)
    log("saved TEM 11 fold model reproduces its kept paths; nothing fitted")
    figure(table, paths, scores, cut, FIG)

    special = count[FOCUS] > max(v for n, v in count.items() if n != FOCUS)
    mem = {n: {"n_membrane": int(s["y"].sum()), "n_membrane_above_cut": int((s["score"][s["y"]] >= cut).sum()),
               "mean_contribution": {f: round(float(x), 2) for f, x in zip(Q.FEATURES, s["contrib"][s["y"]].mean(0))}}
           for n, s in scores.items()}
    crit["results"] = {
        "filled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_measurements": len(table),
        "G1": "PASS" if table[[n.replace(" ", "_") for n in IMAGES]].notna().all(axis=1).all() else "PARTIAL (see image11.csv)",
        "G2_TEM_11_outlier_measurements": {f"{r.family}: {r.measurement}": round(r.TEM_11_gap_over_others_spread, 2)
                                           for r in table[table.TEM_11_outlier].itertuples()},
        "G3_outlier_count_per_image": count,
        "G3_outlier_count_by_family": by_family,
        "G3_TEM_11_special": bool(special),
        "G4": "nothing fitted; the saved fold model was only read and checked",
        "fold11_model_on_membrane_paths": mem}
    json.dump(crit, open(crit_path, "w"), indent=1)
    log("end; files written:", OUT / "image11.csv", FIG, crit_path)


if __name__ == "__main__":
    main()
