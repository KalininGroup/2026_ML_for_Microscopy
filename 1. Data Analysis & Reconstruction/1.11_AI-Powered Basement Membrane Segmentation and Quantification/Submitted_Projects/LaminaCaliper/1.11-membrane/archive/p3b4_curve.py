"""P3b4, attempt 2 of curve extraction: scale-free path features + one classifier, leave-one-image-out.

  python p3b4_curve.py

Criteria, predictions and definitions: results/p3b_curve2/p3b4_criteria.json (written before the first run).
Segment construction is imported unchanged from p3b3_curve.py. Side texture is never computed.
TEST is never loaded.
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

import p3b3_curve as P3B

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "p3b_curve2"
FIG = ROOT / "results" / "figures_final" / "13d_curve2.png"
SEED = 0
IMAGES = P3B.C.TRAIN
FEATURES = ["length_um", "prob_q", "straightness", "turning_rad"]
CONFIGS = [(e, t, g, a) for (e, t), (g, a) in itertools.product(P3B.EXTRACT, P3B.JOINS)]
PCUTS = np.round(np.arange(0.05, 0.96, 0.05), 2)
QCUTS = list(itertools.product((0, 0.25, 0.5, 0.75, 0.9), (0, 0.25, 0.5, 0.75, 0.9),
                               (0, 0.25, 0.5, 0.75, 0.9), (1, 0.75, 0.5, 0.25)))


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "[P3B4]", *a, flush=True)


def describe(d, paths):
    """Scale-free features of every path >= 500 nm, plus what the score needs. No mask in any feature."""
    p5 = d["p5"]
    tree = cKDTree(d["gt_pts"])
    out = []
    for path in paths:
        if len(path) < 3:
            continue
        step = 10 / p5
        dense, _ = P3B.resample(path, step)
        if len(dense) < 3:
            continue
        length = float(np.hypot(*np.diff(dense, axis=0).T).sum() * p5)
        if length < 500:
            continue
        smooth = np.c_[[ndi.gaussian_filter1d(dense[:, i], 50 / p5 / step, mode="nearest") for i in (0, 1)]].T
        coarse, _ = P3B.resample(smooth, 100 / p5)
        h = np.unwrap(np.arctan2(*np.diff(coarse, axis=0).T))
        curv = float(np.abs(np.diff(h)).sum() / (len(h) * 0.1)) if len(h) > 1 else 0.0   # as in P3b-3
        arc = np.hypot(*np.diff(smooth, axis=0).T).sum()
        rr, cc = P3B.draw(path, d["prob"].shape)
        near = tree.query_ball_point(np.c_[rr, cc], P3B.TOL_NM / p5)
        hit = d["d_gt"][rr, cc] <= P3B.TOL_NM
        out.append(dict(rr=rr, cc=cc, n=len(rr), n_hit=int(hit.sum()), label=bool(hit.mean() >= 0.5),
                        covered=np.unique(np.fromiter(itertools.chain.from_iterable(near), int)),
                        length_um=length / 1000, prob_mean=float(d["prob"][rr, cc].mean()),
                        straightness=float(np.linalg.norm(smooth[-1] - smooth[0]) / max(arc, 1e-9)),
                        turning_rad=curv * length / 1000))
    if out:                                                       # within-image quantiles
        for src, dst in (("prob_mean", "prob_q"), ("length_um", "length_q"), ("straightness", "straightness_q"),
                         ("turning_rad", "turning_q")):
            q = rankdata([p[src] for p in out]) / len(out)
            for p, v in zip(out, q):
                p[dst] = float(v)
    return out


def table(paths):
    """Arrays for fast scoring and fitting."""
    keys = FEATURES + ["length_q", "straightness_q", "turning_q", "n", "n_hit", "label"]
    T = {k: np.array([p[k] for p in paths]) for k in keys}
    T["X"] = np.array([[p[k] for k in FEATURES] for p in paths]).reshape(len(paths), len(FEATURES))
    return T


def fast_f1(d, paths, T, keep):
    """F1@50 of a kept set from per-path counts (metric_v2's definition)."""
    if not keep.any():
        return 0.0
    cov = np.zeros(len(d["gt_pts"]), bool)
    for i in np.flatnonzero(keep):
        cov[paths[i]["covered"]] = True
    prec = T["n_hit"][keep].sum() / T["n"][keep].sum()
    rec = cov.mean()
    return float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0


def fit_model(tables):
    X = np.vstack([t["X"] for t in tables])
    y = np.concatenate([t["label"] for t in tables]).astype(bool)
    w = np.concatenate([t["n"] for t in tables]).astype(float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    if y.all() or not y.any():
        return dict(mu=mu, sd=sd, coef=np.zeros(X.shape[1]), intercept=50.0 if y.all() else -50.0)
    m = LogisticRegression(C=1.0, max_iter=5000).fit((X - mu) / sd, y, sample_weight=w / w.mean())
    return dict(mu=mu, sd=sd, coef=m.coef_[0], intercept=float(m.intercept_[0]))


def proba(model, T):
    z = (T["X"] - model["mu"]) / model["sd"] @ model["coef"] + model["intercept"]
    return 1 / (1 + np.exp(-z))


def quantile_keep(T, cut):
    a, b, c, e = cut
    return (T["length_q"] >= a) & (T["prob_q"] >= b) & (T["straightness_q"] >= c) & (T["turning_q"] <= e)


def fit_classifier(held, data, paths, tables):
    """Construction and probability cut by inner leave-one-image-out on the 4 training images."""
    train = [k for k in IMAGES if k != held]
    scores = np.zeros((len(CONFIGS), len(PCUTS)))
    for c in range(len(CONFIGS)):
        for inner in train:
            fit_on = [k for k in train if k != inner]
            assert held not in fit_on and held != inner
            p = proba(fit_model([tables[k][c] for k in fit_on]), tables[inner][c])
            cache = {}
            for j, cut in enumerate(PCUTS):
                keep = p >= cut
                key = keep.tobytes()
                if key not in cache:
                    cache[key] = fast_f1(data[inner], paths[inner][c], tables[inner][c], keep)
                scores[c, j] += cache[key] / len(train)
    c, j = np.unravel_index(np.argmax(scores), scores.shape)
    model = fit_model([tables[k][c] for k in train])
    return int(c), float(PCUTS[j]), model, float(scores[c, j]), train


def fit_quantile(held, data, paths, tables):
    train = [k for k in IMAGES if k != held]
    total = np.zeros((len(CONFIGS), len(QCUTS)))
    for c in range(len(CONFIGS)):
        for k in train:
            cache = {}
            for j, cut in enumerate(QCUTS):
                keep = quantile_keep(tables[k][c], cut)
                key = keep.tobytes()
                if key not in cache:
                    cache[key] = fast_f1(data[k], paths[k][c], tables[k][c], keep)
                total[c, j] += cache[key] / len(train)
    c, j = np.unravel_index(np.argmax(total), total.shape)
    return int(c), QCUTS[j], float(total[c, j])


def figure(data, rows, masks, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    blue, aqua = "#257de0", "#00b894"
    fig = plt.figure(figsize=(25, 17), facecolor="white")
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 0.62], left=0.035, right=0.995, top=0.93, bottom=0.045,
                          wspace=0.03, hspace=0.18)
    for j, name in enumerate(IMAGES):
        d, r = data[name], rows[j]
        for i, (m, lab, f1, rec) in enumerate(((d["before"], "no filter", r["f1_before"], r["recall_before"]),
                                              (masks[name], "classifier", r["f1_clf"], r["recall_clf"]))):
            rgb = np.repeat(np.clip(d["img"] / 255, 0, 1)[..., None], 3, axis=2)
            shown = ndi.binary_dilation(m, iterations=2) if i else m
            rgb[shown] = 0.4 * rgb[shown] + 0.6 * np.array(to_rgb(aqua))
            rgb[d["mask"]] = 0.45 * rgb[d["mask"]] + 0.55 * np.array(to_rgb(blue))
            a = fig.add_subplot(gs[i, j])
            a.imshow(rgb, interpolation="antialiased")
            a.set_axis_off()
            a.set_title(f"{name} ({d['px_native']:.2f} nm/px), {lab}\nF1 {f1:.2f}, recall {rec:.2f}", fontsize=13)
    a = fig.add_subplot(gs[2, :])
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    x = np.arange(len(FEATURES))
    for k, (name, col) in enumerate(zip(IMAGES, cols)):
        v = [rows[k][f"coef_{f}"] for f in FEATURES]
        a.bar(x + (k - 2) * 0.16, v, 0.15, color=col, label=f"fold without {name}")
        for xx, vv in zip(x + (k - 2) * 0.16, v):
            a.text(xx, vv + (0.03 if vv >= 0 else -0.03), f"{vv:.1f}", ha="center",
                   va="bottom" if vv >= 0 else "top", fontsize=9, color="#191919")
    a.axhline(0, color="#666666", lw=1)
    a.set_xticks(x, FEATURES, fontsize=13)
    a.set_ylabel("standardised logistic coefficient", fontsize=12)
    a.margins(y=0.15)
    a.spines[["top", "right"]].set_visible(False)
    a.set_title("Coefficients per fold (same sign in every fold = stable)", loc="left", fontsize=13)
    a.legend(frameon=False, ncol=5, fontsize=11)
    fig.legend(handles=[Patch(color=blue, label="annotated by expert"), Patch(color=aqua, label="prediction / kept curves")],
               loc="upper right", ncol=2, frameon=False, fontsize=13)
    fig.suptitle("Curve extraction, attempt 2: scale-free features and a classifier, leave-one-image-out (TRAIN)",
                 fontsize=16, x=0.4)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    crit_path = OUT / "p3b4_criteria.json"
    crit = json.load(open(crit_path))
    assert crit["written_before_running"], "criteria must exist first"
    np.random.seed(SEED)
    log("start; args", sys.argv[1:], "seed", SEED, "images", IMAGES, "constructions", len(CONFIGS))

    data, paths, tables = {}, {}, {}
    for name in IMAGES:
        d = P3B.load(name)
        data[name] = d
        segs = {(e, t): P3B.segments_of(d, e, t) for e, t in P3B.EXTRACT}
        paths[name] = [describe(d, P3B.join(segs[(e, t)], d["p5"], g, a)) for e, t, g, a in CONFIGS]
        tables[name] = [table(p) for p in paths[name]]
        log(f"{name}: paths per construction {min(map(len, paths[name]))}..{max(map(len, paths[name]))}")

    rows, masks, segrows, inside = [], {}, [], []
    for held in IMAGES:
        d = data[held]
        c, cut, model, inner, train = fit_classifier(held, data, paths, tables)
        keep = proba(model, tables[held][c]) >= cut
        after = P3B.render(d["prob"].shape, [p for p, k in zip(paths[held][c], keep) if k])
        qc, qcut, qfit = fit_quantile(held, data, paths, tables)
        qkeep = quantile_keep(tables[held][qc], qcut)
        qafter = P3B.render(d["prob"].shape, [p for p, k in zip(paths[held][qc], qkeep) if k])
        f0, r0, p0 = P3B.exact(d, d["before"])
        f1, r1, p1 = P3B.exact(d, after)
        fq, rq, pq = P3B.exact(d, qafter)
        worth = (f1 - f0) > (r0 - r1) if r1 < r0 else f1 > f0
        row = dict(image=held, px_nm_native=round(d["px_native"], 3), fitted_on=" ".join(train),
                   f1_before=f0, recall_before=r0, precision_before=p0,
                   f1_clf=f1, recall_clf=r1, precision_clf=p1, trade_worth_it_clf=bool(worth),
                   f1_quantile=fq, recall_quantile=rq, precision_quantile=pq,
                   clf_extractor=CONFIGS[c][0], clf_t=CONFIGS[c][1], clf_gap_nm=CONFIGS[c][2],
                   clf_angle_deg=CONFIGS[c][3], clf_prob_cut=cut, clf_inner_mean_f1=inner,
                   n_paths=len(keep), n_membrane=int(tables[held][c]["label"].sum()), n_kept=int(keep.sum()),
                   quantile_extractor=CONFIGS[qc][0], quantile_t=CONFIGS[qc][1], quantile_gap_nm=CONFIGS[qc][2],
                   quantile_angle_deg=CONFIGS[qc][3], q_len=qcut[0], q_prob=qcut[1], q_straight=qcut[2],
                   q_turning_max=qcut[3], quantile_fit_mean_f1=qfit, intercept=model["intercept"],
                   **{f"coef_{f}": float(v) for f, v in zip(FEATURES, model["coef"])})
        rows.append(row)
        masks[held] = after
        segrows += [dict(image=held, **{k: p[k] for k in FEATURES + ["length_q", "prob_mean", "straightness_q",
                                                                      "turning_q", "label"]}, kept=bool(k))
                    for p, k in zip(paths[held][c], keep)]
        for cc in range(len(CONFIGS)):                      # secondary G5: coefficients inside each construction
            m = fit_model([tables[k][cc] for k in train])
            inside.append(dict(held=held, construction=" ".join(map(str, CONFIGS[cc])),
                               **{f: float(v) for f, v in zip(FEATURES, m["coef"])}))
        np.save(OUT / f"curve2_{held.replace(' ', '_')}.npy", after)
        log(f"held out {held}: F1 {f0:.3f} -> classifier {f1:.3f} (recall {r0:.3f} -> {r1:.3f}), quantile {fq:.3f}; "
            f"construction {CONFIGS[c]} cut {cut} inner {inner:.3f}")

    R = pd.DataFrame(rows)
    I = pd.DataFrame(inside)
    R.to_csv(OUT / "curve2.csv", index=False, float_format="%.5g")
    pd.DataFrame(segrows).to_csv(OUT / "segments2.csv", index=False, float_format="%.5g")
    I.to_csv(OUT / "coef_by_construction.csv", index=False, float_format="%.5g")
    figure(data, rows, masks, FIG)

    grp = lambda col: {"3.38": round(float(R[R.px_nm_native < 4.5][col].mean()), 4),
                       "5.51": round(float(R[R.px_nm_native > 4.5][col].mean()), 4)}
    stable = {f: bool((R[f"coef_{f}"] > 0).all() or (R[f"coef_{f}"] < 0).all()) for f in FEATURES}
    share = {f: round(float(I.groupby("construction")[f].apply(lambda s: (s > 0).all() or (s < 0).all()).mean()), 2)
             for f in FEATURES}
    mc, mq = float(R.f1_clf.mean()), float(R.f1_quantile.mean())
    falls = {n: bool(R.set_index("image").recall_clf[n] < R.set_index("image").recall_before[n])
             for n in ("TEM 11", "TEM 17", "TEM 26")}
    crit["results"] = {
        "filled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mean_f1": {"no_filter": round(float(R.f1_before.mean()), 4), "classifier": round(mc, 4), "quantile": round(mq, 4)},
        "group_means": {"no_filter": grp("f1_before"), "classifier": grp("f1_clf"), "quantile": grp("f1_quantile")},
        "G1": "PASS", "G2": "PASS" if mc >= 0.477 else "FAIL",
        "G3": "PASS" if (R.f1_clf - R.f1_before >= -0.05).all() else "FAIL",
        "G3_change_per_image": dict(zip(R.image, (R.f1_clf - R.f1_before).round(3))),
        "G4": {r.image: {"f1": [round(r.f1_before, 3), round(r.f1_clf, 3)],
                         "recall": [round(r.recall_before, 3), round(r.recall_clf, 3)],
                         "trade_worth_it": bool(r.trade_worth_it_clf)} for r in R.itertuples()},
        "G5_stable_sign_across_folds": stable,
        "G5_share_of_constructions_with_stable_sign": share,
        "G6": {"P1": {"held": bool(0.50 <= mc <= 0.58), "classifier_mean": round(mc, 4)},
               "P2": {"held": bool(mc - mq >= 0.02), "classifier_minus_quantile": round(mc - mq, 4)},
               "P3": {"held": all(falls.values()), "recall_falls": falls,
                      "trade_worth_it": {n: bool(R.set_index("image").trade_worth_it_clf[n]) for n in falls}},
               "P4": {"held": bool(0.409 < mc < 0.627), "classifier_mean": round(mc, 4), "gap_to_ceiling": round(0.627 - mc, 4)}}}
    json.dump(crit, open(crit_path, "w"), indent=1)
    log("end; files written:", OUT / "curve2.csv", OUT / "segments2.csv", OUT / "coef_by_construction.csv",
        OUT / "curve2_TEM_*.npy", FIG, crit_path)


if __name__ == "__main__":
    main()
