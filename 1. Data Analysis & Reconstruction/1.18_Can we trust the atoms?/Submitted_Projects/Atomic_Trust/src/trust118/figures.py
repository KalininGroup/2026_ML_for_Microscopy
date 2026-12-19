"""Report figures, built only from files in `results/` and the cache (no recomputation of models).

fig1_enhancement   per-level F1 and error, threshold-free PR, per-column attribution
fig2_trust         risk-coverage (ladder and Wei), image-probability reliability, Cramer-Rao gap
fig3_maps          column reliability maps (synthetic success, synthetic failure, experimental, Wei)
fig4_transfer      F1 by dataset and track, tolerance sweep on the experimental images
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config, selective  # noqa: E402

LABELS = {"raw": "Raw", "gauss": "Gaussian σ=1", "median": "Median 3×3", "tv": "TV",
          "wavelet": "Wavelet", "nlm": "NLM", "bm3d": "BM3D", "unet_n2v": "U-Net Noise2Void",
          "unet_sbd": "U-Net supervised", "heat": "Heatmap ensemble", "plseg": "ParticleLocSeg (external)"}
COLORS = {"raw": "#3B3B3B", "gauss": "#8C6BB1", "median": "#A6761D", "tv": "#5E8C1E",
          "wavelet": "#B8860B", "nlm": "#1B9E77", "bm3d": "#5A55A8", "unet_n2v": "#C51B7D",
          "unet_sbd": "#D95F02", "heat": "#1F78B4", "plseg": "#E31A1C"}
MARKERS = {"raw": "o", "gauss": "s", "median": "v", "tv": "^", "wavelet": "<", "nlm": ">",
           "bm3d": "D", "unet_n2v": "P", "unet_sbd": "X", "heat": "*", "plseg": "h"}
SIGNALS = {"oracle": ("Oracle (true F1)", "#9A9A9A", ":"),
           "score_median": ("Starter prominence", "#6B6B6B", "--"),
           "agree_raw": ("Agreement with raw", "#1B9E77", "-"),
           "stab_renoise": ("Re-noising stability", "#5A55A8", "-"),
           "conf": ("Calibrated confidence", "#D95F02", "-")}
KEY_METHODS = ["raw", "gauss", "bm3d", "unet_n2v", "unet_sbd"]


def style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.dpi": 200})


def _letter(ax, s):
    ax.text(-0.12, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=10)


def _choice(out):
    return json.loads((Path(out) / "freeze.json").read_text())["choice"]


# ------------------------------------------------------------------ figure 1
def fig_enhancement(out):
    out = Path(out)
    ch = _choice(out)
    det = ch["detector"]
    lv = pd.read_csv(out / "ladder" / "per_level.csv")
    lv = lv[lv.detector == det]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2), constrained_layout=True)
    for ax, (col, lo, hi, ylab) in zip(axs[0], [("f1", "f1_lo", "f1_hi", "F1 (2 px tolerance)"),
                                                ("mean_error_px", "err_lo", "err_hi",
                                                 "Mean error of matched columns (px)")]):
        for m in KEY_METHODS:
            s = lv[lv.method == m].sort_values("level")
            ax.fill_between(s.level, s[lo], s[hi], color=COLORS[m], alpha=0.15, lw=0)
            ax.plot(s.level, s[col], marker=MARKERS[m], ms=3, lw=1.2, color=COLORS[m], label=LABELS[m])
        ax.set_xlabel("Noise level (0 = highest signal)")
        ax.set_ylabel(ylab)
    axs[0, 0].axhline(config.FAIL_F1, color="grey", ls=":", lw=0.8)
    axs[0, 0].set_title(f"Detection by noise level (detector {det})")
    axs[0, 1].set_title("Localisation of matched columns (read with recall)")
    axs[0, 0].legend(loc="lower left")
    pr = pd.read_csv(out / "ladder" / "pr_v2.csv")
    ax = axs[1, 0]
    for m in KEY_METHODS:
        s = pr[pr.method == m].sort_values("recall")
        ax.plot(s.recall, s.precision, color=COLORS[m], marker=MARKERS[m], ms=2.5, lw=1.2, label=LABELS[m])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Threshold-free comparison (detector v2 sweep)")
    att = pd.read_csv(out / "ladder" / f"attribution_{det}.csv")
    att = att[att.level >= 6]
    rows = []
    for m in [m for m in config.ENHANCERS if m != "raw"]:
        s = att[att.method == m]
        n = s.n_ref.sum() / 100.0
        rows.append(dict(m=m, **{k: s[k].sum() / n for k in
                                 ("rescued", "fp_removed", "destroyed", "invented", "shifted")}))
    d = pd.DataFrame(rows)
    ax = axs[1, 1]
    y = np.arange(len(d))[::-1]
    left = np.zeros(len(d))
    for k, c, lab in (("rescued", "#1B9E77", "Rescued column"),
                      ("fp_removed", "#8FD3BE", "Raw false detection removed")):
        ax.barh(y, d[k], left=left, color=c, height=0.7, label=lab)
        left += d[k].values
    left = np.zeros(len(d))
    for k, c, lab in (("destroyed", "#B2182B", "Destroyed column"), ("invented", "#E7848F", "Invented column"),
                      ("shifted", "#F4C6CB", "Shifted by > 0.5 px")):
        ax.barh(y, -d[k], left=-left, color=c, height=0.7, label=lab)
        left += d[k].values
    ax.axvline(0, color="#3B3B3B", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[m] for m in d.m])
    ax.set_xlabel("Per 100 reference columns (noise levels 6-11)")
    ax.set_title("What each enhancer changes, column by column")
    ax.legend(loc="lower right", fontsize=6)
    for a, s in zip(axs.ravel(), "abcd"):
        _letter(a, s)
    fig.savefig(out / "figures" / "fig1_enhancement.png")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2
def _rc(ax, sub, signals, generalized=False):
    fail = (sub.f1 < config.FAIL_F1).astype(float).values
    for k in signals:
        conf = -fail if k == "oracle" else sub[k].values
        cov, risk, grisk = selective.risk_coverage(conf, fail, sub.image_id.values)
        lab, col, ls = SIGNALS[k]
        ax.plot(cov, grisk if generalized else risk, color=col, ls=ls, lw=1.3, label=lab)


def fig_trust(out):
    out = Path(out)
    ch = _choice(out)
    det, meth = ch["detector"], ch["method"]
    lad = pd.read_csv(out / "ladder" / "per_image.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2), constrained_layout=True)
    sigs = ["oracle", "score_median", "agree_raw", "stab_renoise", "conf"]
    sub = lad[(lad.detector == det) & (lad.method == "raw")]
    _rc(axs[0, 0], sub, sigs)
    axs[0, 0].axhline(config.RISK_TARGET, color="#B2182B", ls="--", lw=0.8)
    axs[0, 0].set_title(f"Ladder, raw + {det}: which score sorts failures?")
    axs[0, 0].set_xlabel("Coverage")
    axs[0, 0].set_ylabel("Failure rate among accepted images")
    axs[0, 0].legend(loc="upper left")
    wei = out / "wei" / "per_image.csv"
    ax = axs[0, 1]
    if wei.exists():
        w = pd.read_csv(wei)
        for m, ls in ((meth, "-"), ("raw", "--")):
            s = w[(w.detector == det) & (w.method == m)]
            for k in ("score_median", "conf"):
                fail = (s.f1 < config.FAIL_F1).astype(float).values
                cov, risk, _ = selective.risk_coverage(s[k].values, fail, s.image_id.values)
                ax.plot(cov, risk, ls=ls, color=SIGNALS[k][1], lw=1.3, label=f"{LABELS[m]}: {SIGNALS[k][0]}")
        ax.set_title(f"Wei transfer (n = {len(s)} images)")
        ax.legend(loc="upper left", fontsize=6)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Failure rate among accepted images")
    ax = axs[1, 0]
    for scope, mk, col in (("pooled", "o", "#D95F02"), ("main-method", "s", "#5A55A8")):
        f = out / "ladder" / f"reliability_{det}_{scope}.csv"
        if f.exists():
            t = pd.read_csv(f)
            ax.plot(t.conf, t.observed, marker=mk, color=col, lw=1.2,
                    label=f"{'all enhancers' if scope == 'pooled' else LABELS[meth]}")
            for _, r in t.iterrows():
                ax.annotate(int(r.n), (r.conf, r.observed), fontsize=5, xytext=(2, -7),
                            textcoords="offset points", color=col)
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    ax.set_xlabel("Announced P(F1 ≥ 0.8)")
    ax.set_ylabel("Observed frequency (evaluation scenes)")
    ax.set_title("Image probability: reliability (bin counts shown)")
    ax.legend(loc="upper left")
    ax = axs[1, 1]
    bv = out / "ladder" / "bias_variance.csv"
    if bv.exists():
        b = pd.read_csv(bv)
        g = b.groupby(["method", "level"]).agg(rmse=("rmse", "median"), crlb=("crlb", "median")).reset_index()
        for m in KEY_METHODS:
            s = g[g.method == m]
            ax.plot(s.level, s.rmse, marker=MARKERS[m], color=COLORS[m], lw=1.2, ms=3, label=LABELS[m])
        s = g[g.method == "raw"]
        ax.plot(s.level, s.crlb, "--", color="#6B6B6B", lw=1.2, label="Cramér-Rao bound (raw data)")
        ax.set_xlabel("Noise level")
        ax.set_ylabel("Per-column RMSE (px, median)")
        ax.set_title("Distance to the information limit of the raw data")
        ax.legend(loc="upper left", fontsize=6)
    for a, s in zip(axs.ravel(), "abcd"):
        _letter(a, s)
    fig.savefig(out / "figures" / "fig2_trust.png")
    plt.close(fig)


# ------------------------------------------------------------------ figure 3
def _map_row(axs, name, D, iid, method, det, cols, img_row, tuned_lr=None):
    from .confidence import likelihood_ratio
    from .data import manifest, read_image
    from .enhance import noise_sigma, normalize
    from .lattice import estimate_spacing, missing_candidates
    from .pipeline import load_det
    from .store import Store
    st = Store(name)
    r = manifest(D).set_index("image_id").loc[iid]
    img, ref = read_image(D, r)
    x = normalize(img)
    if st.has("enh", method, "main", iid):
        y = st.load("enh", method, "main", iid)["y"].astype(float)
    else:  # enhanced images are not kept in a resumed cache: recompute this one
        from . import nets
        from .enhance import enhance
        learned = {method: nets.denoiser(method.split("_")[1], config.MODELS)} if method.startswith("unet_") else None
        y = enhance(method, x, learned)
    d = load_det(st, det, method, "main", iid)
    c = cols[(cols.image_id == iid) & (cols.method == method)]
    p = c.p_true.values if len(c) == len(d["xy"]) else np.full(len(d["xy"]), 0.5)
    a = estimate_spacing(x)
    cand, _ = missing_candidates(d["xy"], a, x.shape)
    if len(cand):
        lr = likelihood_ratio(x, cand, a, noise_sigma(x))
        cand = cand[lr >= (tuned_lr or config.MISSING_LR)]
    lo, hi = np.percentile(x, [1, 99.5])
    axs[0].imshow(x, cmap="gray", vmin=lo, vmax=hi)
    axs[0].plot(ref[:, 0], ref[:, 1], "o", ms=3.5, mfc="none", mec="#FFD43B", mew=0.7)
    axs[0].set_title(f"{name}: raw + references", fontsize=7)
    axs[1].imshow(y, cmap="gray")
    axs[1].set_title(f"{LABELS[method]}", fontsize=7)
    axs[2].imshow(x, cmap="gray", vmin=lo, vmax=hi)
    good = p >= 0.5
    axs[2].plot(d["xy"][good, 0], d["xy"][good, 1], "+", ms=4, mew=0.9, color="#2ECC71")
    axs[2].plot(d["xy"][~good, 0], d["xy"][~good, 1], "x", ms=4, mew=1.1, color="#FF3B30")
    if len(cand):
        axs[2].plot(cand[:, 0], cand[:, 1], "s", ms=4, mfc="none", mec="#FF9F1C", mew=0.9)
    f1 = img_row.f1 if "f1" in img_row else float("nan")
    axs[2].set_title(f"P(F1≥0.8) = {img_row.conf:.2f}, true F1 = {f1:.2f}", fontsize=7)
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])


def fig_maps(out):
    from .run_all import paths
    out = Path(out)
    ch = _choice(out)
    det, meth = ch["detector"], ch["method"]
    rows = []
    lad = pd.read_csv(out / "ladder" / "per_image.csv")
    lm = lad[(lad.detector == det) & (lad.method == meth)]
    lm_raw = lad[(lad.detector == det) & (lad.method == "raw")]
    rows.append(("ladder", meth, lm[lm.level == 9].sort_values("f1").iloc[len(lm[lm.level == 9]) // 2]))
    fails = lm_raw[lm_raw.f1 < config.FAIL_F1].sort_values("conf")
    if len(fails):
        rows.append(("ladder", "raw", fails.iloc[len(fails) // 2]))
    for name in ("experimental", "wei"):
        f = out / name / "per_image.csv"
        if f.exists():
            t = pd.read_csv(f)
            t = t[(t.detector == det) & (t.method == meth)].sort_values("f1")
            rows.append((name, meth, t.iloc[0]))  # the hardest image of the set
    from .study import column_table
    fig, axs = plt.subplots(len(rows), 3, figsize=(7.2, 2.4 * len(rows)), constrained_layout=True)
    axs = np.atleast_2d(axs)
    for k, (name, m, r) in enumerate(rows):
        cols = column_table(name, paths()[name], det, "eval",
                            methods=tuple(ch.get("col_methods", [m])))
        from .analysis import load_confidence
        p, e = load_confidence(det)["column"].predict(cols)
        cols = cols.assign(p_true=p, err_bound=e)
        _map_row(axs[k], name, paths()[name], r.image_id, m, det, cols, r)
    fig.suptitle("Green +: trusted column; red ×: doubtful column (P < 0.5); "
                 "orange □: probable missed column", fontsize=7)
    fig.savefig(out / "figures" / "fig3_maps.png")
    plt.close(fig)


# ------------------------------------------------------------------ figure 4
def fig_transfer(out):
    out = Path(out)
    ch = _choice(out)
    det, meth = ch["detector"], ch["method"]
    tracks = [(meth, det), ("raw", det), ("gauss", det), ("raw", "heat"), ("raw", "plseg")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    names = [n for n in ("ladder", "experimental", "wei") if (out / n / "full_coverage.csv").exists()]
    w = 0.8 / len(tracks)
    for j, (m, d) in enumerate(tracks):
        vals, lo, hi = [], [], []
        for n in names:
            s = pd.read_csv(out / n / "full_coverage.csv")
            s = s[(s.method == m) & (s.detector == d)].iloc[0]
            vals.append(s.f1)
            lo.append(s.f1 - s.f1_lo)
            hi.append(s.f1_hi - s.f1)
        key = d if d in config.LEARNED_DETECTORS else m
        axs[0].bar(np.arange(len(names)) + j * w, vals, w, yerr=[lo, hi], color=COLORS[key],
                   label=f"{LABELS[m]} + {d}", capsize=2, error_kw=dict(lw=0.7))
    axs[0].set_xticks(np.arange(len(names)) + 0.4 - w / 2)
    axs[0].set_xticklabels(names)
    axs[0].set_ylim(0.5, 1.0)
    axs[0].set_ylabel("F1 at full coverage (95 % CI)")
    axs[0].set_title("Does the synthetic ranking transfer?")
    axs[0].legend(fontsize=6, loc="lower left")
    f = out / "experimental" / "tolerance_sweep.csv"
    if f.exists():
        t = pd.read_csv(f)
        for (m, d), s in t.groupby(["method", "detector"]):
            key = d if d in config.LEARNED_DETECTORS else m
            axs[1].plot(s.tolerance_px, s.f1, marker="o", ms=3, color=COLORS[key], label=f"{LABELS[m]} + {d}")
        axs[1].axvline(config.TOLERANCE, color="grey", ls=":", lw=0.8)
        axs[1].set_xlabel("Matching tolerance (px)")
        axs[1].set_ylabel("F1")
        axs[1].set_title("Experimental images: ranking versus tolerance")
    for a, s in zip(axs, "ab"):
        _letter(a, s)
    fig.savefig(out / "figures" / "fig4_transfer.png")
    plt.close(fig)


def make_all(out):
    style()
    (Path(out) / "figures").mkdir(parents=True, exist_ok=True)
    fig_enhancement(out)
    fig_trust(out)
    fig_maps(out)
    fig_transfer(out)
