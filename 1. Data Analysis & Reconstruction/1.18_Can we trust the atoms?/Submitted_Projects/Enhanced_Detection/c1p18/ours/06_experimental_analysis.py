"""06 · Where the frozen method holds and where it breaks (experimental images + synthetic test).

Nothing is tuned here: positions use the frozen adaptive settings from outputs/ours/frozen.

    python ours/06_experimental_analysis.py

Writes to outputs/ours/analysis-06/:
  column_reliability.csv     column-level AUROCs + Spearman(uncertainty, error), experimental vs synthetic test
  uncertainty_calibration.png / .csv   does the fitted position uncertainty match the real error?
  enhancement_changes.csv    per experimental image: columns lost / gained / moved by enhancement
  support_precision.csv      are columns without raw support real? (the agreement check, column by column)
  per_image_experimental.csv per-image metrics and confidences for the 10 experimental images
  gallery_experimental_*.png overlays of every experimental image
"""

import json
import os
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics, match_coordinates

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
TOL = 2.0
ROOT = Path.cwd()
OUT = ROOT / os.environ.get("ATOMS_OUT", "outputs/ours/analysis-06")
OUT.mkdir(parents=True, exist_ok=True)
FROZEN_DIR = ROOT / os.environ.get("ATOMS_FROZEN", "outputs/ours/frozen")
FROZEN = json.loads((FROZEN_DIR / "frozen.json").read_text())
MODELS = joblib.load(FROZEN_DIR / "confidence_models.joblib")
ENH = FROZEN["enhancers"]
SETS = {
    "experimental": (ROOT / os.environ.get("ATOMS_EXP_RUN", "outputs/ours/experimental"), ROOT / "data/prepared/experimental", "test"),
    "synthetic_test": (ROOT / os.environ.get("ATOMS_TEST_RUN", "outputs/ours/ladder500-test"), ROOT / "data/prepared/ladder-500", "test"),
}


def load_columns(run):
    usecols = ["image_id", "method", "x_centroid", "y_centroid", "x_rawfit", "y_rawfit", "base_conf",
               "raw_support", "raw_shift", "fit_ok", "fit_snr", "fit_sigma", "pos_unc"]
    c = pd.read_csv(run / "columns.csv", usecols=usecols, low_memory=False)
    c = c[c.method.str.endswith("+centroid")].copy()          # one row per detected column
    c["enhancer"] = c.method.str.replace("+centroid", "", regex=False)
    c = c[c.enhancer.isin(ENH)].copy()                        # only the frozen enhancers
    for col in ["raw_support", "fit_ok"]:
        c[col] = c[col].astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])
    for col in ["fit_snr", "pos_unc", "fit_sigma", "x_centroid", "y_centroid", "x_rawfit", "y_rawfit",
                "base_conf", "raw_shift"]:
        c[col] = pd.to_numeric(c[col], errors="coerce")
    return c


def adaptive_xy(c, enh):
    disp = np.hypot(c.x_rawfit - c.x_centroid, c.y_rawfit - c.y_centroid)
    use = c.fit_ok & (c.pos_unc <= FROZEN["adaptive_max_unc"][enh]) & (disp <= FROZEN["adaptive_max_disp"][enh])
    xy = np.column_stack([np.where(use, c.x_rawfit, c.x_centroid), np.where(use, c.y_rawfit, c.y_centroid)])
    return xy, use.to_numpy()


def match_table(columns, data, split):
    """Re-match the frozen adaptive positions to the reference. Returns per-column table and refs."""
    manifest = {r["image_id"]: r for r in read_manifest(data, split)}
    refs = {i: read_sample(data, r)[1] for i, r in manifest.items()}
    parts = []
    for (enh, iid), c in columns.groupby(["enhancer", "image_id"]):
        c = c.copy()
        xy, used_fit = adaptive_xy(c, enh)
        c["x"], c["y"], c["used_fit"] = xy[:, 0], xy[:, 1], used_fit
        c["matched"], c["err"], c["ref_idx"] = False, np.nan, -1
        ref = refs[iid]
        if len(xy) and len(ref):
            pairs, d = match_coordinates(xy, ref, TOL)
            pos = c.index[pairs[:, 0]]
            c.loc[pos, "matched"] = True
            c.loc[pos, "err"] = d
            c.loc[pos, "ref_idx"] = pairs[:, 1]
        parts.append(c)
    return pd.concat(parts), refs, manifest


# ---------------------------------------------------------------- 1. column-level reliability
tables, rel_rows, calib_rows = {}, [], []
for name, (run, data, split) in SETS.items():
    if not (run / "columns.csv").exists():
        print(f"skip {name}: {run}/columns.csv not found")
        continue
    print(f"loading {name} ...")
    cols, refs, manifest = match_table(load_columns(run), data, split)
    tables[name] = (cols, refs, manifest)
    for enh in ENH:
        c = cols[cols.enhancer == enh]
        y = c.matched.astype(int)
        snr = c.fit_snr.where(c.fit_ok, 0).fillna(0)
        unc = c.pos_unc.where(c.fit_ok, 99).fillna(99)
        row = dict(dataset=name, enhancer=enh, n_columns=len(c), frac_extra=1 - y.mean())
        for sig, s in [("fit_snr", snr), ("neg_pos_unc", -unc), ("raw_support", c.raw_support.astype(float)),
                       ("baseline_conf", c.base_conf)]:
            row[f"AUROC_{sig}"] = roc_auc_score(y, s) if y.nunique() == 2 else np.nan
        tp = c[c.matched & c.fit_ok & c.used_fit]
        row["spearman_unc_err"] = spearmanr(tp.pos_unc, tp.err).statistic if len(tp) > 10 else np.nan
        rel_rows.append(row)
        # calibration: pos_unc quantile bins vs RMS actual error (columns positioned by the fit)
        if len(tp) > 50:
            bins = np.unique(np.quantile(tp.pos_unc, np.linspace(0, 1, 11)))
            tp = tp.assign(bin=pd.cut(tp.pos_unc, bins, include_lowest=True))
            for b, q in tp.groupby("bin", observed=True):
                calib_rows.append(dict(dataset=name, enhancer=enh, unc_mid=q.pos_unc.median(),
                                       rms_err=np.sqrt(np.mean(q.err ** 2)), n=len(q)))
rel = pd.DataFrame(rel_rows).set_index(["dataset", "enhancer"])
rel.to_csv(OUT / "column_reliability.csv")
print("\n=== Column level: AUROC for 'detected column is real' + Spearman(fitted uncertainty, actual error) ===")
print(rel.round(3).to_string())

calib = pd.DataFrame(calib_rows)
calib.to_csv(OUT / "uncertainty_calibration.csv", index=False)
if len(calib):
    fig, axes = plt.subplots(1, len(ENH), figsize=(5 * len(ENH), 4), constrained_layout=True, sharey=True)
    for ax, enh in zip(np.atleast_1d(axes), ENH):
        for name, mk in [("synthetic_test", "o-"), ("experimental", "s--")]:
            q = calib[(calib.dataset == name) & (calib.enhancer == enh)]
            if len(q):
                ax.plot(q.unc_mid, q.rms_err, mk, label=name)
        lim = max(calib.unc_mid.max(), calib.rms_err.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k:", lw=0.8, label="perfectly calibrated")
        ax.set_title(f"{enh}+adaptive", fontsize=10)
        ax.set_xlabel("fitted position uncertainty (px, bin median)")
        ax.legend(fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel("actual RMS position error (px)")
    fig.savefig(OUT / "uncertainty_calibration.png", dpi=130)
    print("\n=== Uncertainty calibration (RMS error / fitted uncertainty; 1 = calibrated) ===")
    calib["ratio"] = calib.rms_err / calib.unc_mid
    print(calib.groupby(["dataset", "enhancer"]).ratio.median().round(2).to_string())

# ---------------------------------------------------------------- 2. what enhancement changes (experimental)
if "experimental" in tables:
    cols, refs, manifest = tables["experimental"]
    rows, sup_rows = [], []
    for enh in [e for e in ENH if e != "raw"]:
        for iid, ref in refs.items():
            r = cols[(cols.enhancer == "raw") & (cols.image_id == iid) & cols.matched]
            e = cols[(cols.enhancer == enh) & (cols.image_id == iid) & cols.matched]
            raw_ref, enh_ref = dict(zip(r.ref_idx, zip(r.x, r.y))), dict(zip(e.ref_idx, zip(e.x, e.y)))
            both = set(raw_ref) & set(enh_ref)
            shift = [np.hypot(raw_ref[k][0] - enh_ref[k][0], raw_ref[k][1] - enh_ref[k][1]) for k in both]
            rows.append(dict(image_id=iid, enhancer=enh, n_ref=len(ref), both=len(both),
                             lost_by_enh=len(set(raw_ref) - set(enh_ref)), gained_by_enh=len(set(enh_ref) - set(raw_ref)),
                             missed_by_both=len(ref) - len(set(raw_ref) | set(enh_ref)),
                             median_shift_px=float(np.median(shift)) if shift else np.nan,
                             p95_shift_px=float(np.quantile(shift, 0.95)) if shift else np.nan))
        c = cols[cols.enhancer == enh]
        for sup, q in c.groupby("raw_support"):
            sup_rows.append(dict(enhancer=enh, raw_support=sup, n_detections=len(q),
                                 frac_real=q.matched.mean(), median_err_px=q.err.median()))
    # raw detections that the enhanced image no longer finds: are they real?
    for enh in [e for e in ENH if e != "raw"]:
        for iid in refs:
            raw_c = cols[(cols.enhancer == "raw") & (cols.image_id == iid)]
            enh_c = cols[(cols.enhancer == enh) & (cols.image_id == iid)]
            if len(raw_c) and len(enh_c):
                pairs, _ = match_coordinates(raw_c[["x", "y"]].to_numpy(), enh_c[["x", "y"]].to_numpy(), TOL)
                dropped = np.setdiff1d(np.arange(len(raw_c)), pairs[:, 0])
            else:
                dropped = np.arange(len(raw_c))
            q = raw_c.iloc[dropped]
            sup_rows.append(dict(enhancer=enh, raw_support="raw-only (dropped by enhancer)", n_detections=len(q),
                                 frac_real=q.matched.mean() if len(q) else np.nan, median_err_px=q.err.median()))
    changes = pd.DataFrame(rows)
    changes.to_csv(OUT / "enhancement_changes.csv", index=False)
    print("\n=== Experimental: what enhancement does to each reference column (sum over 10 images) ===")
    print(changes.groupby("enhancer")[["n_ref", "both", "lost_by_enh", "gained_by_enh", "missed_by_both"]].sum().to_string())
    print(changes.groupby("enhancer")[["median_shift_px", "p95_shift_px"]].median().round(3).to_string())
    support = pd.DataFrame(sup_rows).groupby(["enhancer", "raw_support"]).agg(
        n_detections=("n_detections", "sum"),
        frac_real=("frac_real", lambda s: np.nan if s.isna().all() else s.mean()),
        median_err_px=("median_err_px", "median"))
    support.to_csv(OUT / "support_precision.csv")
    print("\n=== Experimental: are detections without raw support real? ===")
    print(support.round(3).to_string())

    # ------------------------------------------------------------ 3. per-image table
    img = pd.read_csv(SETS["experimental"][0] / "images.csv")
    per = []
    for iid, ref in refs.items():
        row = {"image_id": iid, "n_ref": len(ref)}
        for enh in ENH:
            c = cols[(cols.enhancer == enh) & (cols.image_id == iid)]
            m = localization_metrics(c[["x", "y"]].to_numpy() if len(c) else np.empty((0, 2)), ref, TOL)
            f = img[(img.method == f"{enh}+centroid") & (img.image_id == iid)].iloc[0]
            X = pd.DataFrame([f[FROZEN["features"]]]).astype(float)
            X["median_pos_unc"] = X.median_pos_unc.fillna(FROZEN["median_pos_unc_fill"])
            row |= {f"{enh}_F1": m["f1"], f"{enh}_FP": m["fp"], f"{enh}_FN": m["fn"], f"{enh}_err": m["mean_error_px"],
                    f"{enh}_conf_ours": MODELS[enh].predict_proba(X.to_numpy())[0, 1],
                    f"{enh}_agree": f.agree_f1, f"{enh}_conf_base": f.base_image_conf}
        per.append(row)
    per = pd.DataFrame(per)
    per.to_csv(OUT / "per_image_experimental.csv", index=False)
    print("\n=== Experimental: per image ===")
    show = ["image_id", "n_ref"] + [f"{e}_{k}" for e in ENH for k in ["F1", "FP", "FN", "err", "conf_ours"]]
    print(per[show].round(3).to_string(index=False))

    # ------------------------------------------------------------ 4. gallery
    ids = list(refs)
    for page in range(0, len(ids), 5):
        chunk = ids[page:page + 5]
        fig, axes = plt.subplots(len(chunk), len(ENH), figsize=(4.2 * len(ENH), 4.2 * len(chunk)),
                                 constrained_layout=True, squeeze=False)
        for r_i, iid in enumerate(chunk):
            image, ref = read_sample(SETS["experimental"][1], manifest[iid])
            raw_found = set(cols[(cols.enhancer == "raw") & (cols.image_id == iid) & cols.matched].ref_idx)
            for c_i, enh in enumerate(ENH):
                ax = axes[r_i, c_i]
                c = cols[(cols.enhancer == enh) & (cols.image_id == iid)]
                lo, hi = np.percentile(image, [1, 99])
                ax.imshow(image, cmap="gray", vmin=lo, vmax=hi)
                tp, fp = c[c.matched], c[~c.matched]
                found = set(tp.ref_idx)
                fn = [k for k in range(len(ref)) if k not in found]
                ax.scatter(tp.x, tp.y, s=14, facecolors="none", edgecolors="lime", lw=0.6)
                ax.scatter(fp.x, fp.y, marker="x", c="red", s=26, lw=1.2)
                lost = [k for k in fn if k in raw_found] if enh != "raw" else []
                plain_fn = [k for k in fn if k not in lost]
                if plain_fn:
                    ax.scatter(ref[plain_fn, 0], ref[plain_fn, 1], marker="s", facecolors="none", edgecolors="orange", s=30, lw=1.1)
                if lost:
                    ax.scatter(ref[lost, 0], ref[lost, 1], marker="D", facecolors="none", edgecolors="magenta", s=36, lw=1.3)
                f1 = per.set_index("image_id").loc[iid, f"{enh}_F1"]
                ax.set_title(f"{iid[-12:]} | {enh}+adaptive | F1 {f1:.3f}\nFP {len(fp)}  FN {len(fn)}"
                             + (f" (lost vs raw: {len(lost)})" if enh != "raw" else ""), fontsize=8)
                ax.axis("off")
        fig.suptitle("green ○ found  |  red × extra  |  orange □ missed  |  magenta ◇ found in raw but lost after enhancement",
                     fontsize=10)
        fig.savefig(OUT / f"gallery_experimental_{page // 5 + 1}.png", dpi=110)
        plt.close(fig)
print(f"\nAll outputs in {OUT}")
