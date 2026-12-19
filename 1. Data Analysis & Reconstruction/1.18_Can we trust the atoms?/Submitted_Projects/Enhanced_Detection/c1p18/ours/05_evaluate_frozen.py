"""05 · Evaluate the FROZEN method on a held-out set (synthetic test split or experimental images).

Uses only settings saved by 04_confidence_model.py (outputs/ours/frozen). Nothing is tuned here.

    python ours/05_evaluate_frozen.py --run outputs/ours/ladder500-test --data data/prepared/ladder-500 \
        --split test --out outputs/ours/final-ladder-test

Produces:
  predictions.csv                 official format (method column), one entry per evaluated method
  official/<method>/              the organisers' scorer output (summary.json, per_image.csv, selective.csv)
  summary.csv                     metrics with scene-bootstrap 95% CIs
  paired_vs_official_gaussian.csv paired bootstrap differences vs the official Gaussian baseline
  per_noise.csv                   F1 / error per noise level
  risk_coverage.png               failure rate among accepted images vs coverage
"""

import argparse
import json
import re
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics, selective_curve
from atoms_challenge.run import evaluate

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
TOL = 2.0


def adaptive_xy(c, max_unc, max_disp):
    disp = np.hypot(c.x_rawfit - c.x_centroid, c.y_rawfit - c.y_centroid)
    use = c.fit_ok & (c.pos_unc <= max_unc) & (disp <= max_disp)
    return np.column_stack([np.where(use, c.x_rawfit, c.x_centroid), np.where(use, c.y_rawfit, c.y_centroid)])


def column_confidence(c):
    snr = c.fit_snr.where(c.fit_ok, 0).fillna(0).clip(lower=0)
    return (snr / (snr + 3.0)).to_numpy()


def main(run, data, split, out, n_boot=1000, seed=0, frozen_dir="outputs/ours/frozen"):
    frozen_dir = Path(frozen_dir)
    frozen = json.loads((frozen_dir / "frozen.json").read_text())
    models = joblib.load(frozen_dir / "confidence_models.joblib")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run = Path(run)

    images = pd.read_csv(run / "images.csv")
    columns = pd.read_csv(run / "columns.csv", low_memory=False)
    for col in ["raw_support", "fit_ok", "matched"]:
        columns[col] = columns[col].astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])
    for col in ["fit_snr", "pos_unc", "x_centroid", "y_centroid", "x_rawfit", "y_rawfit", "base_conf"]:
        columns[col] = pd.to_numeric(columns[col], errors="coerce")
    manifest = read_manifest(data, split)
    shapes = {}
    for r in manifest:
        shapes[r["image_id"]] = read_sample(data, r)[0].shape
    print(f"{len(manifest)} {split} images from {data}")

    # ---------------------------------------------------------------- predictions for every method
    present = set(images.method)
    specs = [(e, "centroid", "baseline") for e in ["raw", "gauss1"] if f"{e}+centroid" in present]  # official baselines
    specs += [(e, "adaptive", "ours") for e in frozen["enhancers"]]
    specs += [(e, "adaptive", "agree") for e in frozen["enhancers"] if e != "raw"]
    pred_rows = []
    for enh, ref, conf_kind in specs:
        name = f"{enh}+{ref}|{conf_kind}"
        cols = dict(tuple(columns[columns.method == f"{enh}+centroid"].groupby("image_id")))
        feats = images[images.method == f"{enh}+centroid"].set_index("image_id")
        X = feats[frozen["features"]].copy()
        X["median_pos_unc"] = X.median_pos_unc.fillna(frozen["median_pos_unc_fill"])
        if conf_kind == "ours":
            score = pd.Series(models[enh].predict_proba(X.to_numpy(float))[:, 1], index=feats.index)
        elif conf_kind == "agree":
            score = feats.agree_f1
        else:
            score = feats.base_image_conf
        for r in manifest:
            iid = r["image_id"]
            c = cols.get(iid)
            img_conf = float(score.loc[iid])
            if c is None or not len(c):
                pred_rows.append(dict(image_id=iid, method=name, x="", y="", confidence="", image_confidence=img_conf))
                continue
            if ref == "adaptive":
                xy = adaptive_xy(c, frozen["adaptive_max_unc"][enh], frozen["adaptive_max_disp"][enh])
                cc = column_confidence(c)
            else:
                xy = c[["x_centroid", "y_centroid"]].to_numpy()
                cc = c.base_conf.to_numpy()
            h, w = shapes[iid]
            xy[:, 0] = np.clip(xy[:, 0], 0, w - 1e-6)
            xy[:, 1] = np.clip(xy[:, 1], 0, h - 1e-6)
            pred_rows += [dict(image_id=iid, method=name, x=float(x), y=float(y), confidence=float(q),
                               image_confidence=img_conf) for (x, y), q in zip(xy, cc)]
    preds = pd.DataFrame(pred_rows)
    preds.to_csv(out / "predictions.csv", index=False)

    # ---------------------------------------------------------------- official scorer, one method at a time
    per_image = []
    for enh, ref, conf_kind in specs:
        name = f"{enh}+{ref}|{conf_kind}"
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        evaluate(data, out / "predictions.csv", out / "official" / safe, split, TOL, name)
        pi = pd.read_csv(out / "official" / safe / "per_image.csv")
        pi["method"] = name
        per_image.append(pi)
    per_image = pd.concat(per_image, ignore_index=True)
    per_image.to_csv(out / "per_image_all.csv", index=False)

    # ---------------------------------------------------------------- scene-bootstrap CIs
    rng = np.random.default_rng(seed)
    groups = per_image.group_id.unique()
    boot_groups = [rng.choice(groups, len(groups), replace=True) for _ in range(n_boot)]

    def stats(df):
        tp, fp, fn, d = df.tp.sum(), df.fp.sum(), df.fn.sum(), df.matched_distance_sum_px.sum()
        sel = {round(s["requested_coverage"], 2): s for s in selective_curve(df.to_dict("records"))}
        return dict(f1=2 * tp / (2 * tp + fp + fn), mean_err=d / tp if tp else np.nan,
                    fail_rate=(df.f1 < 0.8).mean(), acc_fail_50=sel[0.5]["accepted_failure_rate"],
                    yield_75=sel[0.75]["reliable_yield"], acc_fail_25=sel[0.25]["accepted_failure_rate"])

    by_method = {m: d.reset_index(drop=True) for m, d in per_image.groupby("method")}
    index = {m: d.groupby("group_id").indices for m, d in by_method.items()}
    point, boots = {}, {}
    for m, d in by_method.items():
        point[m] = stats(d)
        boots[m] = pd.DataFrame([stats(d.iloc[np.concatenate([index[m][g] for g in bg])]) for bg in boot_groups])
    rows = []
    for m in by_method:
        row = {"method": m, "n_images": len(by_method[m])}
        for k, v in point[m].items():
            lo, hi = np.nanpercentile(boots[m][k], [2.5, 97.5])
            row[k] = v
            row[k + "_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("method")
    summary.to_csv(out / "summary.csv")
    print("\n=== Frozen-method results with scene-bootstrap 95% CIs ===")
    print(summary.round(4).to_string())

    ref_name = "gauss1+centroid|baseline" if "gauss1+centroid|baseline" in by_method else "raw+centroid|baseline"
    paired = []
    for m in by_method:
        if m == ref_name:
            continue
        diff = boots[m] - boots[ref_name]
        row = {"method": m}
        for k in ["f1", "mean_err", "acc_fail_50", "yield_75"]:
            lo, hi = np.nanpercentile(diff[k], [2.5, 97.5])
            row[f"d_{k}"] = point[m][k] - point[ref_name][k]
            row[f"d_{k}_ci"] = f"[{lo:+.3f}, {hi:+.3f}]"
        paired.append(row)
    paired = pd.DataFrame(paired).set_index("method")
    paired.to_csv(out / f"paired_vs_{'official_gaussian' if ref_name.startswith('gauss1') else 'official_raw'}.csv")
    print(f"\n=== Paired differences vs {ref_name} (CI excluding 0 = significant) ===")
    print(paired.round(4).to_string())

    # ---------------------------------------------------------------- per noise level
    g = per_image.groupby(["method", "noise_level"])[["tp", "fp", "fn", "matched_distance_sum_px"]].sum()
    g["f1"] = 2 * g.tp / (2 * g.tp + g.fp + g.fn)
    g["mean_err"] = g.matched_distance_sum_px / g.tp
    per_noise = g[["f1", "mean_err"]].unstack("method")
    per_noise.to_csv(out / "per_noise.csv")
    if per_image.noise_level.nunique() > 1:
        print("\n=== F1 per noise level ===")
        print(per_noise["f1"].round(3).to_string())
        print("\n=== Mean matched error (px) per noise level ===")
        print(per_noise["mean_err"].round(3).to_string())

    # ---------------------------------------------------------------- risk-coverage plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    for ax, thr in zip(axes, [0.8, 0.95]):
        for m, d in by_method.items():
            order = np.argsort(-d.image_confidence.to_numpy(), kind="stable")
            fail = (d.f1.to_numpy()[order] < thr).astype(float)
            ax.plot(np.arange(1, len(d) + 1) / len(d), np.cumsum(fail) / np.arange(1, len(d) + 1),
                    ls="--" if m.endswith("baseline") else "-", label=m)
        ax.set_xlabel("coverage (fraction of images accepted, most confident first)")
        ax.set_ylabel(f"failure rate among accepted (F1 < {thr})")
        ax.set_title(f"{Path(data).name} / {split}", fontsize=10)
    axes[0].legend(fontsize=7)
    fig.savefig(out / "risk_coverage.png", dpi=130)
    print(f"\nAll outputs in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--frozen", default="outputs/ours/frozen")
    a = ap.parse_args()
    main(a.run, a.data, a.split, a.out, a.n_boot, frozen_dir=a.frozen)
