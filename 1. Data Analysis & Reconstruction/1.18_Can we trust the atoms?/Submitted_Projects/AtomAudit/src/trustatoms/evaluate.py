"""Freeze-and-evaluate: fit trust + audit models on synthetic validation, apply
them unchanged to synthetic test and to the experimental images, and write
tables, figures and challenge-format prediction CSVs.

Usage: python -m trustatoms.evaluate --val V --test T --exp E --out OUT
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A

MAIN = ["raw", "gauss0.5", "gauss1", "gauss2", "median3", "tv", "wavelet", "nlm", "bilateral", "bm3d"]
TRUSTED = ["raw", "gauss0.5", "gauss1", "gauss2", "median3", "tv", "wavelet", "nlm"]
SCALE_PX = 14  # 90th percentile of per-scene median spacing in the synthetic validation scenes
SPACING_BINS = [5, 7, 8, 10, 12, 16, 24, 100]


def load(d):
    d = Path(d)
    return (
        pd.read_parquet(d / "images.parquet"),
        pd.read_parquet(d / "columns.parquet"),
        pd.read_parquet(d / "missed.parquet"),
        pd.read_parquet(d / "audit.parquet"),
    )


def recall_by_spacing(cols, missed):
    tp = cols[cols.tp]
    out = {}
    for m in MAIN:
        a = pd.cut(tp[tp.method == m].ref_nn_abs, SPACING_BINS).value_counts().sort_index()
        b = pd.cut(missed[missed.method == m].ref_nn_abs, SPACING_BINS).value_counts().sort_index()
        out[m] = a / (a + b)
    df = pd.DataFrame(out)
    df["n_reference"] = (a + b).values
    df.index = df.index.astype(str)
    return df


def interior(cols, px=2.0):
    return cols[cols.border >= px]


def domain_report(name, images, cols, missed, audit, trust, audit_models, out, dataset=None, gate=None):
    res = {}
    if gate is not None:
        g = A.gated(images, gate)
        rows = []
        for label, df in [("raw", images[images.method == "raw"]), ("gauss1", images[images.method == "gauss1"]), ("gated", g)]:
            p = A.pooled(df)
            lo, hi = A.scene_bootstrap(df, lambda d: A.pooled(d).f1, n=300)
            rows.append(dict(pipeline=label, f1=p.f1, f1_lo=lo, f1_hi=hi, mean_err_px=p.mean_err_px, image_fail_rate=p.image_fail_rate, n_images_smoothed=int((images[images.method == "raw"].white_sigma > gate).sum()) if label == "gated" else np.nan))
        for ref in ("gauss1", "raw"):
            both = pd.concat([g, images[images.method == ref]])
            st = lambda d, ref=ref: A.pooled(d[d.method == "gated"]).f1 - A.pooled(d[d.method == ref]).f1
            lo, hi = A.scene_bootstrap(both, st, n=500)
            rows.append(dict(pipeline=f"gated minus {ref} (paired)", f1=st(both), f1_lo=lo, f1_hi=hi))
        pd.DataFrame(rows).to_csv(out / f"{name}_noise_gate.csv", index=False)
        res["noise_gate"] = pd.DataFrame(rows).round(4).to_dict("records")
    cols = A.apply_trust(cols, trust)
    audit = A.apply_audit(audit, audit_models)
    est = A.estimated_f1(images, cols, audit)
    # 1. full-coverage detection/localization with scene-bootstrap CI
    tab = A.by_method(images).loc[MAIN]
    ci = {m: A.scene_bootstrap(images[images.method == m], lambda d: A.pooled(d).f1, n=300) for m in MAIN}
    tab["f1_lo"] = [ci[m][0] for m in MAIN]
    tab["f1_hi"] = [ci[m][1] for m in MAIN]
    tab.to_csv(out / f"{name}_full_coverage.csv")
    res["full_coverage"] = tab.round(4).reset_index().to_dict("records")
    # paired raw -> gauss1 delta (the starter comparison)
    d, lohi = A.paired_delta_ci(images, "raw", "gauss1", "f1", n=300)
    res["gauss1_minus_raw_f1"] = dict(delta=d, lo=lohi[0], hi=lohi[1])
    # 1b. Wei: per-material strata and calibrated nm errors (images carry pixel_size)
    mat = Path(dataset) / "materials.csv" if dataset is not None else None
    if mat is not None and mat.exists():
        meta = pd.read_csv(mat)[["image_id", "Material_orientation"]]
        im2 = images.merge(meta, on="image_id")
        strata = A.by_method(im2[im2.method.isin(MAIN)], ["Material_orientation"])
        strata["mean_err_nm_per_image"] = im2.groupby(["method", "Material_orientation"]).mean_error_nm.mean()
        strata.to_csv(out / f"{name}_by_material.csv")
        from atoms_challenge.data import read_manifest

        px = {r["image_id"]: float(r["pixel_size_nm"]) for r in read_manifest(dataset) if r["pixel_size_nm"]}
        images = images.assign(mean_error_nm=images.mean_error_px * images.image_id.map(px))
        im2 = images.merge(meta, on="image_id")
        strata["mean_err_nm_per_image"] = im2.groupby(["method", "Material_orientation"]).mean_error_nm.mean()
        strata.to_csv(out / f"{name}_by_material.csv")
        nm = images.groupby("method").mean_error_nm.agg(["mean", "median", "count"]).loc[MAIN]
        nm.to_csv(out / f"{name}_error_nm.csv")
        res["error_nm_per_image"] = nm.round(4).reset_index().to_dict("records")
    # 2. per noise level (synthetic only meaningful)
    if images.noise_level.nunique() > 1:
        per = A.by_method(images, ["noise_level"])
        per.to_csv(out / f"{name}_per_noise.csv")
    # 3. where columns are lost: recall vs true spacing
    rbs = recall_by_spacing(cols, missed)
    rbs.to_csv(out / f"{name}_recall_by_spacing.csv")
    res["recall_by_spacing"] = rbs.round(3).reset_index().to_dict("records")
    # 4. extra columns: how many sit in the 2-px frame band
    fp = cols[~cols.tp]
    res["extra_columns_at_border"] = {
        m: dict(total=int((fp.method == m).sum()), within_2px_of_edge=int(((fp.method == m) & (fp.border < 2)).sum()))
        for m in MAIN
    }
    # 5. column trust: AUROC for 'is a real column' + error vs retained columns
    col_rows, cov_rows = [], []
    for m in TRUSTED:
        c = cols[cols.method == m]
        ci_ = interior(c)
        col_rows.append(
            dict(
                method=m,
                n_columns=len(c),
                n_extra=int((~c.tp).sum()),
                auroc_trust=A.auroc(c.tp, c.p_true),
                auroc_starter=A.auroc(c.tp, c.conf_starter),
                auroc_persistence=A.auroc(c.tp, c.persistence),
                auroc_raw_z=A.auroc(c.tp, c.raw_z),
                n_extra_interior=int((~ci_.tp).sum()),
                auroc_trust_interior=A.auroc(ci_.tp, ci_.p_true),
                err_spearman_scatter=float(c[c.tp][["err", "boot_scatter"]].corr("spearman").iloc[0, 1]),
            )
        )
        for score in ["p_true", "conf_starter"]:
            cc = A.column_coverage(c, score)
            cc["method"], cc["score"] = m, score
            cov_rows.append(cc)
    pd.DataFrame(col_rows).to_csv(out / f"{name}_column_trust.csv", index=False)
    pd.concat(cov_rows).to_csv(out / f"{name}_column_coverage.csv", index=False)
    res["column_trust"] = pd.DataFrame(col_rows).round(3).to_dict("records")
    # 6. missed-column audit
    aud_rows = []
    uniq_by_method, uniq_by_image = A.unique_recovery(audit, missed)
    for m in TRUSTED:
        a = audit[audit.method == m]
        n_missed = int((missed.method == m).sum())
        flagged = a[a.flag]
        aud_rows.append(
            dict(
                method=m,
                n_missed=n_missed,
                n_candidates=len(a),
                flag_threshold=audit_models[m][1] if m in audit_models else np.nan,
                auroc=A.auroc(a.is_missed, a.p_missed),
                flags=len(flagged),
                flags_near_missed=int(flagged.is_missed.sum()),
                proximity_precision=int(flagged.is_missed.sum()) / max(len(flagged), 1),
                distinct_missed_recovered=int(uniq_by_method.get(m, 0)),
                unique_recovery=float(uniq_by_method.get(m, 0)) / max(n_missed, 1),
                expected_missed=float(a.p_missed.sum()),
            )
        )
    pd.DataFrame(aud_rows).to_csv(out / f"{name}_audit.csv", index=False)
    res["audit"] = pd.DataFrame(aud_rows).round(3).to_dict("records")
    # 7. image-level selective evaluation: starter heuristic vs estimated F1
    sel_rows, img_rows = [], []
    for m in TRUSTED:
        e = est[est.method == m]
        for conf in ["starter_conf", "est_f1"]:
            s = A.selective(e, conf)
            s["method"], s["confidence"] = m, conf
            sel_rows.append(s)
        img_rows.append(
            dict(
                method=m,
                n_images=len(e),
                n_failures=int((e.f1 < 0.8).sum()),
                aurc_starter=A.aurc(e, "starter_conf"),
                aurc_est_f1=A.aurc(e, "est_f1"),
                aurc_oracle=A.aurc(e, "f1"),
                est_f1_mae=float((e.est_f1 - e.f1).abs().mean()),
                est_f1_spearman=float(e[["est_f1", "f1"]].corr("spearman").iloc[0, 1]),
                starter_spearman=float(e[["starter_conf", "f1"]].corr("spearman").iloc[0, 1]),
            )
        )
    pd.concat(sel_rows).to_csv(out / f"{name}_selective.csv", index=False)
    fixed = []
    for m in TRUSTED:
        e = est[est.method == m]
        for frac in (0.25, 0.5, 0.75, 1.0):
            k = int(np.ceil(len(e) * frac))
            for conf in ("starter_conf", "est_f1"):
                acc = e.sort_values([conf, "image_id"], ascending=[False, True]).iloc[:k]
                nf = int((acc.f1 < 0.8).sum())
                fixed.append(dict(method=m, coverage=frac, accepted=k, ranking=conf, accepted_failures=nf, accepted_successes=k - nf, reliable_yield=f"{k - nf}/{len(e)}"))
    pd.DataFrame(fixed).to_csv(out / f"{name}_fixed_coverage.csv", index=False)
    pd.DataFrame(img_rows).to_csv(out / f"{name}_image_confidence.csv", index=False)
    res["image_confidence"] = pd.DataFrame(img_rows).round(4).to_dict("records")
    if dataset is not None:
        rr = A.audit_restore_rescored(dataset, cols, audit, TRUSTED)
        before = A.by_method(images[images.method.isin(TRUSTED)])
        after = A.by_method(rr)
        tab = pd.DataFrame(
            dict(
                f1_before=before.f1,
                f1_after=after.f1,
                precision_after=after.precision,
                recall_after=after.recall,
                mean_err_before=before.mean_err_px,
                mean_err_after=after.mean_err_px,
                n_restored=rr.groupby("method").n_restored.sum(),
            )
        )
        tab.to_csv(out / f"{name}_audit_restore.csv")
        res["audit_restore"] = tab.round(4).reset_index().to_dict("records")
    if dataset is not None:  # stratify by the reference lattice scale
        from scipy.spatial import cKDTree

        from atoms_challenge.data import read_manifest, read_sample

        spacing = {}
        for r in read_manifest(dataset):
            if r["image_id"] in set(images.image_id):
                _, xy = read_sample(dataset, r)
                spacing[r["image_id"]] = float(np.median(cKDTree(xy).query(xy, 2)[0][:, 1])) if len(xy) > 2 else np.nan
        stratum = pd.Series(spacing).le(SCALE_PX).map({True: f"<={SCALE_PX}px", False: f">{SCALE_PX}px"})
        srows = []
        for st in sorted(stratum.unique()):
            ids = set(stratum[stratum == st].index)
            for m in TRUSTED:
                e = est[(est.method == m) & est.image_id.isin(ids)]
                c = cols[(cols.method == m) & cols.image_id.isin(ids)]
                a = audit[(audit.method == m) & audit.image_id.isin(ids)]
                srows.append(
                    dict(
                        stratum=st, method=m, n_images=len(e), n_groups=e.group_id.nunique(),
                        f1=A.pooled(e).f1, n_failures=int((e.f1 < 0.8).sum()),
                        auroc_trust=A.auroc(c.tp, c.p_true), auroc_starter=A.auroc(c.tp, c.conf_starter),
                        audit_auroc=A.auroc(a.is_missed, a.p_missed), audit_flags=int(a.flag.sum()),
                        audit_flags_near_missed=int((a.flag & a.is_missed).sum()),
                        distinct_missed_recovered=int(sum(v for (i, mm), v in uniq_by_image.items() if mm == m and i in ids)),
                        n_missed=int(((missed.method == m) & missed.image_id.isin(ids)).sum()),
                        aurc_est_f1=A.aurc(e, "est_f1"), aurc_starter=A.aurc(e, "starter_conf"), aurc_oracle=A.aurc(e, "f1"),
                    )
                )
        pd.DataFrame(srows).to_csv(out / f"{name}_by_scale.csv", index=False)
        res["by_scale"] = pd.DataFrame(srows).round(4).to_dict("records")
    est.to_parquet(out / f"{name}_images_scored.parquet")
    cols.to_parquet(out / f"{name}_columns_scored.parquet")
    audit.to_parquet(out / f"{name}_audit_scored.parquet")
    # 8. challenge-format predictions (one CSV per method, image_confidence = est_f1)
    pred_dir = out / f"{name}_predictions"
    pred_dir.mkdir(exist_ok=True)
    for m in TRUSTED:
        e = est[est.method == m].set_index("image_id").est_f1
        c = cols[cols.method == m]
        rows = [
            dict(image_id=r.image_id, x=r.x, y=r.y, confidence=r.p_true, image_confidence=e[r.image_id])
            for r in c.itertuples()
        ]
        for iid in set(e.index) - set(c.image_id):
            rows.append(dict(image_id=iid, x="", y="", confidence="", image_confidence=e[iid]))
        pd.DataFrame(rows).to_csv(pred_dir / f"{m}.csv", index=False)
    return res


def main(val, test, exp, out, test_data=None, exp_data=None, wei=None, wei_data=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    vi, vc, vm, va = load(val)
    trust = A.fit_trust(vc[vc.method.isin(TRUSTED)])
    audit_models = A.fit_audit(va[va.method.isin(TRUSTED)])
    with open(out / "frozen_models.pkl", "wb") as fh:
        pickle.dump(dict(trust=trust, audit=audit_models), fh)
    coefs = {}
    for m, c in vc[vc.method.isin(TRUSTED)].groupby("method"):
        f = A.available(c, A.COL_FEATURES)
        lin = A._fit(c[f].to_numpy(), c.tp.to_numpy(), linear=True)
        coefs[m] = dict(zip(f, np.round(lin[-1].coef_[0], 3).tolist()))
    gate = A.fit_noise_gate(vi)
    summary = dict(
        noise_gate_sigma=gate,
        protocol="Trust and audit models fitted on synthetic validation scenes only, then frozen. "
        "Synthetic test and experimental results are reported separately.",
        trust_coefficients_standardized=coefs,
    )
    for name, d, ds in [("synthetic_test", test, test_data), ("experimental", exp, exp_data), ("wei", wei, wei_data)]:
        if d and Path(d, "images.parquet").exists():
            summary[name] = domain_report(name, *load(d), trust, audit_models, out, ds, gate)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--val", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--exp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--test-data", default=None)
    p.add_argument("--exp-data", default=None)
    p.add_argument("--wei", default=None)
    p.add_argument("--wei-data", default=None)
    a = p.parse_args()
    main(a.val, a.test, a.exp, a.out, a.test_data, a.exp_data, a.wei, a.wei_data)
