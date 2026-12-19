"""Summaries, confidence-model fitting and application, main-track selection, contract rows."""

import pickle

import numpy as np
import pandas as pd

from . import config, evaluate, selective
from .confidence import ColumnConfidence, DomainGuard, ImageConfidence
from .data import manifest
from .pipeline import load_det
from .store import Store
from .study import column_table, image_table, raw_desc_table


def summary(table, by=("method", "detector"), boot=True, n=1000):
    """Full-coverage metrics per group, with scene-bootstrap 95 % intervals."""
    rows = []
    for key, sub in table.groupby(list(by)):
        rec = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        rec.update(n_images=len(sub), f1=evaluate.pooled_f1(sub),
                   precision=evaluate.pooled_precision(sub), recall=evaluate.pooled_recall(sub),
                   missed=int(sub.fn.sum()), extra=int(sub.fp.sum()),
                   mean_error_px=evaluate.pooled_err(sub),
                   median_error_px=float(np.nanmedian(sub.median_error_px)),
                   failure_rate=float(np.mean(sub.f1 < config.FAIL_F1)))
        if boot:
            lo, hi = evaluate.bootstrap_groups(sub, evaluate.pooled_f1, n=n)
            elo, ehi = evaluate.bootstrap_groups(sub, evaluate.pooled_err, n=n)
            rec.update(f1_lo=lo, f1_hi=hi, err_lo=elo, err_hi=ehi)
        rows.append(rec)
    return pd.DataFrame(rows)


def select_main(tables):
    """Main track = best (enhancer, fixed detector) by dev-calib pooled F1 (ties: lower error)."""
    t = pd.concat([tb[tb.subsplit == "dev-calib"] for tb in tables])
    s = summary(t, boot=False).sort_values(["f1", "mean_error_px"], ascending=[False, True])
    best = s.iloc[0]
    return dict(method=str(best.method), detector=str(best.detector),
                dev_calib_f1=float(best.f1), ranking=s[["method", "detector", "f1", "mean_error_px"]]
                .round(4).to_dict("records"))


def _model_path(det):
    return config.MODELS / f"confidence_{det}.pkl"


def fit_confidence(ds, ladder_dir, det, methods, col_methods, workers=8):
    """Fit and save the image model, column model and domain guard for detector `det`,
    on dev-calib scenes only."""
    path = _model_path(det)
    if path.exists():
        return load_confidence(det)
    img = image_table(ds, ladder_dir, methods, det, "dev-calib", workers=workers)
    cols = column_table(ds, ladder_dir, det, "dev-calib", methods=col_methods, workers=workers)
    desc = raw_desc_table(ds, ladder_dir, "dev-calib", workers)
    models = dict(
        image=ImageConfidence().fit(img),
        column=ColumnConfidence().fit(cols),
        domain=DomainGuard().fit(desc),
        detector=det, col_methods=tuple(col_methods))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(models, fh)
    return models


def load_confidence(det):
    with _model_path(det).open("rb") as fh:
        return pickle.load(fh)


def apply_confidence(ds, ds_dir, det, methods, models, subsplit, labelled=True, workers=8):
    """Frozen models -> per-image confidence (raw and domain-capped) and per-column outputs."""
    img = image_table(ds, ds_dir, methods, det, subsplit, labelled=labelled, workers=workers)
    img = img.copy()
    img["conf_model"] = models["image"].predict(img)
    flags = models["domain"].flags(raw_desc_table(ds, ds_dir, subsplit, workers))
    img = img.merge(flags, on="image_id", how="left")
    img["conf"] = DomainGuard.apply(img.conf_model.values, img.harder_than_dev.values)
    cols = column_table(ds, ds_dir, det, subsplit, methods=models["col_methods"],
                        labelled=labelled, workers=workers).copy()
    p, e = models["column"].predict(cols)
    cols["p_true"], cols["err_bound"] = p, e
    return img, cols


def selective_report(img, signals, by=("method",), subsplit="eval"):
    """Risk-coverage scores for several image scores, per group."""
    rows = []
    d = img[img.subsplit == subsplit] if subsplit else img
    for key, sub in d.groupby(list(by)):
        fail = (sub.f1 < config.FAIL_F1).astype(float).values
        for sig in signals:
            if sig not in sub or sub[sig].isna().any():
                continue
            rec = dict(zip(by, key if isinstance(key, tuple) else (key,)))
            rec["signal"] = sig
            rec.update(selective.selective_scores(sub[sig].values, fail, sub.image_id.values))
            rows.append(rec)
    return pd.DataFrame(rows)


def contract_rows(ds, ds_dir, method, det, img, cols, subsplit=None):
    """Rows for `contract.write_predictions` (one image per row, all manifest images)."""
    st = Store(ds)
    conf = img[img.method == method].set_index("image_id").conf
    c_all = cols[cols.method == method]
    by_img = {k: v for k, v in c_all.groupby("image_id")}
    out = []
    for iid in manifest(ds_dir, subsplit).image_id:
        d = load_det(st, det, method, "main", iid)
        c = by_img.get(iid)
        pc = (c.p_true.values if c is not None and len(c) == len(d["xy"])
              else np.full(len(d["xy"]), 0.5))
        out.append(dict(image_id=iid, xy=d["xy"], confidence=pc,
                        image_confidence=float(conf.get(iid, 0.0)), method=f"{method}+{det}"))
    return out
