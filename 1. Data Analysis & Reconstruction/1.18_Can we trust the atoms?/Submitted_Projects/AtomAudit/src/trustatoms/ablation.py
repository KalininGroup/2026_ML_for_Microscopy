"""Post-hoc ablation of the FROZEN system (no refitting, no threshold changes).

1. Image ranking: starter confidence vs a detection-trust-only surrogate
   2*E[TP]/(N + E[TP]) vs the full estimated F1 (adds the missed-column term).
2. Candidate ranking: the raw-image matched-filter z-score vs the learned audit
   score, on the identical permissive candidate universe and an identical flag
   budget (per image, the same number of flags the frozen audit raised).

Same images, same failure definition (F1 < 0.8), same coverage points; CIs
resample label groups / base scenes. Writes <report>/ablation_*.csv.

    python -m trustatoms.ablation [--report outputs/report]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A

DOMAINS = ("synthetic_test", "experimental", "wei")
METHODS = ("raw", "gauss1", "gauss2", "tv")


def _load(rep, name):
    im = pd.read_parquet(rep / f"{name}_images_scored.parquet")
    cols = pd.read_parquet(rep / f"{name}_columns_scored.parquet")
    aud = pd.read_parquet(rep / f"{name}_audit_scored.parquet")
    return im, cols, aud


def _fails_at(e, conf, frac):
    k = int(np.ceil(len(e) * frac))
    acc = e.sort_values([conf, "image_id"], ascending=[False, True]).iloc[:k]
    return int((acc.f1 < 0.8).sum()), k


def image_ranking(im, n_boot=500, seed=0):
    im = im.copy()
    im["trust_only"] = np.where(im.n_pred + im.e_tp > 0, 2 * im.e_tp / (im.n_pred + im.e_tp).where(im.n_pred + im.e_tp > 0, 1), 0.0)
    rows = []
    rng = np.random.default_rng(seed)
    for m in METHODS:
        e = im[im.method == m]
        if not len(e):
            continue
        groups = e.group_id.unique()
        parts = dict(list(e.groupby("group_id")))
        boot = {k: [] for k in ("est_minus_trust", "est_minus_starter")}
        for _ in range(n_boot):
            b = pd.concat([parts[g] for g in rng.choice(groups, len(groups), replace=True)])
            b = b.assign(image_id=np.arange(len(b)).astype(str))  # resampled copies are distinct images
            boot["est_minus_trust"].append(A.aurc(b, "est_f1") - A.aurc(b, "trust_only"))
            boot["est_minus_starter"].append(A.aurc(b, "est_f1") - A.aurc(b, "starter_conf"))
        row = dict(method=m, n_images=len(e), n_groups=len(groups), n_failures=int((e.f1 < 0.8).sum()))
        for conf in ("starter_conf", "trust_only", "est_f1", "f1"):
            row[f"aurc_{conf}"] = A.aurc(e, conf)
            for frac in (0.25, 0.5, 0.75):
                nf, k = _fails_at(e, conf, frac)
                row[f"fails@{int(frac * 100)}%_{conf}"] = nf
        row["accepted@25/50/75%"] = "/".join(str(int(np.ceil(len(e) * f))) for f in (0.25, 0.5, 0.75))
        for k_, v in boot.items():
            row[f"aurc_{k_}"] = row["aurc_est_f1"] - row["aurc_" + ("trust_only" if "trust" in k_ else "starter_conf")]
            row[f"aurc_{k_}_lo"], row[f"aurc_{k_}_hi"] = np.percentile(v, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def candidate_ranking(aud, missed):
    """Raw z vs learned score on the same candidates and the same per-image flag budget."""
    rows = []
    for m in METHODS:
        a = aud[aud.method == m].copy()
        if not len(a):
            continue
        budget = a.groupby("image_id").flag.sum()
        a["flag_rawz"] = False
        for iid, g in a.groupby("image_id"):
            k = int(budget.get(iid, 0))
            if k:
                a.loc[g.nlargest(k, "cand_raw_z").index, "flag_rawz"] = True
        mm = missed[missed.method == m]
        row = dict(method=m, n_candidates=len(a), n_missed=len(mm), flag_budget=int(a.flag.sum()))
        for name, score, flag in (("learned", "p_missed", "flag"), ("raw_z", "cand_raw_z", "flag_rawz")):
            f = a[a[flag]]
            uniq, _ = A.unique_recovery(a.assign(flag=a[flag]), mm)
            row[f"auroc_{name}"] = A.auroc(a.is_missed, a[score])
            row[f"proximity_precision_{name}"] = float(f.is_missed.mean()) if len(f) else np.nan
            row[f"unique_recovered_{name}"] = int(uniq.get(m, 0))
            row[f"unique_recovery_{name}"] = float(uniq.get(m, 0)) / max(len(mm), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def main(report="outputs/report", sweep=None):
    rep = Path(report)
    sweep = Path(sweep) if sweep else rep.parent / "sweep"
    sweep_names = {"synthetic_test": "ladder-test", "experimental": "experimental", "wei": "wei"}
    img, cand = [], []
    for d in DOMAINS:
        if not (rep / f"{d}_images_scored.parquet").exists():
            continue
        im, cols, aud = _load(rep, d)
        missed = pd.read_parquet(sweep / sweep_names[d] / "missed.parquet")
        img.append(image_ranking(im).assign(dataset=d))
        cand.append(candidate_ranking(aud, missed).assign(dataset=d))
    if not img:
        raise SystemExit(
            f"ablation needs the scored tables (*_images_scored.parquet) in {rep} and the sweep tables in {sweep}; "
            "they are not shipped (size). Run `python -m trustatoms.pipeline` first. "
            "The shipped results are in ablation_image_ranking.csv and ablation_candidate_ranking.csv."
        )
    img, cand = pd.concat(img), pd.concat(cand)
    img.to_csv(rep / "ablation_image_ranking.csv", index=False)
    cand.to_csv(rep / "ablation_candidate_ranking.csv", index=False)
    return img, cand


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report", default="outputs/report")
    p.add_argument("--sweep", default=None)
    a = p.parse_args()
    i, c = main(a.report, a.sweep)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(i.round(3).to_string())
    print(c.round(3).to_string())
