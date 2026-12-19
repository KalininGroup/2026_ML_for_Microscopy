"""Can a model recover the virus from a trajectory fingerprint?

A feasibility probe, not a deliverable. The question is not "what accuracy can
we reach" -- with 66 k tracks any classifier reaches a high number -- but
"what is that number measuring". Three evaluation protocols are run on the
SAME model and the SAME features, and they differ only in how the test set is
separated from the training set:

  random    tracks split at random. Tracks of one well share a monolayer, a
            labelling batch and a focus; the model can memorise the well.
            This is the protocol that leaks, and it is reported to show how
            much it leaks.
  by well   GroupKFold on well_id: never test on a well that was trained on,
            but still train and test inside the same imaging day.
  by day    train on 5 March, test on 13 March, and the reverse. The only
            protocol that answers the biological question, because the day
            effect exceeds every descriptor's condition effect.

A fourth control asks the model to predict the IMAGING DAY from the same
features. If day is easier to predict than virus, the fingerprint is mostly a
record of the session.

    python ml_feasibility.py

Writes out/ml_feasibility.csv.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402

warnings.filterwarnings("ignore")
OUT = HERE / "out"
CALU = "Calu-3"
FEATS = ["alpha", "log_msd1", "log_Rg", "straightness", "turn_meancos",
         "nongauss", "asphericity", "msd_ratio_8_1"] + \
        [f"occ_{s}" for s in ("immobile", "confined", "free", "directed")] + \
        ["switch_rate_s", "n_runs"]


def models():
    return {
        "logistic": make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=2000, C=1.0)),
        "gbm": HistGradientBoostingClassifier(max_iter=200, random_state=0),
    }


def _auc(mk, Xtr, ytr, Xte, yte):
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan
    m = mk()
    m.fit(Xtr, ytr)
    return roc_auc_score(yte, m.predict_proba(Xte)[:, 1])


def evaluate(df: pd.DataFrame, label: str, name: str) -> list[dict]:
    """Run all three protocols for one binary task."""
    d = df.dropna(subset=FEATS + [label]).copy()
    X = d[FEATS].to_numpy(float)
    y = d[label].to_numpy()
    wells = d["well_id"].to_numpy()
    days = d["experiment"].to_numpy()
    rows = []
    for mname, _ in models().items():
        mk = (lambda n=mname: models()[n])

        # --- random split (leaks the well)
        aucs = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            aucs.append(_auc(mk, X[tr], y[tr], X[te], y[te]))
        rows.append(dict(task=name, model=mname, protocol="random tracks",
                         auc=np.nanmean(aucs), n=len(d),
                         note="leaks: same wells in train and test"))

        # --- grouped by well
        ng = len(np.unique(wells))
        if ng >= 4:
            aucs = []
            for tr, te in GroupKFold(n_splits=min(4, ng)).split(X, y, groups=wells):
                aucs.append(_auc(mk, X[tr], y[tr], X[te], y[te]))
            rows.append(dict(task=name, model=mname, protocol="held-out well",
                             auc=np.nanmean(aucs), n=len(d),
                             note="same imaging day in train and test"))

        # --- across days
        ud = sorted(set(days))
        if len(ud) == 2:
            aucs = []
            for a, b in ((0, 1), (1, 0)):
                tr, te = days == ud[a], days == ud[b]
                aucs.append(_auc(mk, X[tr], y[tr], X[te], y[te]))
            rows.append(dict(task=name, model=mname, protocol="held-out day",
                             auc=np.nanmean(aucs), n=len(d),
                             note=f"{np.nanmin(aucs):.3f} / {np.nanmax(aucs):.3f} "
                                  "per direction"))
    return rows


def main():
    m, _ = analyze.track_table(40, root=Path(".."))
    m = m.dropna(subset=["condition"])
    print(f"{len(m):,} tracks, {m.well_id.nunique()} wells")

    cal = m[m.cell_line == CALU]
    tasks = []
    sars = cal[cal.variant.isin(["Omicron BA.1", "Wuhan (ancestral)"])].copy()
    sars["y"] = (sars.variant == "Omicron BA.1").astype(int)
    tasks.append((sars, "y", "Omicron vs Wuhan (Calu-3)"))

    nl = cal[cal.variant == "NL63"].copy()
    nl["y"] = (nl.virus_state == "active").astype(int)
    tasks.append((nl, "y", "NL63 active vs inactive (Calu-3)"))

    cl = m[m.variant == "Wuhan (ancestral)"].copy()
    cl["y"] = (cl.cell_line == "LLC").astype(int)
    tasks.append((cl, "y", "LLC vs Calu-3 (Wuhan) [confounded with day]"))

    ctrl = cal.copy()
    ctrl["y"] = (ctrl.experiment == "240313_Calu3_D2").astype(int)
    tasks.append((ctrl, "y", "CONTROL: which imaging day?"))

    rows = []
    for df, lab, name in tasks:
        print(f"  {name} ... n={len(df):,}")
        rows += evaluate(df, lab, name)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "ml_feasibility.csv", index=False)

    print("\n=== AUC (0.5 = chance) ===")
    piv = res.pivot_table(index=["task", "model"], columns="protocol", values="auc")
    piv = piv.reindex(columns=["random tracks", "held-out well", "held-out day"])
    print(piv.round(3).to_string())
    return res


if __name__ == "__main__":
    main()
