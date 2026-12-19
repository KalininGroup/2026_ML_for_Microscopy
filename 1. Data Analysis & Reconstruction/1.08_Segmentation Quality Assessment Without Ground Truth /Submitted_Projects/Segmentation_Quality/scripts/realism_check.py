"""Can a classifier tell simulated placenta training examples from real candidates?

Uses exactly what the placenta model sees: within-volume z-scores of its 11 cues
(plus, in a second run, the volume context log_fill). Volumes are kept whole in
each fold. AUC 0.5 = indistinguishable, 1.0 = trivially separable.
Usage (from the repository root): python scripts/realism_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from unlabeled.config import DATASETS  # noqa: E402
from unlabeled.model import model_input  # noqa: E402

cfg = DATASETS["WL"]
train = pd.read_csv(root / "data/training/training_WL.csv")
real = pd.read_csv(root / "data/cache/cues_WL.csv")
real = real[real["volume"] > 0]
print(f"simulated rows {len(train)} in {train['volume_id'].nunique()} groups "
      f"(median {train.groupby('volume_id').size().median():.0f} per group); "
      f"real rows {len(real)} in {real['volume_id'].nunique()} volumes")

rows = {}
for label, ctx in [("z-scores only", []), ("z-scores + context", cfg["context"])]:
    c = dict(cfg, context=ctx)
    x = np.vstack([model_input(train, c), model_input(real, c)])
    y = np.r_[np.zeros(len(train)), np.ones(len(real))]
    groups = np.r_["0", train["volume_id"].to_numpy(), real["volume_id"].to_numpy()]
    for name, clf in [("logistic", make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))),
                      ("extra-trees", ExtraTreesClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1))]:
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(x, y, groups):
            pred[te] = clf.fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
        rows[(label, name)] = roc_auc_score(y, pred)
for (label, name), auc in rows.items():
    print(f"  {label:20s} {name:12s} AUC {auc:.2f}")

# Which single cue separates most (AUC of the z-score alone, folded to >= 0.5)
x = np.vstack([model_input(train, dict(cfg, context=[])), model_input(real, dict(cfg, context=[]))])
y = np.r_[np.zeros(len(train)), np.ones(len(real))]
single = {cue: max(a, 1 - a) for cue, a in ((cue, roc_auc_score(y, x[:, i])) for i, cue in enumerate(cfg["cues"]))}
print("  single cues:", ", ".join(f"{k} {v:.2f}" for k, v in sorted(single.items(), key=lambda kv: -kv[1])))
by_kind = train.groupby("kind").size()
print("  simulated kinds:", dict(by_kind))

# Control: simulated groups have ~14 candidates, real volumes 10, and group size
# limits how extreme a z-score can be. Cut every simulated group to 10 and repeat.
cfg0 = dict(cfg, context=[])
big = train[train.groupby("volume_id")["volume_id"].transform("size") >= 10]
for rep in range(3):
    t = big.groupby("volume_id").sample(n=10, random_state=rep)
    x = np.vstack([model_input(t, cfg0), model_input(real, cfg0)])
    y = np.r_[np.zeros(len(t)), np.ones(len(real))]
    groups = np.r_["0", t["volume_id"].to_numpy(), real["volume_id"].to_numpy()]
    clf = ExtraTreesClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1)
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(x, y, groups):
        pred[te] = clf.fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    top = sorted(zip(cfg0["cues"], clf.fit(x, y).feature_importances_), key=lambda kv: -kv[1])[:3]
    print(f"  equal group size (10), repeat {rep}: extra-trees AUC {roc_auc_score(y, pred):.2f}; "
          f"most used: {', '.join(k for k, _ in top)}")
