"""Stage 9 summary figure: held-out accuracy of physical, classical and neural bond-state models.

    python scripts/run_stage9_figure.py
Reads results/stage4/lomo_metrics_by_movie.csv and results/stage9/{lomo_results,tune_logreg,tune_bilstm}.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phagekin import plotting
from phagekin.config import CAT, FIGURES, RESULTS, TEXT2

plotting.setup()
import matplotlib.pyplot as plt  # noqa: E402

FIG = FIGURES / "stage9"; FIG.mkdir(parents=True, exist_ok=True)
s4 = pd.read_csv(RESULTS / "stage4" / "lomo_metrics_by_movie.csv")
s9 = pd.read_csv(RESULTS / "stage9" / "lomo_results.csv")
rows = []
for meth, lab, grp in [("threshold", "threshold", "classical"), ("rolling+median", "rolling MSD + median", "classical"),
                       ("std-HMM (MAP)", "standard HMM", "classical"), ("old pipeline v6", "old pipeline v6", "classical"),
                       ("CT-HMM (MAP)", "CT-HMM, homogeneous D", "physical"),
                       ("CT-HMM het (MAP)", "CT-HMM, heterogeneous D", "physical")]:
    for _, r in s4[s4["method"] == meth].iterrows():
        rows.append(dict(label=lab, group=grp, movie=r["movie_id"], acc=r["exact_acc"]))


def add9(tag, training, method, lab, grp):
    g = s9[(s9["tag"] == tag) & (s9["training"] == training) & (s9["method"] == method)]
    for _, r in g.iterrows():
        rows.append(dict(label=lab, group=grp, movie=r["movie_id"], acc=r["exact_acc"]))


f = RESULTS / "stage9" / "tune_logreg.csv"
if f.exists():
    for _, r in pd.read_csv(f).query("model == 'logreg only'").iterrows():
        rows.append(dict(label="logistic regression (tuned C)", group="neural", movie=r["movie_id"], acc=r["exact_acc"]))
add9("local MLP emission", "sim + fine-tune", "neural only", "local MLP (per-row)", "neural")
add9("TCN", "sim + fine-tune", "neural only", "TCN, sim + fine-tune", "neural")
add9("main", "real only", "neural only", "BiLSTM, real movies only", "neural")
add9("main", "sim only", "neural only", "BiLSTM, simulations only", "neural")
add9("main", "sim + fine-tune", "neural only", "BiLSTM, sim + fine-tune", "neural")
f = RESULTS / "stage9" / "tune_bilstm.csv"
if f.exists():
    for _, r in pd.read_csv(f).iterrows():
        rows.append(dict(label="BiLSTM, tuned (nested)", group="neural", movie=r["movie_id"], acc=r["exact_acc"]))
add9("main", "sim + fine-tune", "neural + CT transitions", "BiLSTM + CT transitions", "hybrid")
add9("main", "sim + fine-tune", "neural x physical (PoE)", "BiLSTM x physical (nested λ)", "hybrid")
d = pd.DataFrame(rows)
order = list(dict.fromkeys(d["label"]))
col = {"classical": TEXT2, "physical": CAT[0], "neural": CAT[1], "hybrid": CAT[4]}

abl = s9[(s9["method"] == "neural only") & (s9["training"] == "sim only")]
abl_order = [t for t in ["main", "no multiscale", "no local MSD", "no context", "step only", "absolute units", "TCN"]
             if t in set(abl["tag"])]

fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
ax = axs[0]
for i, lab in enumerate(order):
    g = d[d["label"] == lab]
    c = col[g["group"].iloc[0]]
    ax.plot(g["acc"], np.full(len(g), i), "o", color=c, ms=4, alpha=0.5, markeredgecolor="white", lw=0)
    ax.plot([g["acc"].mean()], [i], "D", color=c, ms=7, markeredgecolor="white")
    ax.text(g["acc"].mean(), i - 0.22, f"{g['acc'].mean():.3f}", ha="center", va="bottom", fontsize=7, color="#333333")
phys = d[d["label"] == "CT-HMM, heterogeneous D"]["acc"].mean()
ax.axvline(phys, color=CAT[0], lw=0.8, ls=":")
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("held-out exact accuracy (leave-one-movie-out; dots = movies, diamond = mean)")
ax.set_title("Bond-state accuracy on the three labelled movies", fontsize=9)
for grp, lab in [("classical", "classical baselines"), ("physical", "physical CT-HMM"), ("neural", "neural / statistical"),
                 ("hybrid", "neural + CT-HMM decoding")]:
    ax.plot([], [], "D", color=col[grp], label=lab)
ax.legend(fontsize=7, loc="lower left")
ax = axs[1]
for i, t in enumerate(abl_order):
    g = abl[abl["tag"] == t]
    ax.plot(g["exact_acc"], np.full(len(g), i), "o", color=CAT[1], ms=4, alpha=0.5, markeredgecolor="white")
    ax.plot([g["exact_acc"].mean()], [i], "D", color=CAT[1], ms=7, markeredgecolor="white")
    ax.text(g["exact_acc"].mean(), i - 0.12, f"{g['exact_acc'].mean():.3f}", ha="center", va="bottom", fontsize=7, color="#333333")
ax.axvline(phys, color=CAT[0], lw=0.8, ls=":", label="physical CT-HMM (het)")
ax.set_yticks(range(len(abl_order)))
ax.set_yticklabels([{"main": "BiLSTM, all features"}.get(t, t) for t in abl_order], fontsize=8); ax.invert_yaxis()
ax.set_xlabel("held-out exact accuracy (simulation-trained)")
ax.set_title("Neural ablations: features and architecture", fontsize=9); ax.legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "s9_neural_vs_physical.png"); plt.close(fig)
summary = d.groupby("label", sort=False)["acc"].agg(["mean", "min", "max", "count"]).round(3)
summary.to_csv(RESULTS / "stage9" / "accuracy_summary.csv")
print(summary.to_string())
