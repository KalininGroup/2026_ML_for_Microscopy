"""Preparatory Task 1/2, addendum - separating the inoculum contrast from the
day contrast it is confounded with.

Every different-inoculum well pair available in this experiment falls on D1,
and every same-inoculum pair except one falls on D2. A raw different-versus-
same comparison therefore also compares D1 against D2. This script reports
both contrasts side by side, and the only within-day version of the contrast
the design supports.

Nothing is refitted and no new distance is computed: the per-model distances
written by d10_inoculum.py are regrouped.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dayfx.config import OUT, P, ensure_out
from vfpfull.ckpt import Progress

ensure_out()
LOG = OUT / "logs" / "task10b_confound.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Preparatory task 1/2 addendum - inoculum / day confound", 3, LOG)

D = pd.read_csv(OUT / "tables" / "t10_pair_distances.csv")
S = D[(D.analysis != "reference") & D.sufficient_support].copy()
MET = "ratio_movie_between_over_within"


def by(col):
    return S.pivot_table(index="model_id", columns=col, values=MET, aggfunc="median")


rows = []
k = by("kind")
rows.append({"contrast": "different_inoculum minus same_inoculum (all 8 pairs)",
             "group_A": "different_inoculum", "group_B": "same_inoculum",
             "n_pairs_A": S[S.kind == "different_inoculum"].pair.nunique(),
             "n_pairs_B": S[S.kind == "same_inoculum"].pair.nunique(),
             "median_A": k.different_inoculum.median(),
             "median_B": k.same_inoculum.median(),
             "median_difference": (k.different_inoculum - k.same_inoculum).median(),
             "n_models_A_greater": int((k.different_inoculum > k.same_inoculum).sum()),
             "n_models": len(k),
             "confounded_with": "day (all different-inoculum pairs are D1; "
                                "3 of 5 same-inoculum pairs are D2)"})
d = by("day")
rows.append({"contrast": "D1 minus D2 (all 8 pairs)", "group_A": "D1", "group_B": "D2",
             "n_pairs_A": S[S.day == "D1"].pair.nunique(),
             "n_pairs_B": S[S.day == "D2"].pair.nunique(),
             "median_A": d.D1.median(), "median_B": d.D2.median(),
             "median_difference": (d.D1 - d.D2).median(),
             "n_models_A_greater": int((d.D1 > d.D2).sum()), "n_models": len(d),
             "confounded_with": "inoculum (all three different-inoculum pairs "
                                "are D1) and with acquisition setting"})
S1 = S[S.day == "D1"]
k1 = S1.pivot_table(index="model_id", columns="kind", values=MET, aggfunc="median")
rows.append({"contrast": "different minus same inoculum, WITHIN D1 only",
             "group_A": "different_inoculum (D1)", "group_B": "same_inoculum (D1)",
             "n_pairs_A": S1[S1.kind == "different_inoculum"].pair.nunique(),
             "n_pairs_B": S1[S1.kind == "same_inoculum"].pair.nunique(),
             "median_A": k1.different_inoculum.median(),
             "median_B": k1.same_inoculum.median(),
             "median_difference": (k1.different_inoculum - k1.same_inoculum).median(),
             "n_models_A_greater": int((k1.different_inoculum > k1.same_inoculum).sum()),
             "n_models": len(k1),
             "confounded_with": "the single same-inoculum D1 reference is the "
                                "Wuhan W1-vs-W2 pair, available only at the S33 "
                                "setting with 6 and 5 movies"})
S2 = S[S.day == "D2"]
rows.append({"contrast": "different minus same inoculum, WITHIN D2 only",
             "group_A": "different_inoculum (D2)", "group_B": "same_inoculum (D2)",
             "n_pairs_A": S2[S2.kind == "different_inoculum"].pair.nunique(),
             "n_pairs_B": S2[S2.kind == "same_inoculum"].pair.nunique(),
             "median_A": np.nan,
             "median_B": S2.pivot_table(index="model_id", values=MET,
                                        aggfunc="median")[MET].median(),
             "median_difference": np.nan, "n_models_A_greater": 0,
             "n_models": len(k),
             "confounded_with": "NOT AVAILABLE - D2 contains no different-"
                                "inoculum well pair, so this contrast is "
                                "undefined and is not assigned a value"})
C = pd.DataFrame(rows)
C.to_csv(P("tables", "t10_kind_vs_day_contrast.csv"), index=False)
pr.note("\ncontrasts on the between-well / within-well cluster-prevalence "
        "distance ratio (median over the pairs in each group, then over the "
        "330 fitted models):\n" + C.round(4).to_string(index=False))
pr.step("contrast table")

PP = S.groupby(["day", "kind", "pair"]).agg(
    median_ratio=(MET, "median"),
    q25=(MET, lambda s: s.quantile(.25)), q75=(MET, lambda s: s.quantile(.75)),
    median_js=("js_movie_between", "median"),
    median_well_centroid=("js_well_centroid", "median"),
    n_models=("model_id", "nunique")).reset_index()
PP.to_csv(P("tables", "t10_pair_ratio_by_day_and_kind.csv"), index=False)
pr.note("\nper pair:\n" + PP.round(4).to_string(index=False))
pr.step("per-pair table")

fd = OUT / "figures" / "inoculum"
fd.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for ax, col, lab in [(axes[0], "kind", "grouped by inoculum contrast"),
                     (axes[1], "day", "grouped by experimental day")]:
    t = by(col)
    for i, c in enumerate(t.columns):
        v = t[c].dropna().sort_values()
        ax.plot(v.to_numpy(), np.arange(1, v.size + 1) / v.size, linewidth=1.9,
                label=f"{c} (median {v.median():.3f})")
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("between-well / within-well movie distance")
    ax.set_title(lab, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
axes[0].set_ylabel("cumulative fraction of the 330 models")
fig.suptitle("The same 8 well pairs regrouped two ways - the inoculum contrast "
             "and the day contrast are confounded", fontsize=10)
fig.tight_layout()
fig.savefig(fd / "t10b_kind_vs_day_confound.png", bbox_inches="tight", dpi=140)
plt.close(fig)
pr.step("figure")
pr.finish(str(OUT / "tables"))
