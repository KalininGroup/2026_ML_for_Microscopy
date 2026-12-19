"""Publication figures and report tables from cached Phase 3B experiment results.

Usage::

    python -m src.phase3b.report_figures

Every figure is generated from saved experiment outputs (no re-fitting, no simulated
values).  Colours: validated categorical slots 1-3 for the three classes, a single blue
sequential ramp for confusion matrices, neutral grey for non-highlighted comparisons.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.phase3b.config import CASES_CSV, DEV_LABELS_CSV, FIGURES_DIR, ORIGINS, RESULTS, ROOT
from src.phase3b.estimators import Spec
from src.phase3b.experiments import EXPERIMENTS, evaluate

CLASS_COLORS = {"sample": "#257de0", "instrument": "#f47230", "beam": "#00b894"}
HIGHLIGHT = "#257de0"
NEUTRAL = "#9c9c9c"
TEXT = "#1f2933"
TEXT_2 = "#52606d"
GRID = "#e5e5e5"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
PROTOCOL_LABEL = {"repeated_stratified": "Repeated stratified 10 × 5", "loso": "Leave-one-specimen-out",
                  "l2so": "Leave-two-specimens-out"}
MODEL_LABEL = {"logistic_l2": "Logistic (L2)", "logistic_l1": "Logistic (L1)", "logistic_enet": "Logistic (elastic net)",
               "shrinkage_lda": "Shrinkage LDA", "regularized_qda": "Regularised QDA", "gaussian_nb": "Gaussian NB",
               "knn": "k-NN", "linear_svm": "Linear SVM", "rbf_svm": "RBF SVM", "random_forest": "Random forest",
               "extra_trees": "Extra trees", "gradient_boosting": "Gradient boosting"}
SET_LABEL = {"P2_20": "Phase 2 (20)", "F23_contingency": "Phase 2 + 3 (23)", "F26": "Frozen 26", "S": "S (11)",
             "P2_20_S": "Phase 2 + S", "F26_S": "Frozen 26 + S"}
SELECTED = "Selected candidate\nlda|S"


def style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": TEXT_2,
        "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
        "figure.dpi": 100, "font.family": "Liberation Sans", "svg.fonttype": "none", "pdf.fonttype": 42,
    })


def save(fig, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIGURES_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=300 if ext == "png" else None)
    plt.close(fig)


def confusion_panel(ax, cm, title) -> None:
    cm = np.asarray(cm)
    ax.imshow(cm, cmap=BLUES, vmin=0, vmax=10)
    ax.grid(False)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                    color="#ffffff" if cm[i, j] >= 6 else TEXT)
    ax.set_xticks(range(3), ["sample", "instr.", "beam"])
    ax.set_yticks(range(3), ["sample", "instr.", "beam"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    acc = np.trace(cm) / cm.sum()
    ax.set_title(f"{title}\naccuracy {100 * acc:.1f} %", fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


# --------------------------------------------------------------------------- figures
def class_distribution() -> None:
    cases = pd.read_csv(CASES_CSV).merge(pd.read_csv(DEV_LABELS_CSV), on="case", how="left")
    specimens = ["au", "bio", "gr", "mof", "si", "sto"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    dev = cases[cases.split == "dev"]
    bottom = np.zeros(len(specimens))
    for origin in ORIGINS:
        counts = np.array([((dev.specimen == s) & (dev.origin == origin)).sum() for s in specimens])
        axes[0].bar(specimens, counts, bottom=bottom, color=CLASS_COLORS[origin], label=origin,
                    edgecolor="#ffffff", linewidth=2, width=0.6)
        bottom += counts
    axes[0].set_title("Development cases (n = 30) by specimen and origin")
    axes[0].set_ylabel("Cases")
    axes[0].legend(loc="upper left", ncol=3)
    test = cases[cases.split == "test"]
    tc = [int((test.specimen == s).sum()) for s in specimens]
    axes[1].bar(specimens, tc, color=NEUTRAL, width=0.6)
    for x, v in enumerate(tc):
        axes[1].text(x, v + 0.2, str(v), ha="center", fontsize=8, color=TEXT_2)
    axes[1].set_title("Test cases (n = 60), labels withheld")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    save(fig, "class_distribution")


def load_summaries() -> pd.DataFrame:
    frames = []
    for stage in ("sweep", "refine", "selection"):
        path = EXPERIMENTS / f"{stage}_summary.csv"
        if path.exists():
            frames.append(pd.read_csv(path).assign(stage=stage))
    return pd.concat(frames, ignore_index=True)


def model_comparison(summary: pd.DataFrame, highlight_name: str) -> None:
    """Best configuration per model family on frozen (F26) vs supplementary (S) features."""
    rs = summary[(summary.protocol == "repeated_stratified") & (summary.stage == "sweep")
                 & (summary.specimen_mode == "prior")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True)
    for ax, fs, title in ((axes[0], "F26", "Frozen 26 features"), (axes[1], "S", "Supplementary diagnostics (S)")):
        sub = rs[rs.feature_set == fs].sort_values("rep_mean_challenge_score")
        loso = summary[(summary.protocol == "loso") & (summary.stage == "sweep") & (summary.feature_set == fs)
                       & (summary.specimen_mode == "prior")].set_index("model")["agg_challenge_score"]
        y = np.arange(len(sub))
        ax.barh(y, sub.rep_mean_challenge_score, xerr=sub.rep_sd_challenge_score, color=NEUTRAL, height=0.55,
                error_kw={"ecolor": TEXT_2, "lw": 1, "capsize": 2}, label="Repeated CV, per-repeat mean ± SD")
        ax.scatter(loso.reindex(sub.model).to_numpy(), y, marker="D", s=28, color=HIGHLIGHT, zorder=3,
                   label="Leave-one-specimen-out")
        ax.set_yticks(y, [MODEL_LABEL.get(mname, mname) for mname in sub.model])
        ax.set_title(title)
        ax.set_xlabel("Challenge score (0–100)")
        ax.axvline(50.2, color=TEXT_2, ls=":", lw=1, label="Public baseline, test set (50.2)")
        ax.grid(axis="y", visible=False)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.2, wspace=0.55)
    save(fig, "model_comparison")


def ablation(summary: pd.DataFrame) -> None:
    sub = summary[(summary.stage == "sweep") & (summary.model == "logistic_l2")]
    sets = ["P2_20", "F23_contingency", "F26", "S", "P2_20_S", "F26_S"]
    modes = [("none", "metadata-free"), ("onehot", "specimen one-hot"), ("prior", "README prior")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, protocol in zip(axes, ("repeated_stratified", "loso", "l2so")):
        x = np.arange(len(sets))
        for k, (mode, label) in enumerate(modes):
            vals = [sub[(sub.feature_set == fs) & (sub.specimen_mode == mode) & (sub.protocol == protocol)]
                    ["agg_challenge_score"].mean() for fs in sets]
            ax.bar(x + (k - 1) * 0.26, vals, width=0.24, color=["#cce3fd", "#6aabf1", "#1757ac"][k], label=label,
                   edgecolor="#ffffff", linewidth=1)
        ax.set_xticks(x, [SET_LABEL[s] for s in sets], rotation=35, ha="right")
        ax.set_title(PROTOCOL_LABEL[protocol])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Challenge score (out-of-fold)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, ["metadata-free", "learned specimen one-hot", "fixed README prior"], loc="lower center",
               ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    save(fig, "ablation_feature_sets_metadata")


def confusion_grid(panels: list[tuple[str, list]]) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 2.9))
    for ax, (title, cm) in zip(np.atleast_1d(axes), panels):
        confusion_panel(ax, cm, title)
    fig.tight_layout()
    save(fig, "confusion_matrices")


def per_class_recall(rows: list[tuple[str, dict]]) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3))
    x = np.arange(len(rows))
    for k, origin in enumerate(ORIGINS):
        vals = [r[f"agg_recall_{origin}"] for _, r in rows]
        ax.bar(x + (k - 1) * 0.26, vals, width=0.24, color=CLASS_COLORS[origin], label=origin,
               edgecolor="#ffffff", linewidth=1)
    ax.set_xticks(x, [name for name, _ in rows], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.95, color=TEXT_2, ls=":", lw=1, label="95 % target")
    ax.set_ylabel("Recall, repeated CV (out-of-fold)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, "per_class_recall")


def stability(records: list[tuple[str, dict]]) -> None:
    fig, ax = plt.subplots(figsize=(7, 3))
    for k, (name, rec) in enumerate(records):
        rows = pd.DataFrame(rec["fold_rows"])
        rows["pred"] = np.array(ORIGINS)[np.argmax(rows[[f"p_{o}" for o in ORIGINS]].to_numpy(), axis=1)]
        from src.phase3b.scoring import official_score

        scores = [official_score(g.origin, g.pred, g.specimen)["challenge_score"] for _, g in rows.groupby("repeat")]
        jitter = np.linspace(-0.15, 0.15, len(scores))
        ax.scatter(np.full(len(scores), k) + jitter, scores, s=18, color=HIGHLIGHT if k == len(records) - 1 else NEUTRAL,
                   zorder=3)
        ax.plot([k - 0.25, k + 0.25], [np.mean(scores)] * 2, color=TEXT, lw=2)
    ax.set_xticks(range(len(records)), [n for n, _ in records], fontsize=8)
    ax.set_ylabel("Challenge score per repeat")
    ax.set_title("10 repeats of 5-fold stratified CV (bar = mean)", fontsize=9)
    ax.grid(axis="x", visible=False)
    save(fig, "validation_stability")


def loso_per_specimen(records: list[tuple[str, dict]]) -> None:
    specimens = ["au", "bio", "gr", "mof", "si", "sto"]
    fig, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(len(specimens))
    shades = [NEUTRAL, HIGHLIGHT]
    for k, (name, rec) in enumerate(records):
        agg = pd.DataFrame(rec["aggregated"])
        acc = [float((agg[agg.specimen == s].pred == agg[agg.specimen == s].origin).mean()) for s in specimens]
        ax.bar(x + (k - 0.5) * 0.38, acc, width=0.36, color=shades[k % 2], label=name)
        for xi, s, a in zip(x, specimens, acc):
            m = int((agg.specimen == s).sum())
            ax.text(xi + (k - 0.5) * 0.38, a + 0.015, f"{round(a * m)}/{m}", ha="center", va="bottom", fontsize=7,
                    color=TEXT_2)
    n = pd.read_csv(CASES_CSV).query("split == 'dev'").specimen.value_counts()
    ax.set_xticks(x, [f"{s}\n(n={n[s]})" for s in specimens])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy on held-out specimen")
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, "loso_per_specimen")


def case_probabilities(record: dict, title: str) -> None:
    agg = pd.DataFrame(record["aggregated"]).sort_values(["origin", "case"],
                                                         key=lambda s: s.map({o: i for i, o in enumerate(ORIGINS)})
                                                         if s.name == "origin" else s)
    fig, ax = plt.subplots(figsize=(10, 3))
    bottom = np.zeros(len(agg))
    for origin in ORIGINS:
        vals = agg[f"p_{origin}"].to_numpy()
        ax.bar(np.arange(len(agg)), vals, bottom=bottom, color=CLASS_COLORS[origin], label=f"score {origin}",
               edgecolor="#ffffff", linewidth=0.8, width=0.8)
        bottom += vals
    labels = [f"{c[-3:]} {s}" for c, s in zip(agg.case, agg.specimen)]
    ax.set_xticks(np.arange(len(agg)), labels, rotation=90, fontsize=7)
    for i, (t, p) in enumerate(zip(agg.origin, agg.pred)):
        if t != p:
            ax.text(i, 1.02, "x", ha="center", fontsize=8, color=TEXT)
    for b in (9.5, 19.5):
        ax.axvline(b, color=TEXT, lw=1)
    for k, origin in enumerate(ORIGINS):
        ax.text(4.5 + 10 * k, 1.1, f"true {origin}", ha="center", fontsize=8, color=TEXT)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Mean OOF class score")
    ax.legend(ncol=3, fontsize=7, loc="lower right", bbox_to_anchor=(1, -0.6))
    ax.grid(False)
    ax.set_title(title + "  (x = misclassified)", fontsize=9)
    save(fig, "case_level_oof_scores")


def supplementary_importance(final_spec: Spec) -> pd.DataFrame | None:
    """Standardised coefficients of the final linear model (logistic or LDA) refit on all development cases."""
    from src.phase3b.estimators import build
    from src.phase3b.feature_sets import load_dev_dataset

    if not (final_spec.model.startswith("logistic") or final_spec.model == "shrinkage_lda"):
        return None
    data = load_dev_dataset(final_spec.feature_set)
    X = data.X.copy(); X["specimen"] = data.specimen
    est = build(final_spec, data.feature_names).fit(X, data.y)
    inner = est
    while not hasattr(inner, "best_estimator_"):
        inner = getattr(inner, "base_", None)
    pipe = inner.best_estimator_
    names = pipe[:-1].get_feature_names_out()
    coef = pipe[-1].coef_
    classes = list(pipe[-1].classes_)
    table = pd.DataFrame({o: coef[classes.index(o)] for o in ORIGINS}, index=names)
    order = table.abs().max(axis=1).sort_values().index
    table = table.loc[order]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(table) + 1))
    y = np.arange(len(table))
    for k, origin in enumerate(ORIGINS):
        ax.barh(y + (k - 1) * 0.26, table[origin], height=0.24, color=CLASS_COLORS[origin], label=origin)
    ax.set_yticks(y, table.index, fontsize=8)
    ax.axvline(0, color=TEXT_2, lw=0.8)
    ax.set_xlabel("Standardised discriminant coefficient (final model fitted on all 30 dev cases)")
    ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", visible=False)
    save(fig, "final_model_coefficients")
    table.to_csv(RESULTS / "final_model_coefficients.csv")
    return table


def main() -> None:
    style()
    from src.phase3b.predict import load_final_config

    cfg = load_final_config()
    final_spec = Spec(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg["reference_spec"].items()})
    summary = load_summaries()
    class_distribution()
    model_comparison(summary, final_spec.name)
    ablation(summary)

    baseline = json.loads((ROOT / "results" / "baseline_dev_metrics.json").read_text())
    base_cm = [[baseline["confusion_true_rows_predicted_columns"][t][p] for p in ORIGINS] for t in ORIGINS]
    p2 = json.loads((ROOT / "results" / "phase2" / "metrics_lda_with_specimen_repeated_stratified.json").read_text())
    ref = Spec("logistic_l2", "F26", "prior", "standard", ("6", "10", "all"))
    ref_rs, ref_lo = evaluate(ref, "repeated_stratified"), evaluate(ref, "loso")
    fin_rs, fin_lo = evaluate(final_spec, "repeated_stratified"), evaluate(final_spec, "loso")
    from src.phase3b.experiments import load_cached
    sel = load_cached(Spec("select_best[with_supplementary]", "F26_S", "prior", "standard", ("inner",)).name,
                      "repeated_stratified")
    confusion_grid([
        ("Official baseline\n(rules fitted on dev)", base_cm),
        ("Phase 2 LDA + specimen\n(repeated CV)", p2["confusion_matrix"]),
        ("Frozen 26, logistic + prior\n(repeated CV)", ref_rs["agg_confusion_matrix"]),
        ("Selected candidate lda|S\n(repeated CV)", fin_rs["agg_confusion_matrix"]),
        ("Nested selection procedure\n(repeated CV)", sel["agg_confusion_matrix"]),
        ("Selected candidate lda|S\n(leave-one-specimen-out)", fin_lo["agg_confusion_matrix"]),
    ])
    contingency = evaluate(Spec("logistic_l2", "F23_contingency", "none", "standard", ("6", "10", "all")),
                           "repeated_stratified")
    p2_rs = evaluate(Spec("logistic_l2", "P2_20", "none", "standard", ("6", "10", "all")), "repeated_stratified")
    per_class_recall([("Phase 2 (20)\nlogistic", p2_rs), ("Phase 2 + 3 (23)\nlogistic", contingency),
                      ("Frozen 26\nlogistic + prior", ref_rs), (SELECTED, fin_rs)])
    stability([("Phase 2 (20)\nlogistic", p2_rs), ("Phase 2 + 3 (23)\nlogistic", contingency),
               ("Frozen 26\nlogistic + prior", ref_rs), (SELECTED, fin_rs)])
    loso_per_specimen([("Frozen 26, logistic + prior", ref_lo), ("Selected candidate lda|S", fin_lo)])
    case_probabilities(fin_rs, "Selected candidate lda|S: case-level out-of-fold class scores (repeated CV)")
    supplementary_importance(final_spec)
    print(f"Figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
