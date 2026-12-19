"""Final analysis: compact formula and full model per run, nested evaluation, formula statistics and figures.

Run: python -m src.pipelines.final_analysis → results/final/"""

import pickle
import sys
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax

from src.data.feature_table import chosen_of, design, load_table, standardized
from src.data.loading import GPT_TRACES, PATCH, RESULTS, ROOT, SHORT, TRACES, agent_image
from src.data.window_grid import load_window_grid
from src.features.sets import LINEAR, MODEL_FEATURES, POOL, SINGLE_FEATURE_POOL, SQUARED
from src.models.black_box import load_cached_cnn
from src.models.choice import (
    best_single_feature, cross_validate, cv_metrics, evidence_count, fit_weights, formula, interval,
    log_likelihood, nested_formula, permutation_p, permutation_weights, select_penalty)
from src.models.selection import forward_select, inner_loglik, selected_formula
from src.models.standardize import Standardizer
from src.visualization.style import AVOIDS, GRID, INK, INK_SECONDARY, NEUTRAL, PREFERS, SERIES, save, style

OUT = RESULTS / "final"
MIN_EVIDENCE = 5
ALPHA = 0.05
METHODS = ("best single feature", "first formula (9 features)", "compact formula", "full model (21 terms)", "cnn: pixels")


def describe_formula(trace: str, X: np.ndarray, X_raw: np.ndarray, chosen: np.ndarray,
                     std: Standardizer) -> tuple[pd.DataFrame, list[int], float]:
    subset, penalty = forward_select(X, chosen, POOL)
    Xs = X[:, :, subset]
    w = fit_weights(Xs, chosen, penalty)
    p = permutation_p(w, permutation_weights(Xs, penalty))
    evidence = evidence_count(X_raw, chosen)
    full = inner_loglik(Xs, chosen, penalty)
    rows = []
    for j, k in enumerate(subset):
        name = POOL[k]
        base = name.removesuffix("^2")
        drop = full - inner_loglik(np.delete(Xs, j, axis=2), chosen, penalty) if len(subset) > 1 else np.nan
        verdict = ("not enough evidence" if evidence[LINEAR.index(base)] < MIN_EVIDENCE
                   else ("prefers" if w[j] > 0 else "avoids") if p[j] < ALPHA else "not significant")
        rows.append({"trace": SHORT[trace], "term": name, "weight": w[j], "p_perm": p[j],
                     "importance_nats": drop, "verdict": verdict, "penalty": penalty})
    terms = pd.DataFrame(rows)
    for f in SQUARED:  # preferred value where a squared term was selected
        sq = terms["term"] == f"{f}^2"
        if sq.any():
            a = terms.loc[terms["term"] == f, "weight"].sum()
            b = terms.loc[sq, "weight"].iloc[0]
            terms.loc[sq, "preferred_value"] = std.preferred_value(f, a, b)
            terms.loc[sq, "shape"] = "peak (prefers medium)" if b < 0 else "dip (avoids medium)"
    return terms, subset, penalty


def evaluate(trace: str, table: pd.DataFrame, X: np.ndarray, z9: pd.DataFrame, chosen: np.ndarray) -> dict:
    m = table["trace"] == trace
    picked: list[list[str]] = []
    names: list[str] = []
    oof = {
        "best single feature": cross_validate(best_single_feature(
            design(table[m], SINGLE_FEATURE_POOL), chosen, SINGLE_FEATURE_POOL, names), len(chosen)),
        "first formula (9 features)": cross_validate(formula(design(z9[m], MODEL_FEATURES), chosen, 1.0), len(chosen)),
        "compact formula": cross_validate(selected_formula(X, chosen, POOL, picked), len(chosen)),
        "full model (21 terms)": cross_validate(nested_formula(X, chosen), len(chosen)),
    }
    cnn = load_cached_cnn(trace)
    if cnn is not None:
        oof["cnn: pixels"] = cnn
    metrics = {k: cv_metrics(v, chosen) for k, v in oof.items()}
    for k in ("first formula (9 features)", "compact formula", "full model (21 terms)", "cnn: pixels"):
        if k in oof:
            metrics[k]["loglik"] = log_likelihood(oof[k], chosen).mean(axis=0)
    stability = pd.Series([f for p in picked for f in p]).value_counts() / len(picked)
    return {"oof": oof, "metrics": metrics, "stability": stability}


def accuracy_rows(trace: str, metrics: dict) -> list[dict]:
    rows = []
    for method, m in metrics.items():
        row = {"trace": SHORT[trace], "method": method}
        for key, values in m.items():
            row[key], row[f"{key}_low"], row[f"{key}_high"] = interval(values)
        rows.append(row)
    return rows


def plot_accuracy(acc: pd.DataFrame) -> plt.Figure:
    labels = [SHORT[t] for t in TRACES]
    methods = [m for m in METHODS if m in set(acc["method"])]
    fig, ax = plt.subplots(figsize=(16, 5.5))
    x = np.arange(len(labels))
    width = 0.8 / len(methods)
    for k, method in enumerate(methods):
        d = acc[acc["method"] == method].set_index("trace").reindex(labels)
        off = (k - (len(methods) - 1) / 2) * width
        bars = ax.bar(x + off, d["top1"] * 100, width, color=SERIES[k], edgecolor="white", linewidth=1.5,
                      label=method, zorder=2)
        ax.errorbar(x + off, d["top1"] * 100, yerr=[(d["top1"] - d["top1_low"]) * 100, (d["top1_high"] - d["top1"]) * 100],
                    fmt="none", ecolor=INK_SECONDARY, elinewidth=0.8, capsize=1.5, zorder=3)
        if method == "compact formula":
            ax.bar_label(bars, labels=[f"{v:.0%}" for v in d["top1"]], padding=2, fontsize=7, color=INK)
    ax.axhline(5, color=INK_SECONDARY, lw=1, ls="--", zorder=1)
    ax.text(1.003, 5, "random\n5 %", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8,
            color=INK_SECONDARY)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("top-1 accuracy on unseen steps (%)", color=INK_SECONDARY)
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.09))
    ax.set_title("Final cross-validated accuracy (nested: penalty and features chosen inside training folds)",
                 color=INK, pad=30)
    style(ax)
    return fig


def plot_cards(terms: pd.DataFrame, traces: list[str]) -> plt.Figure:
    fig, axes = plt.subplots(1, len(traces), figsize=(6.5 * len(traces), 6))
    for ax, trace in zip(np.atleast_1d(axes), traces):
        d = terms[terms["trace"] == SHORT[trace]].sort_values("weight")
        colors = [PREFERS if v == "prefers" else AVOIDS if v == "avoids" else NEUTRAL for v in d["verdict"]]
        y = np.arange(len(d))
        ax.barh(y, d["weight"], color=colors, height=0.6, zorder=2)
        ax.set_yticks(y, [f"{t}  ({i:+.2f})" if np.isfinite(i) else t
                          for t, i in zip(d["term"], d["importance_nats"])], fontsize=8)
        ax.axvline(0, color="#c2c2c2", lw=1)
        ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_title(f"{SHORT[trace]} reward formula (λ = {d['penalty'].iloc[0]:g})", color=INK)
        style(ax)
    fig.suptitle("Weights per 1 SD (blue = prefers, red = avoids, gray = not significant vs random agents); "
                 "in brackets: drop-one importance in nats per step", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_predictions(trace: str, rows: pd.DataFrame, scores: np.ndarray, chosen: np.ndarray,
                     image: np.ndarray, steps: np.ndarray) -> plt.Figure:
    corners = rows[["row", "col"]].to_numpy().reshape(-1, 20, 2)
    prob = softmax(scores, axis=1)
    fig, axes = plt.subplots(len(steps), 20, figsize=(20, 1.3 * len(steps)))
    for i, step in enumerate(steps):
        order = np.argsort(-scores[step])
        rank = int(np.where(order == chosen[step])[0][0]) + 1
        for j, cand in enumerate(order):
            ax = axes[i, j]
            r, c = corners[step, cand]
            ax.imshow(image[r : r + PATCH, c : c + PATCH], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            actual, predicted = cand == chosen[step], j == 0
            tag = "HIT " if actual and predicted else "ACTUAL " if actual else "PREDICTED " if predicted else ""
            ax.set_title(f"{tag}{prob[step, cand]:.0%}", fontsize=6, pad=1, weight="bold" if tag else "normal",
                         color=INK if tag else INK_SECONDARY)
            color = SERIES[0] if actual else SERIES[1] if predicted else None
            for spine in ax.spines.values():
                spine.set(edgecolor=color or "white", linewidth=3 if color else 0.5)
        axes[i, 0].set_ylabel(f"step {step + 1}\nrank {rank}", fontsize=7, rotation=0, ha="right", va="center")
    fig.suptitle(f"{SHORT[trace]}: actual vs predicted on every 10th step (unseen during fitting). Sorted by the "
                 "compact formula's score; left = prediction (orange), blue = actual; % = predicted probability",
                 color=INK, y=1.0)
    return fig


def plot_reward_maps(grid: pd.DataFrame, std: Standardizer, formulas: dict, table: pd.DataFrame,
                     image: np.ndarray) -> plt.Figure:
    Zg = std.transform(grid).to_numpy()
    size = image.shape[0] - PATCH + 1
    fig, axes = plt.subplots(1, len(formulas) + 1, figsize=(6 * (len(formulas) + 1), 6.2))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Amplitude2 (what the agent saw)", color=INK)
    for ax, (trace, (subset, w)) in zip(axes[1:], formulas.items()):
        score = (Zg[:, subset] @ w).reshape(size, size)
        ax.imshow(image, cmap="gray", extent=(-0.5, image.shape[1] - 0.5, image.shape[0] - 0.5, -0.5))
        top = np.percentile(score, 99)
        shown = ax.imshow(np.clip(score, None, top), cmap="magma", alpha=0.75,
                          extent=(PATCH / 2 - 0.5, PATCH / 2 + size - 0.5, PATCH / 2 + size - 0.5, PATCH / 2 - 0.5))
        picks = table[(table["trace"] == trace) & table["selected"]]
        ax.scatter(picks["col"] + PATCH / 2, picks["row"] + PATCH / 2, s=14, facecolors="none",
                   edgecolors="#00b894", linewidths=1.0)
        ax.set_title(f"{SHORT[trace]}: formula reward per window (aqua = actual picks)", color=INK)
        fig.colorbar(shown, ax=ax, shrink=0.75, label="reward (formula score)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return fig


def summary(acc: pd.DataFrame, terms: pd.DataFrame, stability: dict) -> str:
    labels = [SHORT[t] for t in TRACES]
    methods = [m for m in METHODS if m in set(acc["method"])]
    lines = ["# Final results", "", "Frozen protocol: `src/pipelines/final_analysis.py`. Nested CV (penalty and feature subset "
             "chosen inside each training fold), 5 folds × 3 repeats, 95 % bootstrap intervals over steps.", "",
             "## Top-1 accuracy on unseen steps (random 5 %)", "",
             "| run | " + " | ".join(methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for label in labels:
        d = acc[acc["trace"] == label].set_index("method")
        lines.append(f"| {label} | " + " | ".join(
            f"{d.loc[m, 'top1']:.0%} [{d.loc[m, 'top1_low']:.0%}–{d.loc[m, 'top1_high']:.0%}]" if m in d.index else "–"
            for m in methods) + " |")
    lines += ["", "## Compact formula: top-3 accuracy and mean rank (random 15 % / 10.5)", ""]
    for label in labels:
        d = acc[(acc["trace"] == label) & (acc["method"] == "compact formula")].iloc[0]
        lines.append(f"- {label}: top-3 {d['top3']:.0%}, mean rank {d['rank']:.1f}, log-likelihood {d['loglik']:.2f}")
    lines += ["", "## Reported formulas (selected on all steps)", "",
              "Weight per 1 SD; p = permutation test against random agents; importance = drop in cross-validated "
              "log-likelihood (nats per step) when the term is removed; stability = share of training folds that "
              "selected the term.", ""]
    for label in labels:
        d = terms[terms["trace"] == label].sort_values("importance_nats", ascending=False)
        lines += [f"### {label} (λ = {d['penalty'].iloc[0]:g})", "",
                  "| term | weight | p | importance | stability | verdict | preferred value |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in d.iterrows():
            pv = f"{r['preferred_value']:.3g} ({r['shape']})" if isinstance(r.get("shape"), str) else ""
            lines.append(f"| `{r['term']}` | {r['weight']:+.2f} | {r['p_perm']:.3f} | {r['importance_nats']:.3f} | "
                         f"{stability[label].get(r['term'], 0):.0%} | {r['verdict']} | {pv} |")
        lines.append("")
    return "\n".join(lines)


def process_trace(trace: str) -> dict:
    """Everything for one run; executed in a worker process."""
    table = load_table()
    std = Standardizer(table)
    m = (table["trace"] == trace).to_numpy()
    chosen = chosen_of(table, trace)
    X = design(std.transform(table)[m], POOL)
    result = evaluate(trace, table, X, standardized(table, MODEL_FEATURES), chosen)
    terms, subset, penalty = describe_formula(trace, X, design(table[m], LINEAR), chosen, std)
    print(f"{SHORT[trace]}: compact formula top-1 {result['metrics']['compact formula']['top1'].mean():.0%} "
          f"with {len(subset)} terms", flush=True)
    full_penalty = select_penalty(X, chosen)
    full = pd.DataFrame({"trace": SHORT[trace], "term": POOL, "weight": fit_weights(X, chosen, full_penalty),
                         "penalty": full_penalty})
    return {"trace": trace, "acc": accuracy_rows(trace, result["metrics"]), "terms": terms, "full": full,
            "stability": result["stability"], "formula": (subset, fit_weights(X[:, :, subset], chosen, penalty)),
            "scores": result["oof"]["compact formula"].mean(axis=0), "chosen": chosen,
            "oof": {k: result["oof"][k] for k in ("compact formula", "full model (21 terms)")}}


def main(processes: int = 4) -> None:
    """Computes per-run results in parallel (saved to results/final/_results.pkl), then draws everything.
    With `--plots-only`, reuses the saved results."""
    OUT.mkdir(parents=True, exist_ok=True)
    saved = OUT / "_results.pkl"
    if "--plots-only" in sys.argv and saved.exists():
        results = pickle.loads(saved.read_bytes())
    else:
        with Pool(processes) as pool:
            results = {r["trace"]: r for r in pool.map(process_trace, TRACES)}
        saved.write_bytes(pickle.dumps(results))
    table = load_table()
    std = Standardizer(table)
    image = agent_image()
    acc = [row for t in TRACES for row in results[t]["acc"]]
    all_terms = [results[t]["terms"] for t in TRACES]
    stability = {SHORT[t]: results[t]["stability"] for t in TRACES}
    formulas = {t: results[t]["formula"] for t in TRACES}
    for trace in GPT_TRACES:
        r = results[trace]
        save(plot_predictions(trace, table[table["trace"] == trace], r["scores"], r["chosen"], image,
                              np.arange(4, 100, 10)), f"predictions_{SHORT[trace].replace(' ', '_').lower()}.png", root=OUT)

    acc_df, terms_df = pd.DataFrame(acc), pd.concat(all_terms, ignore_index=True)
    acc_df.to_csv(OUT / "accuracy.csv", index=False)
    terms_df.to_csv(OUT / "formulas.csv", index=False)
    full = pd.concat([results[t]["full"] for t in TRACES], ignore_index=True)
    full.pivot(index="term", columns="trace", values="weight").loc[POOL, [SHORT[t] for t in TRACES]].round(3).to_csv(
        OUT / "full_model_weights.csv")
    save(plot_accuracy(acc_df), "accuracy.png", root=OUT)
    save(plot_cards(terms_df, list(GPT_TRACES)), "formulas_gpt.png", root=OUT)
    save(plot_cards(terms_df, [t for t in TRACES if t not in GPT_TRACES][:4]), "formulas_sims_0-3.png", root=OUT)
    save(plot_cards(terms_df, [t for t in TRACES if t not in GPT_TRACES][4:]), "formulas_sims_4-6.png", root=OUT)
    save(plot_reward_maps(load_window_grid(), std, {t: formulas[t] for t in GPT_TRACES}, table, image),
         "reward_maps_gpt.png", root=OUT)
    (OUT / "summary.md").write_text(summary(acc_df, terms_df, stability), encoding="utf-8")
    print(f"Saved {(OUT / 'summary.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
