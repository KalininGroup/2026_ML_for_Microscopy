"""First-round analysis: 9-feature formula, baselines and CNN, with the shared CNN-score cache.

Run: python -m src.pipelines.round1 → results/"""

import time
from contextlib import contextmanager
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax

from src.data.feature_table import design, load_feature_table, standardized
from src.data.loading import GPT_TRACES, PATCH, RESULTS, ROOT, SHORT, TRACES, agent_image
from src.features.sets import HISTORY_FEATURES, MODEL_FEATURES, PIXEL_FEATURES, SINGLE_FEATURE_POOL
from src.models.black_box import CNN_SEEDS, CNN_VERSION, boosting, cnn, pixel_components, window_pixels
from src.models.cache import cached_scores, fingerprint
from src.models.choice import (
    PENALTY, best_single_feature, bootstrap_weights, cross_validate, cv_metrics, fit_weights, formula,
    interval, pick_metrics)
from src.visualization.style import AVOIDS, GRID, INK, INK_SECONDARY, NEUTRAL, PREFERS, SERIES, save, style

PENALTY_CHECK = (0.1, 1.0, 10.0)
METHODS = ("best single feature", "formula", "formula + history",
           "boosting: features", "boosting: pixels + features", "cnn: pixels", "cnn: pixels + features")

LABELS = {f: f for f in MODEL_FEATURES} | {"wall_center_dist": "wall_center_dist (− = wall in centre)"}

TIMINGS: dict[str, float] = {}


@contextmanager
def stage(name: str):
    start = time.perf_counter()
    yield
    TIMINGS[name] = TIMINGS.get(name, 0.0) + time.perf_counter() - start


def summarize(metrics: dict[str, np.ndarray]) -> dict[str, float]:
    out = {}
    for key, per_step in metrics.items():
        out[key], out[f"{key}_low"], out[f"{key}_high"] = interval(per_step)
    return out


def cnn_scores(trace: str, pixels: np.ndarray, features: np.ndarray, chosen: np.ndarray,
               feature_names: list[str]) -> np.ndarray:
    """Out-of-fold CNN scores, cached on disk (they take minutes per trace)."""
    method = "cnn: pixels + features" if feature_names else "cnn: pixels"
    key = fingerprint(CNN_VERSION, CNN_SEEDS, feature_names)
    return cached_scores(method, trace, key, lambda: cross_validate(
        cnn(pixels, features, chosen, seeds=CNN_SEEDS), len(chosen)))


def evaluate_trace(trace: str, raw: pd.DataFrame, z: pd.DataFrame, pixels: np.ndarray) -> dict:
    """Cross-validated metrics of every method, formula weights with intervals and the penalty check for one trace."""
    chosen = raw["selected"].to_numpy().reshape(-1, 20).argmax(axis=1)
    X = design(z, MODEL_FEATURES)
    no_features = np.zeros((len(chosen), 20, 0))
    single_names: list[str] = []
    builders = {
        "best single feature": lambda: cross_validate(best_single_feature(
            design(raw, SINGLE_FEATURE_POOL), chosen, SINGLE_FEATURE_POOL, single_names), len(chosen)),
        "formula": lambda: cross_validate(formula(X, chosen, PENALTY), len(chosen)),
        "formula + history": lambda: cross_validate(
            formula(design(z, MODEL_FEATURES + HISTORY_FEATURES), chosen, PENALTY), len(chosen)),
        "boosting: features": lambda: cross_validate(boosting(X, chosen), len(chosen)),
        "boosting: pixels + features": lambda: cross_validate(
            boosting(design(z, PIXEL_FEATURES + MODEL_FEATURES), chosen), len(chosen)),
        "cnn: pixels": lambda: cnn_scores(trace, pixels, no_features, chosen, []),
        "cnn: pixels + features": lambda: cnn_scores(trace, pixels, X, chosen, MODEL_FEATURES),
    }
    result = {"chosen": chosen, "metrics": {}, "single_names": single_names, "oof": {}}
    for method, run in builders.items():
        with stage(method):
            oof = run()
        result["oof"][method] = oof
        result["metrics"][method] = cv_metrics(oof, chosen)
        if method == "formula":
            result["formula_scores"] = oof.mean(axis=0)

    with stage("formula weights + bootstrap"):
        result["weights"] = fit_weights(X, chosen, PENALTY)
        result["boot"] = bootstrap_weights(X, chosen, PENALTY)
    with stage("penalty check"):
        result["penalty_top1"] = {
            lam: cv_metrics(cross_validate(formula(X, chosen, lam), len(chosen)), chosen)["top1"].mean()
            for lam in PENALTY_CHECK
        }
    return result


def accuracy_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for trace, result in results.items():
        for method, metrics in result["metrics"].items():
            rows.append({"trace": trace, "method": method} | summarize(metrics))
    return pd.DataFrame(rows)


def weight_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for trace, result in results.items():
        low, high = np.percentile(result["boot"], [2.5, 97.5], axis=0)
        for i, feature in enumerate(MODEL_FEATURES):
            rows.append({"trace": trace, "feature": feature, "weight": result["weights"][i],
                         "low": low[i], "high": high[i], "significant": low[i] > 0 or high[i] < 0})
    return pd.DataFrame(rows)




def plot_accuracy(accuracy: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(16, 5.5))
    x = np.arange(len(TRACES))
    width = 0.84 / len(METHODS)
    for k, method in enumerate(METHODS):
        d = accuracy[accuracy["method"] == method].set_index("trace").loc[list(TRACES)]
        offset = (k - (len(METHODS) - 1) / 2) * width
        bars = ax.bar(x + offset, d["top1"] * 100, width, color=SERIES[k], edgecolor="white", linewidth=1.5,
                      label=method, zorder=2)
        ax.errorbar(x + offset, d["top1"] * 100, yerr=[(d["top1"] - d["top1_low"]) * 100,
                    (d["top1_high"] - d["top1"]) * 100], fmt="none", ecolor=INK_SECONDARY, elinewidth=0.8,
                    capsize=1.5, zorder=3)
        if method == "formula":
            ax.bar_label(bars, labels=[f"{v:.0%}" for v in d["top1"]], padding=2, fontsize=7, color=INK)
    ax.axhline(5, color=INK_SECONDARY, lw=1, ls="--", zorder=1)
    ax.text(1.003, 5, "random\n5 %", transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=8, color=INK_SECONDARY)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xticks(x, [SHORT[t] for t in TRACES], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("top-1 accuracy on unseen steps (%)", color=INK_SECONDARY)
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.set_title("Cross-validated top-1 accuracy (5-fold × 3 repeats; whiskers = 95 % bootstrap interval)",
                 color=INK, pad=44)
    style(ax)
    return fig


def plot_weights(weights: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.5), sharey=True)
    y = np.arange(len(MODEL_FEATURES))
    for ax, trace in zip(axes.ravel(), TRACES):
        d = weights[weights["trace"] == trace].set_index("feature").loc[MODEL_FEATURES]
        colors = [NEUTRAL if not sig else PREFERS if w > 0 else AVOIDS
                  for w, sig in zip(d["weight"], d["significant"])]
        ax.barh(y, d["weight"], height=0.6, color=colors, zorder=2)
        ax.errorbar(d["weight"], y, xerr=[d["weight"] - d["low"], d["high"] - d["weight"]], fmt="none",
                    ecolor=INK_SECONDARY, elinewidth=0.8, capsize=2, zorder=3)
        ax.axvline(0, color="#c2c2c2", lw=1, zorder=1)
        ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_title(SHORT[trace], color=INK)
        style(ax)
    axes[0, 0].set_yticks(y, [LABELS[f] for f in MODEL_FEATURES])
    axes[1, 0].set_yticks(y, [LABELS[f] for f in MODEL_FEATURES])
    axes[0, 0].invert_yaxis()
    fig.suptitle("Formula weights per 1 SD of each feature  (blue = prefers, red = avoids, gray = 95 % interval "
                 "includes 0; whiskers = 95 % bootstrap interval; x-scales differ per run)", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def plot_misses(trace: str, rows: pd.DataFrame, scores: np.ndarray, chosen: np.ndarray,
                image: np.ndarray, n: int = 10) -> plt.Figure:
    corners = rows[["row", "col"]].to_numpy().reshape(-1, 20, 2)
    probabilities = softmax(scores, axis=1)
    ranks = pick_metrics(scores, chosen)["rank"]
    worst = np.argsort(-ranks, kind="stable")[:n]
    fig, axes = plt.subplots(n, 20, figsize=(20, 1.3 * n))
    for i, step in enumerate(worst):
        for j, candidate in enumerate(np.argsort(-scores[step])):
            ax = axes[i, j]
            r, c = corners[step, candidate]
            ax.imshow(image[r : r + PATCH, c : c + PATCH], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            is_actual, is_model = candidate == chosen[step], j == 0
            tag = "ACTUAL " if is_actual else "MODEL " if is_model else ""
            ax.set_title(f"{tag}{probabilities[step, candidate]:.0%}", fontsize=6, pad=1,
                         color=INK if tag else INK_SECONDARY, weight="bold" if tag else "normal")
            color = SERIES[0] if is_actual else SERIES[1] if is_model else None
            for spine in ax.spines.values():
                spine.set(edgecolor=color or "white", linewidth=3 if color else 0.5)
        axes[i, 0].set_ylabel(f"step {step + 1}\nrank {ranks[step]:.0f}/20", fontsize=7, rotation=0,
                              ha="right", va="center", color=INK)
    fig.suptitle(f"{SHORT[trace]}: the formula's 10 worst misses (cross-validated). Candidates sorted by model "
                 "score, left = model's pick (orange), blue = actual pick, % = model probability", color=INK)
    return fig


def fmt_interval(row: pd.Series, key: str, percent: bool = True) -> str:
    if percent:
        return f"{row[key]:.0%} [{row[key + '_low']:.0%}–{row[key + '_high']:.0%}]"
    return f"{row[key]:.1f} [{row[key + '_low']:.1f}–{row[key + '_high']:.1f}]"


def summary(accuracy: pd.DataFrame, weights: pd.DataFrame, results: dict[str, dict]) -> str:
    def table(key: str, percent: bool, baseline: str) -> list[str]:
        lines = [f"| run | {' | '.join(METHODS)} |", "|---" * (len(METHODS) + 1) + "|"]
        for trace in TRACES:
            d = accuracy[accuracy["trace"] == trace].set_index("method")
            cells = [fmt_interval(d.loc[m], key, percent) for m in METHODS]
            lines.append(f"| {SHORT[trace]} | {' | '.join(cells)} |")
        return [f"Random baseline: {baseline}.", ""] + lines + [""]

    names = {t: pd.Series(r["single_names"]).value_counts() for t, r in results.items()}
    weight_lines = [f"| run | {' | '.join(MODEL_FEATURES)} |", "|---" * (len(MODEL_FEATURES) + 1) + "|"]
    for trace in TRACES:
        d = weights[weights["trace"] == trace].set_index("feature")
        cells = [f"{'**' if d.loc[f, 'significant'] else ''}{d.loc[f, 'weight']:+.2f}"
                 f"{'**' if d.loc[f, 'significant'] else ''}" for f in MODEL_FEATURES]
        weight_lines.append(f"| {SHORT[trace]} | {' | '.join(cells)} |")

    total = sum(TIMINGS.values())
    return "\n".join([
        "# Reward formula: first diagnostic fit",
        "",
        f"Generated by `python -m src.pipelines.round1` on {datetime.now():%Y-%m-%d %H:%M}; "
        f"runtime {total / 60:.1f} min.",
        "",
        "Setup: features standardized over all candidates; formula = softmax choice model with L2 penalty "
        f"λ = {PENALTY}; 5-fold cross-validation over steps × 3 repeats; 95 % bootstrap intervals over steps. "
        "Formula features: " + ", ".join(f"`{f}`" for f in MODEL_FEATURES) + ". "
        "`formula + history` adds `dist_nearest_visited`. Boosting sees each feature also relative to its step's "
        "mean; `pixels` = 30 PCA components of the raw 20×20 window. `cnn` = small convolutional choice model "
        "on the raw window (softmax over the step's candidates, early stopping on 20 % of the training steps, "
        "180° rotation augmentation); `+ features` also feeds it the formula features.",
        "",
        "## Top-1 accuracy on unseen steps",
        *table("top1", True, "5 %"),
        "## Top-3 accuracy",
        *table("top3", True, "15 %"),
        "## Mean rank of the actual pick (1 = best)",
        *table("rank", False, "10.5"),
        "## Best single feature (chosen inside each training fold; most frequent choice)",
        "",
        *[f"- {SHORT[t]}: {names[t].index[0]} ({names[t].iloc[0]}/{names[t].sum()} folds)" for t in TRACES],
        "",
        "## Formula weights (per 1 SD; **bold** = 95 % interval excludes 0)",
        "",
        "`wall_center_dist` is a distance: a negative weight means the agent prefers walls in the centre.",
        "",
        *weight_lines,
        "",
        f"## Penalty check (formula top-1 for λ = {' / '.join(map(str, PENALTY_CHECK))})",
        "",
        *[f"- {SHORT[t]}: " + " / ".join(f"{v:.0%}" for v in r["penalty_top1"].values())
          for t, r in results.items()],
        "",
        "## Runtime per stage",
        "",
        *[f"- {name}: {seconds:.0f} s" for name, seconds in TIMINGS.items()],
        "",
    ])


def main() -> None:
    with stage("load features"):
        table = load_feature_table().sort_values(["trace", "step", "candidate"]).reset_index(drop=True)
    with stage("pixel components"):
        pixels = pixel_components(table["row"].to_numpy(), table["col"].to_numpy())
    z = table[["trace"]].copy()
    z[MODEL_FEATURES + HISTORY_FEATURES] = standardized(table, MODEL_FEATURES + HISTORY_FEATURES)
    z[PIXEL_FEATURES] = pixels
    windows = window_pixels(table["row"].to_numpy(), table["col"].to_numpy())

    results = {}
    for trace in TRACES:
        in_trace = (table["trace"] == trace).to_numpy()
        start = time.perf_counter()
        results[trace] = evaluate_trace(trace, table[in_trace], z[in_trace],
                                        windows[in_trace].reshape(-1, 20, PATCH, PATCH))
        print(f"{SHORT[trace]}: done in {time.perf_counter() - start:.0f} s", flush=True)

    accuracy, weights = accuracy_table(results), weight_table(results)
    RESULTS.mkdir(exist_ok=True)
    accuracy.to_csv(RESULTS / "accuracy.csv", index=False)
    weights.to_csv(RESULTS / "weights.csv", index=False)
    np.savez_compressed(RESULTS / "oof_scores.npz", **{
        f"{trace}|{method}": oof for trace, r in results.items() for method, oof in r["oof"].items()})

    with stage("figures"):
        save(plot_accuracy(accuracy), "accuracy.png", root=RESULTS)
        save(plot_weights(weights), "weights.png", root=RESULTS)
        image = agent_image()
        for trace in GPT_TRACES:
            result = results[trace]
            fig = plot_misses(trace, table[table["trace"] == trace], result["formula_scores"],
                              result["chosen"], image)
            save(fig, f"misses_{SHORT[trace].replace(' ', '_').lower()}.png", root=RESULTS)

    (RESULTS / "summary.md").write_text(summary(accuracy, weights, results), encoding="utf-8")
    print(f"Saved {(RESULTS / 'summary.md').relative_to(ROOT)}")
    print("Runtime per stage: " + ", ".join(f"{k} {v:.0f}s" for k, v in TIMINGS.items()))
    print(f"Total: {sum(TIMINGS.values()) / 60:.1f} min")


if __name__ == "__main__":
    main()
