"""Writes the feature table and the feature-comparison figures for all traces, plus the dataset summary.

Run: python -m src.visualization.previews.patch_stats → dataset_preview/stats/, dataset_preview/summary.md"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.feature_table import ALL_FEATURES, FEATURE_GROUPS, RANKED_FEATURES, feature_table
from src.data.loading import PATCH, PREVIEW, ROOT, TRACES, agent_image
from src.features.patch import junction_points, wall_mask
from src.visualization.style import save

SHORT = {t: t.replace("_decision_trace_", " ").replace("simulated", "sim").replace("gpt", "GPT") for t in TRACES}
NEW_PATCH_FEATURES = [f for g in ("walls", "stripes", "flatness", "composition", "direction") for f in FEATURE_GROUPS[g]]


def pick_percentiles(table: pd.DataFrame) -> pd.DataFrame:
    """Percentile (0 = lowest, 1 = highest of the 20) of each selected candidate, per feature."""
    ranks = table.groupby(["trace", "step"])[RANKED_FEATURES].rank(pct=True)
    ranks = (ranks - 1 / 20) / (1 - 1 / 20)
    ranks[["trace", "step"]] = table[["trace", "step"]]
    return ranks[table["selected"]]


def label_columns(ax: plt.Axes, features: list[str]) -> None:
    """Feature names below, group names above, separators between groups."""
    ax.set_xticks(range(len(features)), features, rotation=60, ha="right", fontsize=8)
    start = 0
    for group, members in FEATURE_GROUPS.items():
        width = sum(f in features for f in members)
        if not width:
            continue
        ax.text(start + width / 2 - 0.5, -0.8, group, ha="center", va="bottom", fontsize=9, weight="bold")
        if start:
            ax.axvline(start - 0.5, color="black", lw=1.5)
        start += width


def plot_percentiles(picks: pd.DataFrame) -> plt.Figure:
    grouped = picks.groupby("trace")[RANKED_FEATURES]
    mean = grouped.mean().loc[list(TRACES)]
    half_width = (1.96 * grouped.std() / np.sqrt(grouped.count())).loc[list(TRACES)]
    significant = (mean - half_width > 0.5) | (mean + half_width < 0.5)

    fig, ax = plt.subplots(figsize=(20, 6.5))
    shown = ax.imshow(mean, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
    ax.imshow(np.where(significant, np.nan, 1.0), cmap="Greys", vmin=0, vmax=1, alpha=0.65, aspect="auto")
    for (i, j), value in np.ndenumerate(mean.to_numpy()):
        sig = significant.iat[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                weight="bold" if sig else "normal", color="black" if sig else "gray")
    label_columns(ax, RANKED_FEATURES)
    ax.set_yticks(range(len(TRACES)), [SHORT[t] for t in TRACES])
    fig.colorbar(shown, ax=ax, pad=0.01, label="mean percentile of selected candidate")
    ax.set_title("Where does the selected candidate rank within its step?  "
                 "(0.5 = no preference; faded = 95 % interval includes 0.5)", pad=28)
    return fig


def single_feature_accuracy(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Top-1 accuracy of argmax and argmin rules, per trace and feature."""
    results = {}
    for sign in (1, -1):
        def hit(g: pd.DataFrame) -> pd.Series:
            values = sign * g[RANKED_FEATURES].to_numpy(dtype=float)
            values = np.where(np.isnan(values), -np.inf, values)
            return pd.Series(g["selected"].to_numpy()[values.argmax(axis=0)], index=RANKED_FEATURES)
        results[sign] = table.groupby(["trace", "step"]).apply(hit, include_groups=False).groupby("trace").mean()
    return results[1].loc[list(TRACES)], results[-1].loc[list(TRACES)]


def plot_accuracy(highest: pd.DataFrame, lowest: pd.DataFrame) -> plt.Figure:
    best = np.maximum(highest, lowest)
    fig, ax = plt.subplots(figsize=(20, 6.5))
    shown = ax.imshow(best * 100, cmap="viridis", vmin=0, vmax=60, aspect="auto")
    for (i, j), value in np.ndenumerate(best.to_numpy()):
        arrow = "↑" if highest.iat[i, j] >= lowest.iat[i, j] else "↓"
        ax.text(j, i, f"{value:.0%}\n{arrow}", ha="center", va="center", fontsize=6.5,
                color="white" if value < 0.35 else "black")
    label_columns(ax, RANKED_FEATURES)
    ax.set_yticks(range(len(TRACES)), [SHORT[t] for t in TRACES])
    fig.colorbar(shown, ax=ax, pad=0.01, label="top-1 accuracy (%)")
    ax.set_title("Single-feature rule: pick the highest (↑) or lowest (↓) value  (random = 5 %, scale capped at 60 %)",
                 pad=28)
    return fig


def plot_distributions(table: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(len(ALL_FEATURES), len(TRACES),
                             figsize=(2 * len(TRACES), 1.25 * len(ALL_FEATURES)))
    for j, name in enumerate(TRACES):
        rows = table[table["trace"] == name]
        for i, feature in enumerate(ALL_FEATURES):
            ax = axes[i, j]
            values = rows[feature].dropna()
            bins = np.linspace(values.min(), values.max(), 25) if values.nunique() > 25 else \
                np.arange(values.min() - 0.5, values.max() + 1.5)
            ax.hist(values, bins=bins, density=True, color="lightgray")
            ax.hist(values[rows["selected"]], bins=bins, density=True, histtype="step", color="red")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(SHORT[name], fontsize=9)
            if j == 0:
                ax.set_ylabel(feature, fontsize=7, rotation=0, ha="right", va="center")
    fig.suptitle("Feature distributions: all candidates (gray) vs. selected (red)", y=1.0)
    return fig


def distinct_windows(table: pd.DataFrame) -> pd.DataFrame:
    return table.drop_duplicates(["row", "col"])


def plot_correlation(table: pd.DataFrame) -> plt.Figure:
    features = [f for f in RANKED_FEATURES if f not in FEATURE_GROUPS["history"] + ["candidate_index"]]
    windows = distinct_windows(table)
    corr = windows[features].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(13, 11))
    shown = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(features)), features, rotation=70, ha="right", fontsize=8)
    ax.set_yticks(range(len(features)), features, fontsize=8)
    for (i, j), value in np.ndenumerate(corr.to_numpy()):
        if i != j and abs(value) >= 0.5:
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=6)
    fig.colorbar(shown, ax=ax, shrink=0.8, label="Spearman correlation")
    ax.set_title(f"Feature correlation over {len(windows)} distinct windows "
                 "(values shown where |ρ| ≥ 0.5)")
    return fig


def plot_examples(table: pd.DataFrame, image: np.ndarray, n: int = 6) -> plt.Figure:
    windows = distinct_windows(table)
    fig, axes = plt.subplots(len(NEW_PATCH_FEATURES), 2 * n + 1,
                             figsize=(2 * n + 2, 1.15 * len(NEW_PATCH_FEATURES)),
                             gridspec_kw={"width_ratios": [1] * n + [0.3] + [1] * n})
    for i, feature in enumerate(NEW_PATCH_FEATURES):
        ordered = windows.sort_values(feature)
        for j, (_, w) in enumerate(pd.concat([ordered.head(n), ordered.tail(n)]).iterrows()):
            ax = axes[i, j if j < n else j + 1]
            ax.imshow(image[w["row"] : w["row"] + PATCH, w["col"] : w["col"] + PATCH], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{w[feature]:.2f}", fontsize=6, pad=1)
        axes[i, 0].set_ylabel(feature, fontsize=7, rotation=0, ha="right", va="center")
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
        axes[i, n].axis("off")
    fig.suptitle(f"Lowest {n} (left) and highest {n} (right) windows for each new feature", y=1.0)
    return fig


def plot_wall_detection(table: pd.DataFrame, image: np.ndarray, n: int = 16) -> plt.Figure:
    sample = distinct_windows(table).sample(n, random_state=0)
    fig, axes = plt.subplots(2, n, figsize=(1.3 * n, 3))
    for j, (_, w) in enumerate(sample.iterrows()):
        patch = image[w["row"] : w["row"] + PATCH, w["col"] : w["col"] + PATCH].astype(float)
        walls = wall_mask(patch)
        axes[0, j].imshow(patch, cmap="gray", vmin=0, vmax=1)
        axes[1, j].imshow(patch, cmap="gray", vmin=0, vmax=1)
        axes[1, j].imshow(np.ma.masked_where(~walls, walls), cmap="autumn", alpha=0.8, interpolation="nearest")
        ys, xs = np.nonzero(junction_points(walls))
        axes[1, j].scatter(xs, ys, c="cyan", s=10)
        axes[0, j].set_title(f"wall {walls.mean():.2f}", fontsize=7)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Wall detection on random windows: walls (red), junction points (cyan)", y=1.02)
    return fig


def candidate_sets(table: pd.DataFrame) -> dict[str, list[frozenset]]:
    return {
        name: [frozenset(zip(g["row"], g["col"])) for _, g in rows.groupby("step")]
        for name, rows in table.groupby("trace")
    }


def plot_overlap(sets: dict[str, list[frozenset]]) -> plt.Figure:
    shared = np.array([[sum(a == b for a, b in zip(sets[x], sets[y])) for y in TRACES] for x in TRACES])
    labels = [SHORT[t] for t in TRACES]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(shared, cmap="viridis")
    ax.set_xticks(range(len(TRACES)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(TRACES)), labels)
    for (i, j), value in np.ndenumerate(shared):
        ax.text(j, i, value, ha="center", va="center", color="white", fontsize=8)
    ax.set_title("Steps with the identical candidate set (same step index)")
    return fig


def summary(table: pd.DataFrame, sets: dict[str, list[frozenset]]) -> str:
    lines = [
        "# Dataset summary",
        "",
        "| trace | steps | unique selected positions | unique offered positions "
        "| mean step distance (px) | score values | selected-index counts (0–19) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in TRACES:
        rows = table[table["trace"] == name]
        chosen = rows[rows["selected"]].sort_values("step")
        steps = np.hypot(np.diff(chosen["row"]), np.diff(chosen["col"])).mean()
        scores = ", ".join(f"{s:g}" for s in sorted(chosen["score"].dropna().unique()))
        counts = np.bincount(chosen["candidate"], minlength=20)
        lines.append(
            f"| {name} | {len(sets[name])} | {len(set(zip(chosen['row'], chosen['col'])))} "
            f"| {len(set().union(*sets[name]))} | {steps:.1f} | {scores or '—'} | {' '.join(map(str, counts))} |"
        )
    identical = [t for t in TRACES if sets[t] == sets[TRACES[0]]]
    lines += [
        "",
        f"- Identical candidate sets at every step: {', '.join(identical)}.",
        "- Every candidate patch is an exact 20×20 crop of the min-max normalized Amplitude2 image.",
        "- `position` in the traces = (col + 10, row + 10) of the patch's top-left corner (its centre).",
        "- Candidate locations: `candidates/candidate_positions.csv`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    table = feature_table()
    image = agent_image()
    path = PREVIEW / "stats" / "features.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"Saved {path.relative_to(ROOT)}")

    save(plot_percentiles(pick_percentiles(table)), "stats/winner_percentile.png")
    save(plot_accuracy(*single_feature_accuracy(table)), "stats/single_feature_accuracy.png")
    save(plot_distributions(table), "stats/feature_distributions.png")
    save(plot_correlation(table), "stats/feature_correlation.png")
    save(plot_examples(table, image), "stats/feature_examples.png")
    save(plot_wall_detection(table, image), "stats/wall_detection.png")
    sets = candidate_sets(table)
    save(plot_overlap(sets), "stats/trace_overlap.png")

    path = PREVIEW / "summary.md"
    path.write_text(summary(table, sets), encoding="utf-8")
    print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
