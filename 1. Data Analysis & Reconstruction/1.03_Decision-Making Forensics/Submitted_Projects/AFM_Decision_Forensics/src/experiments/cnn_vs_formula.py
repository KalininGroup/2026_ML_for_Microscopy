"""Plots the steps where the cached CNN ranks the actual pick first and the formula ranks it low, with a feature profile per GPT run."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.feature_table import chosen_of, design, load_table, standardized
from src.data.loading import GPT_TRACES, PATCH, SHORT, agent_image
from src.experiments.common import OUT
from src.features.sets import ROUND2
from src.models.black_box import cnn_cache_path, load_cached_cnn
from src.models.choice import PENALTY, cross_validate, formula, pick_metrics
from src.visualization.style import SERIES, save


def plot_wins(trace: str, rows: pd.DataFrame, steps: np.ndarray, cnn: np.ndarray, form: np.ndarray,
              chosen: np.ndarray, image: np.ndarray) -> plt.Figure:
    corners = rows[["row", "col"]].to_numpy().reshape(-1, 20, 2)
    fig, axes = plt.subplots(len(steps), 20, figsize=(20, 1.3 * len(steps)), squeeze=False)
    for i, step in enumerate(steps):
        form_pick = int(np.argmax(form[step]))
        for j, cand in enumerate(np.argsort(-cnn[step])):
            ax = axes[i, j]
            r, c = corners[step, cand]
            ax.imshow(image[r : r + PATCH, c : c + PATCH], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            tags = [t for t, on in (("ACTUAL", cand == chosen[step]), ("FORMULA", cand == form_pick)) if on]
            ax.set_title(" ".join(tags), fontsize=6, pad=1, weight="bold")
            color = SERIES[0] if cand == chosen[step] else SERIES[1] if cand == form_pick else None
            for spine in ax.spines.values():
                spine.set(edgecolor=color or "white", linewidth=3 if color else 0.5)
        rank = pick_metrics(form[step : step + 1], chosen[step : step + 1])["rank"][0]
        axes[i, 0].set_ylabel(f"step {step + 1}\nformula rank {rank:.0f}", fontsize=7, rotation=0,
                              ha="right", va="center")
    fig.suptitle(f"{SHORT[trace]}: steps the CNN gets right and the formula gets wrong. Sorted by CNN score "
                 "(left = CNN's pick); blue = actual, orange = formula's pick", y=1.0)
    return fig


def main() -> None:
    table = load_table()
    z = standardized(table, ROUND2)
    image = agent_image()
    profile_rows = []
    for trace in GPT_TRACES:
        if not cnn_cache_path(trace).exists():
            print(f"{SHORT[trace]}: CNN scores not cached yet, skipped")
            continue
        m = table["trace"] == trace
        chosen = chosen_of(table, trace)
        X = design(z[m], ROUND2)
        form = cross_validate(formula(X, chosen, PENALTY), len(chosen)).mean(axis=0)
        cnn = load_cached_cnn(trace).mean(axis=0)
        form_rank = pick_metrics(form, chosen)["rank"]
        cnn_rank = pick_metrics(cnn, chosen)["rank"]
        wins = np.where((cnn_rank == 1) & (form_rank >= 4))[0]
        losses = np.where((form_rank == 1) & (cnn_rank >= 4))[0]
        print(f"{SHORT[trace]}: CNN right & formula rank ≥ 4: {len(wins)} steps; formula right & CNN rank ≥ 4: "
              f"{len(losses)}; both right: {np.sum((cnn_rank == 1) & (form_rank == 1))}")
        if len(wins):
            save(plot_wins(trace, table[m], wins[:14], cnn, form, chosen, image),
                 f"experiments/cnn_wins_{SHORT[trace].replace(' ', '_').lower()}.png", root=OUT.parent)
            # Feature profile: actual pick minus formula's pick, in standard deviations, on CNN-win steps.
            form_pick = form.argmax(axis=1)
            diff = X[wins, chosen[wins]] - X[wins, form_pick[wins]]
            profile_rows.append(pd.Series(diff.mean(axis=0), index=ROUND2, name=SHORT[trace]))
    if profile_rows:
        profile = pd.DataFrame(profile_rows).round(2)
        profile.to_csv(OUT / "cnn_wins_profile.csv")
        print("\nActual pick minus formula's pick on CNN-win steps (SD units):")
        print(profile.T.to_string())


if __name__ == "__main__":
    main()
