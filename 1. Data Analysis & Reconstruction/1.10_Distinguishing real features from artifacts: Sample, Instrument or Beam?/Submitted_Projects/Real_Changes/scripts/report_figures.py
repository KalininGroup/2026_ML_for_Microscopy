"""The two figures of the 2-page report, in the Team One style (paper ground, ink text, green = ours, orange =
baseline, slate = third). Numbers come from reports/reproduced/ (run scripts.reproduce first).

    uv run python -m scripts.report_figures      writes docs/figures/report_fig1_method.png and report_fig2_results.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.ndimage import convolve  # noqa: E402

from origin.data import ROOT, challenge  # noqa: E402
from origin.model import Ensemble  # noqa: E402
from scripts.reproduce import EXAMPLES, OUT, _kernel, similarity_grid  # noqa: E402

PAPER, INK, MUTED, RULE = "#F4F2EC", "#0E110F", "#565C58", "#D6D2C7"
GREEN, TINT, ORANGE, SLATE = "#1F5A3D", "#DDE7DF", "#9A5B12", "#35557A"
FIGURES = ROOT / "docs" / "figures"


def style():
    for f in (ROOT / "docs" / "fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "Geist", "font.size": 8, "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": RULE, "figure.facecolor": PAPER,
        "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 9, "axes.titleweight": "medium", "axes.titlelocation": "left", "xtick.major.size": 0,
        "ytick.major.size": 0})


def figure_method(model, data):
    """(a-c) similarity of every pair of frames for the three causes; (d-f) three named parts and their effect."""
    fig = plt.figure(figsize=(7.3, 2.35))
    grid = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 0.12, 0.66, 0.66, 0.66], height_ratios=[1, 1],
                            wspace=0.36, hspace=0.12)
    ramp = LinearSegmentedColormap.from_list("ramp", [PAPER, TINT, GREEN])
    for n, case in enumerate(EXAMPLES.values()):
        ax = fig.add_subplot(grid[:, n])
        values = similarity_grid(model, data, case)
        ax.imshow(values, cmap=ramp, vmin=0.3, vmax=1)
        for (r, c), v in np.ndenumerate(values):
            ax.text(c, r, "1" if v == 1 else f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=6,
                    color=PAPER if v > 0.8 else INK)
        ax.set(xticks=range(5), yticks=range(5), xticklabels=range(1, 6), yticklabels=range(1, 6))
        ax.set_title(f"{'abc'[n]}  {['real sample', 'instrument step', 'beam damage'][n]}", fontsize=8)
        ax.set_xlabel(case, fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
    frame = data.frames(EXAMPLES["sample"])["frames"][0].astype(float)
    frame = (frame / frame.mean())[30:80, 30:80]
    weights = LinearSegmentedColormap.from_list("weights", [SLATE, PAPER, GREEN])
    for n, kind in enumerate(["blur", "astigmatism", "smear"]):
        k = _kernel(kind)
        top, bottom = fig.add_subplot(grid[0, 4 + n]), fig.add_subplot(grid[1, 4 + n])
        edge = np.abs(k).max()
        top.imshow(k, cmap=weights, vmin=-edge, vmax=edge)
        top.set_title(f"{'def'[n]}  {['blur', 'astigmatism', 'smear'][n]}", fontsize=7.5)
        top.set_anchor("S")                          # kernel and its result close together, level with a-c
        bottom.set_anchor("N")
        result = convolve(frame - frame.mean(), k, mode="reflect") + frame.mean()
        bottom.imshow(result, cmap="gray", vmin=frame.min(), vmax=frame.max())
        for ax in (top, bottom):
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
    fig.savefig(FIGURES / "report_fig1_method.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _legends_in_one_row(fig, axes, options):
    """One legend under each panel (two columns unless a panel says otherwise), all starting at the same height, below the lowest axis label."""
    fig.canvas.draw()
    bottom = min(ax.get_tightbbox().y0 for ax in axes) / fig.bbox.height
    for ax, extra in zip(axes, options):
        box = ax.get_position()
        ax.legend(frameon=False, fontsize=6.3, loc="upper center", borderaxespad=0,
                  bbox_to_anchor=((box.x0 + box.x1) / 2, bottom - 0.03), bbox_transform=fig.transFigure,
                  **{"ncol": 2, **extra})


def figure_results():
    """(a) challenge score; (b) correct answers with the first 3, 4 and 5 frames; (c) every test and validation
    answer: correct or wrong, sure or not."""
    test, valid = (pd.read_csv(OUT / f"{n}_scores.csv", index_col=0) for n in ("test", "synthetic_validation"))
    frames = pd.read_csv(OUT / "frames_needed.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.0), gridspec_kw={"width_ratios": [1.25, 1, 1], "wspace": 0.45})

    ax = axes[0]
    rows = [("our program", GREEN, "ours"), ("baseline", ORANGE, "baseline"),
            ('always "sample"', SLATE, 'always "sample"')]
    for i, (row, colour, label) in enumerate(rows):
        values = [test.loc[row, "challenge_score"], valid.loc[row, "macro_f1_all"]]
        x = np.arange(2) + (i - 1) * 0.27
        ax.bar(x, values, 0.25, color=colour, label=label)
        for xi, v in zip(x, values):
            ax.text(xi, v + 2, f"{v:.1f}", ha="center", fontsize=6.5, family="Geist Mono", color=INK)
    names = ["test (30)\nchallenge score:\nall + graphene &\nfrozen protein",
             "validation (120)\nmacro-F1,\nall recordings"]
    ax.set(xticks=[0, 1], xticklabels=names,
           ylim=(0, 105),
           yticks=[0, 25, 50, 75, 100],
           ylabel="score (× 100)")
    ax.tick_params(axis="x", labelsize=6.5)
    ax.set_title("a  Score")
    ax.grid(axis="y", color=RULE, linewidth=0.5)
    ax.set_axisbelow(True)

    ax = axes[1]
    for name, size, marker in (("synthetic validation (120)", 120, "o"), ("test (30)", 30, "s")):
        part = frames[frames["set"] == name]
        label = name.split(" (")[0].replace("synthetic ", "")
        ax.plot(part["frames"], 100 * part["ours"] / size, marker=marker, color=GREEN, markersize=3, linewidth=1.2,
                label=f"ours, {label}")
        ax.plot(part["frames"], 100 * part["baseline"] / size, marker=marker, color=ORANGE,
                markersize=3, linewidth=1.2, label=f"baseline, {label}")
    ax.set(xticks=[3, 4, 5], xlabel="frames given", ylabel="correct (%)", ylim=(0, 100))
    ax.set_title("b  Frames needed")
    ax.grid(axis="y", color=RULE, linewidth=0.5)

    ax = axes[2]
    models = Ensemble.load(ROOT / "config" / "cv")
    from origin.data import synthetic

    order = ("rs", "rn", "wn", "ws")
    groups = []
    for data in (challenge().labelled(), synthetic(range(21, 25))):
        answers = models.predict(data.evidence, data.cases)
        kinds = [("r" if a == data.labels[c]["origin"] else "w") + ("s" if s == "sure" else "n")
                 for c, a, s in zip(answers.index, answers["origin"], answers["sure"])]
        groups.append(sorted(kinds, key=order.index))
    style_of = {"rs": (GREEN, GREEN), "rn": ("none", GREEN), "wn": ("none", ORANGE), "ws": (ORANGE, ORANGE)}
    top = 0.0
    for name, kinds, columns in (("test (30)", groups[0], 10), ("validation (120)", groups[1], 15)):
        ax.text(-0.6, -top - 0.35, name, fontsize=6.5, color=MUTED, va="bottom")
        for n, k in enumerate(kinds):
            face, edge = style_of[k]
            ax.scatter(n % columns, -(top + 1 + n // columns), s=9, facecolors=face, edgecolors=edge, linewidths=0.7)
        top += 1 + len(kinds) // columns + 1.2
    for label, k in (("correct, sure", "rs"), ("correct, not sure", "rn"), ("wrong, not sure", "wn"),
                     ("wrong, sure", "ws")):
        face, edge = style_of[k]
        ax.scatter([], [], s=9, facecolors=face, edgecolors=edge, linewidths=0.7, label=label)
    ax.set(xlim=(-0.8, 15), ylim=(-top - 0.2, 1.2), xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("c  Rarely confidently wrong")
    _legends_in_one_row(fig, axes, [dict(handlelength=1, ncol=1),
                                    dict(handlelength=1.6, columnspacing=0.8),
                                    dict(handletextpad=0.2, columnspacing=0.8)])
    fig.savefig(FIGURES / "report_fig2_results.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_headline():
    """For the README, on black: correct answers (share) and challenge score per data set, ours vs the baseline."""
    import json

    scores = json.loads((ROOT / "reports" / "run_record.json").read_text())["scores"]
    sets = {"test (30)": "30 labelled cases (test, out of fold)",
            "validation (120)": "practice, seeds 21-24 (validation, majority vote)",
            "tuning, out of fold (600)": "practice, seeds 1-20 (tuning, out of fold)"}
    dark = {"figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black",
            "text.color": "white", "axes.labelcolor": "#b4b4b4", "xtick.color": "#b4b4b4",
            "ytick.color": "#b4b4b4", "axes.edgecolor": "#5c5c5c"}
    ours_c, base_c = "#3FA36B", "#C98A3A"
    with plt.rc_context(dark):
        fig, axes = plt.subplots(1, 2, figsize=(9, 2.5), gridspec_kw={"wspace": 0.55})
        labels = list(sets)
        rows = [(s["method"]["right"], s["baseline"]["right"], s["method"]["cases"])
                for s in (scores[v] for v in sets.values())]
        y = np.arange(len(rows))[::-1]
        ax = axes[0]
        for yi, (o, b, n) in zip(y, rows):
            ax.barh(yi + 0.2, 100 * o / n, 0.38, color=ours_c)
            ax.barh(yi - 0.2, 100 * b / n, 0.38, color=base_c)
            ax.text(100 * o / n + 1, yi + 0.2, f"{o}/{n}", va="center", fontsize=8, color="white")
            ax.text(100 * b / n + 1, yi - 0.2, f"{b}/{n}", va="center", fontsize=8, color="#b4b4b4")
        ax.set(yticks=y, yticklabels=labels, xlim=(0, 118), xlabel="correct answers (%)")
        ax.set_title("Correct answers", color="white")
        ax = axes[1]
        y2 = np.arange(3)[::-1]
        for yi, key in zip(y2, sets.values()):
            field = "final" if key.startswith("30") else "all"
            o, b = scores[key]["method"][field], scores[key]["baseline"][field]
            ax.barh(yi + 0.2, o, 0.38, color=ours_c, label="ours" if yi == 2 else None)
            ax.barh(yi - 0.2, b, 0.38, color=base_c, label="official baseline" if yi == 2 else None)
            ax.text(o + 1, yi + 0.2, f"{o:.1f}", va="center", fontsize=8, color="white")
            ax.text(b + 1, yi - 0.2, f"{b:.1f}", va="center", fontsize=8, color="#b4b4b4")
        kind = ["\nchallenge score" if s.startswith("test") else "\nmacro-F1, all" for s in sets]
        ax.set(yticks=y2, yticklabels=[s + k for s, k in zip(sets, kind)],
               xlim=(0, 118),
               xlabel="macro-F1 × 100")
        ax.set_title("Challenge score", color="white")
        fig.legend(frameon=False, fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13),
                   labelcolor="white")
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(FIGURES / "headline.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main():
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_method(Ensemble.load(ROOT / "config" / "cv"), challenge())
    figure_results()
    figure_headline()


if __name__ == "__main__":
    main()
