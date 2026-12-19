"""Reproduce every number and chart in the video from the data, the parameters and the model classes.

    uv run python -m scripts.reproduce     prints the tables; writes reports/reproduced/*.png and *.csv (about 1 min)

The notebook (notebooks/walkthrough.ipynb) calls the same functions step by step. Nothing here reads earlier
answers: our answers come from OriginModel, the baseline's from the organisers' baseline.py, run now.
Evidence (the measured similarities etc.) is read from reports/; model.measure() recomputes it from the frames.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from origin.data import RESULTS, ROOT, baseline, challenge, score, synthetic  # noqa: E402
from origin.decide import similarity  # noqa: E402
from origin.model import Ensemble, OriginModel  # noqa: E402

OUT = RESULTS / "reproduced"
COLOR = {"sample": "#3d95f5", "instrument": "#ff8038", "beam": "#00c9a2", "ours": "#3d95f5", "baseline": "#8a8a8a",
         "always sample": "#3a3a3a"}
EXAMPLES = {"sample": "case-003", "instrument": "case-011", "beam": "case-025"}   # all graphene, all labelled


def _answers(model, data):
    return model.predict(data.evidence, data.cases)


def score_table(model: OriginModel, data) -> pd.DataFrame:
    """Our program, the organisers' baseline and always-"sample": correct answers, macro-F1 and challenge score."""
    ours = _answers(model, data)["origin"].to_dict()
    rows = {"our program": score(ours, data), "baseline": score(baseline(data), data),
            'always "sample"': score(dict.fromkeys(ours, "sample"), data)}
    table = pd.DataFrame(rows).T
    if data.name.startswith("synthetic"):     # the challenge score is only for the challenge's labelled 30
        table = table.drop(columns=["macro_f1_graphene_protein", "challenge_score"])
    return table


def sure_table(model: OriginModel, data) -> pd.DataFrame:
    """How often the answer is correct, split by sure / not sure."""
    found = _answers(model, data).join(data.info()["true_origin"])
    found["correct"] = found["origin"] == found["true_origin"]
    return found.groupby("sure")["correct"].agg(recordings="count", correct="sum")


def confusion(model: OriginModel, data) -> pd.DataFrame:
    """True cause (rows) against the answer (columns), for our program and for the organisers' baseline."""
    truth = {k: v["origin"] for k, v in data.labels.items()}
    ours = _answers(model, data)["origin"].to_dict()
    causes = ["sample", "instrument", "beam"]
    tables = {}
    for who, answers in (("our program", ours), ("baseline", baseline(data))):
        found = pd.crosstab(pd.Series([truth[k] for k in answers], name="true cause"),
                            pd.Series(list(answers.values()), name="answer"))
        tables[who] = found.reindex(index=causes, columns=causes, fill_value=0)
    return pd.concat(tables, axis=1)


def frames_table(model: OriginModel) -> pd.DataFrame:
    """Give only the first 3, 4 or 5 frames. Synthetic validation (120): an instrument fault that starts after the last
    frame given should be called "sample". Test (30): the labels have no start frame, so the label is kept."""
    rows = []
    validation, test = synthetic(range(21, 25)), challenge().labelled()
    for n in (3, 4, 5):
        tag = "" if n == 5 else f"-{n}-frames"
        t = synthetic(range(21, 25), RESULTS / "practice" / f"evidence{tag}.json")
        expected = {k: ("sample" if v["origin"] == "instrument" and n <= int(v["onset"]) else v["origin"])
                    for k, v in validation.labels.items()}
        ours, theirs = _answers(model, t), baseline(t, frames=n)
        rows.append(dict(frames=n, set="synthetic validation (120)",
                         ours=sum(ours["origin"][k] == expected[k] for k in ours.index),
                         ours_sure=sum(ours["origin"][k] == expected[k] and ours["sure"][k] == "sure"
                                       for k in ours.index),
                         baseline=sum(theirs[k] == expected[k] for k in theirs)))
        v = challenge(RESULTS / f"evidence{tag}.json").labelled()
        ours, theirs = _answers(model, v), baseline(v, frames=n)
        truth = {k: test.labels[k]["origin"] for k in ours.index}
        rows.append(dict(frames=n, set="test (30)", ours=sum(ours["origin"][k] == truth[k] for k in truth),
                         ours_sure=sum(ours["origin"][k] == truth[k] and ours["sure"][k] == "sure" for k in truth),
                         baseline=sum(theirs[k] == truth[k] for k in truth)))
    return pd.DataFrame(rows).set_index(["set", "frames"]).sort_index()


def similarity_grid(model: OriginModel, data, case: str) -> np.ndarray:
    """Similarity of every pair of frames (1 = only harmless changes), as the method measures it."""
    e = next(e for e in data.evidence if e["case"] == case)
    grid = np.ones((5, 5))
    for (i, j), v in zip(combinations(range(5), 2), similarity(e["free"])):
        grid[i, j] = grid[j, i] = v
    return grid


def tuning_curve(model: OriginModel, data, where: str = "decision.beam_change") -> pd.DataFrame:
    """How many tuning recordings come out correct as one threshold is moved from 1/4 to 4 times its value."""
    base = model.get(where)
    rows = [dict(factor=f, value=base * f, correct=model.set(where, float(base * f)).correct(
        data.evidence, data.cases, data.labels)) for f in 2.0 ** np.linspace(-2, 2, 41)]
    return pd.DataFrame(rows)


def leave_one_out(model: OriginModel, sets: dict) -> pd.DataFrame:
    """Each rule left out of the rules in turn (thresholds not retuned): correct answers per data set."""
    rows = []
    for name in ["(none)", *model.order]:
        trial = model if name == "(none)" else model.without(name)
        rows.append({"rule left out": name, **{k: trial.correct(d.evidence, d.cases, d.labels)
                                               for k, d in sets.items()}})
    return pd.DataFrame(rows).set_index("rule left out")


# ---------------------------------------------------------------- charts
def plot_scores(validation: pd.DataFrame, test: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [COLOR["ours"], COLOR["baseline"], COLOR["always sample"]]
    groups = [("synthetic validation set (120)\nmacro-F1 x 100", validation["macro_f1_all"]),
              ("test set (30)\nchallenge score", test["challenge_score"])]
    for g, (label, values) in enumerate(groups):
        for k, (who, v) in enumerate(values.items()):
            x = g * 4 + k
            ax.bar(x, v, color=colors[k], width=0.8)
            ax.text(x, v + 2, f"{v:.1f}", ha="center", weight="bold")
            ax.text(x, -9, who, ha="center", va="top", fontsize=8)
        ax.text(g * 4 + 1, -22, label, ha="center", va="top")
    ax.set(ylim=(0, 105), xticks=[], ylabel="macro-F1 x 100")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_grids(grids: dict, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (cause, (case, grid)) in zip(axes, grids.items()):
        ax.imshow(grid, cmap="Blues" if cause == "sample" else "Oranges" if cause == "instrument" else "Greens",
                  vmin=0.4, vmax=1)
        for (r, c), v in np.ndenumerate(grid):
            ax.text(c, r, "1" if v == 1 else f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=9,
                    color="white" if v > 0.8 else "black")
        ax.set(xticks=range(5), yticks=range(5), xticklabels=range(1, 6), yticklabels=range(1, 6),
               title=f"{cause}: {case}")
    fig.suptitle("Similarity of every pair of frames")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_frames(frames: pd.DataFrame, path: Path):
    validation = frames.loc["synthetic validation (120)"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(validation))
    ax.bar(x - 0.2, validation["ours"], 0.38, color=COLOR["ours"], alpha=0.4, label="our program, correct")
    ax.bar(x - 0.2, validation["ours_sure"], 0.38, color=COLOR["ours"], label="our program, correct and sure")
    ax.bar(x + 0.2, validation["baseline"], 0.38, color=COLOR["baseline"], label="baseline, correct")
    for k, (o, b) in enumerate(zip(validation["ours"], validation["baseline"])):
        ax.text(k - 0.2, o + 1, o, ha="center")
        ax.text(k + 0.2, b + 1, b, ha="center")
    ax.set(xticks=x, xticklabels=[f"{n} frames" for n in validation.index], ylim=(0, 125),
           ylabel="correct of 120", title="How many frames are needed? (synthetic validation set)")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_tuning(curve: pd.DataFrame, kept: float, path: Path):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(curve["value"], curve["correct"], color=COLOR["beam"])
    ax.axvline(kept, color="k", lw=1, ls=":")
    ax.text(kept, curve["correct"].min(), f"  kept: {curve['correct'][curve['factor'].sub(1).abs().idxmin()]}",
            va="bottom")
    ax.set(xscale="log", xlabel="beam threshold (decision.beam_change)", ylabel="tuning recordings correct",
           title="Tuning one threshold: model 1 on its 480 synthetic tuning recordings")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _kernel(kind: str, reach: int = 5) -> np.ndarray:
    """An 11 x 11 filter that does one kind of correction."""
    v, u = np.mgrid[-reach:reach + 1, -reach:reach + 1].astype(float)
    delta = (u == 0) & (v == 0)
    gauss = lambda su, sv, a=0.0: np.exp(-0.5 * (((u * np.cos(a) + v * np.sin(a)) / su) ** 2
                                                + ((-u * np.sin(a) + v * np.cos(a)) / sv) ** 2))
    if kind == "unchanged":
        k = delta * 1.0
    elif kind == "shift":                  # 3.5 px left, 2 px up: two neighbours share the weight
        k = np.zeros_like(u)
        k[reach + 2, reach + 3:reach + 5] = 0.5
    elif kind == "blur":                   # out of focus
        k = gauss(1.3, 1.3)
    elif kind == "sharpen":                # focus the other way
        k = 2.0 * delta - gauss(1.3, 1.3) / gauss(1.3, 1.3).sum()
    elif kind == "astigmatism":            # blurred more in one direction than the other
        k = gauss(2.2, 0.6, np.pi / 6)
    elif kind == "smear":                  # the holder moved during the exposure: a line
        k = gauss(3.0, 0.3, 0.0) * (np.abs(v) < 0.5)
    elif kind == "contrast":               # lower contrast: weights sum to less than 1
        k = 0.4 * delta
    return k / k.sum() if kind not in ("sharpen", "contrast") else k


def plot_transformations(data, path: Path):
    """The named parts of the transformation: each as a kernel (top) and its effect on a frame (bottom). The method
    applies a shift first, then one kernel that is a fitted linear combination of identity, blur, astigmatism and
    smear; the sum of the strengths is the contrast. Sharpen is a blur with negative strength."""
    from scipy.ndimage import convolve

    frame = data.frames(EXAMPLES["sample"])["frames"][0].astype(float)
    frame = (frame / frame.mean())[30:80, 30:80]
    kinds = ["unchanged", "shift", "blur", "sharpen", "astigmatism", "smear", "contrast"]
    weights = matplotlib.colors.LinearSegmentedColormap.from_list("weights", ["#4aa3ff", "black", "#ff5a4a"])
    fig, axes = plt.subplots(2, len(kinds), figsize=(2 * len(kinds), 4.6), facecolor="black")
    for (top, bottom), kind in zip(axes.T, kinds):
        k = _kernel(kind)
        off = np.abs(np.where(np.abs(k) < np.abs(k).max(), k, 0)).max()
        edge = off if kind == "sharpen" else 1 if kind == "contrast" else np.abs(k).max()  # sharpen: weak ring
        top.imshow(k, cmap=weights, vmin=-edge, vmax=edge)
        top.set_title(kind, fontsize=11, color="white")
        result = convolve(frame - frame.mean(), k, mode="reflect") + frame.mean()
        bottom.imshow(result, cmap="gray", vmin=frame.min(), vmax=frame.max())
        for ax in (top, bottom):
            ax.set(xticks=[], yticks=[])
            for side in ax.spines.values():
                side.set_color("#555555")
    axes[0, 0].set_ylabel("kernel", fontsize=10, color="white")
    axes[1, 0].set_ylabel("effect on\na frame", fontsize=10, color="white")
    fig.suptitle("The named distortions, fitted together as one transformation per pair of frames. "
                 "Red: positive weight, blue: negative.", fontsize=11, color="white")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="black")
    plt.close(fig)


def main(models: Path = ROOT / "config" / "cv"):
    """models: the folder of the cross-validated models (scripts/cv.py)."""
    OUT.mkdir(parents=True, exist_ok=True)
    model = Ensemble.load(models)
    data = challenge()
    test, validation, tuning = data.labelled(), synthetic(range(21, 25)), synthetic(range(1, 21))
    tables = {
        "synthetic_validation_scores": score_table(model, validation),
        "test_scores": score_table(model, test),
        "synthetic_validation_sure": sure_table(model, validation),
        "test_sure": sure_table(model, test),
        "synthetic_validation_confusion": confusion(model, validation),
        "test_confusion": confusion(model, test),
        "frames_needed": frames_table(model),
        "submission_counts": _answers(model, data.subset(lambda c: c not in data.labels))["origin"]
        .value_counts().to_frame("recordings"),
        "leave_one_rule_out": leave_one_out(model, {"synthetic validation (120)": validation, "test (30)": test}),
    }
    first = model.models[0]          # the tuning curve of model 1, on the recordings it was tuned on
    seen = tuning.subset(lambda c: model.fold.get(c) != 0)
    curve = tuning_curve(first, seen)
    tables["tuning_curve_beam_change"] = curve
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv")
        print(f"\n== {name}\n{t.to_string()}")
    plot_scores(tables["synthetic_validation_scores"], tables["test_scores"], OUT / "scores.png")
    plot_grids({c: (k, similarity_grid(model, data, k)) for c, k in EXAMPLES.items()}, OUT / "similarity_grids.png")
    plot_transformations(data, OUT / "transformations.png")
    plot_frames(tables["frames_needed"], OUT / "frames_needed.png")
    plot_tuning(curve, first.get("decision.beam_change"), OUT / "tuning_curve.png")
    print("\nwritten:", ", ".join(sorted(p.name for p in OUT.iterdir())))
    return tables


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "config" / "cv")
