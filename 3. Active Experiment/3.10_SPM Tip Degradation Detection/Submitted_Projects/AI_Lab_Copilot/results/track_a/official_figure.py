"""Figure and stored table: our final tip alarm against the organisers' baseline on the 50 official validation scans.

    F:/Anaconda/envs/microhack/python.exe results/track_a/official_figure.py         figure from the stored table
    conda run -n microhack python results/track_a/official_figure.py --score         run the harness again first (torch, minutes)

`official_table.json`: per-scan results of the organisers' harness (causality audit on) in their convention, the alarm level set
on val's clean scans; tip rows "constant" and "Villarrubia" behind our own single level from d16_tip_table.py. Ranges: 95 % from
resampling the 10 clean and 40 damaged scans 4000 times at the fixed level. Writes official_figure.png and, with the top row
alone, official_figure_slide.png (1920 x 1080 each).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from copilot.official import scoring  # first: sets the DLL folder

import numpy as np

TABLE = HERE / "official_table.json"
DETECTORS = {"ours": "copilot.detect.submission:SubmissionDetector", "baseline": scoring.BASELINE}
BLUE, GREY, LIGHT, INK, MUTED = "#257de0", "#8a8a8a", "#a9c9f0", "#191919", "#666666"


def run() -> None:
    """Harness runs of both detectors, and the two other tip rows of our alarm."""
    out = {}
    for name, spec in DETECTORS.items():
        rep = scoring.score(spec, "val", workers=6, fast=name == "baseline")
        out[name] = {k: rep[k] for k in ("detector", "tau", "false_alarm_rate_clean", "latency_lines", "trigger_outcomes_degraded", "macro_f1",
                                         "radius_rmse_nm_classes_1_2", "surface_rmse_nm_degraded", "causality_audit", "per_scan")}
        print(scoring.summary(rep), flush=True)
    rows = json.loads((HERE.parents[2] / "HackathonNSF_ext/copilot_data/d2/d16_model_v3.json").read_text())
    for part in ("radius", "surface"):
        out[part] = {m: [r[part][m] for r in rows if r["list"] == "val" and m in r[part]] for m in ("constant", "Villarrubia")}
    TABLE.write_text(json.dumps(out, indent=1), encoding="utf-8")


def numbers(rows: list[dict]) -> dict[str, float]:
    """Found, missed, delay and macro-F1 of a list of scans."""
    dam = [r for r in rows if r["degradation_class"]]
    f1 = []
    for c in range(5):
        hit = sum(r["degradation_class"] == c == r["predicted_class"] for r in rows)
        both = sum(r["degradation_class"] == c for r in rows) + sum(r["predicted_class"] == c for r in rows)
        f1.append(2 * hit / both if both else 0.0)
    late = [r["latency_lines"] for r in dam]
    return {"found": sum(r["outcome"] == "valid" for r in dam), "missed": sum(r["outcome"] == "missed" for r in dam),
            "median": float(np.median(late)), "mean": float(np.mean(late)), "f1": float(np.mean(f1))}


def spread(draw, n: int = 4000) -> np.ndarray:
    return np.percentile([draw() for _ in range(n)], (2.5, 97.5), axis=0)


def main() -> None:
    if "--score" in sys.argv:
        run()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, rng = json.loads(TABLE.read_text(encoding="utf-8")), np.random.default_rng(0)
    val, ci = {}, {}
    for name in DETECTORS:
        rows = t[name]["per_scan"]
        val[name] = numbers(rows)
        assert val[name]["missed"] == t[name]["trigger_outcomes_degraded"]["missed"] and np.isclose(val[name]["f1"], t[name]["macro_f1"])
        assert np.isclose(val[name]["median"], t[name]["latency_lines"]["median"])
        clean, dam = ([r for r in rows if bool(r["degradation_class"]) == k] for k in (False, True))
        pick = lambda v: [v[i] for i in rng.integers(0, len(v), len(v))]
        keys = list(val[name])
        lo, hi = spread(lambda: list(numbers(pick(clean) + pick(dam)).values()))
        ci[name] = {k: (a, b) for k, a, b in zip(keys, lo, hi)}
        print(name, f"level {t[name]['tau']:.4f}", {k: (round(val[name][k], 3), [round(float(x), 3) for x in ci[name][k]]) for k in keys})
    mean = {}
    for part, key in (("radius", "radius_rmse"), ("surface", "surface_rmse")):
        groups = {"ours": [r[key] for r in t["ours"]["per_scan"] if r["degradation_class"] and key in r], **t[part],
                  "baseline": [r[key] for r in t["baseline"]["per_scan"] if r["degradation_class"] and key in r]}
        for k, v in groups.items():
            v = np.array(v)
            lo, hi = spread(lambda: v[rng.integers(0, v.size, v.size)].mean())
            mean[part, k] = (v.mean(), lo, hi)
            print(part, k, f"{v.mean():.2f} [{lo:.2f}, {hi:.2f}] n {v.size}")

    plt.rcParams.update({"font.size": 17, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "font.family": "sans-serif"})
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    fig.text(0.03, 0.925, "Our alarm finds 30 of 40 tip changes, the organisers' baseline 2 of 40", fontsize=26, weight="bold")
    fig.text(0.03, 0.878, "50 official validation scans, level set the organisers' way: no false alarm on the 10 undamaged scans", fontsize=18, color=MUTED)

    def bars(box, title, note, rows, top, fmt, colors) -> None:
        ax = fig.add_axes(box)
        y = np.arange(len(rows))[::-1]
        for k, (label, v, lo, hi) in zip(y, rows):
            ax.barh(k, v, 0.58, color=colors[label])
            ax.plot([lo, hi], [k, k], color=INK, lw=1.6, solid_capstyle="butt")
            ax.text(max(v, hi) + 0.025 * top, k, fmt(v), va="center", fontsize=22 if len(rows) == 2 else 19, weight="bold" if colors[label] == BLUE else "normal")
        ax.set(yticks=y, yticklabels=[r[0] for r in rows], xlim=(0, top * 1.16), xticks=[], ylim=(-0.55, len(rows) - 0.45))
        ax.tick_params(length=0)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#bbbbbb")
        fig.text(box[0] - (0.085 if len(rows) == 2 else 0.19), box[1] + box[3] + 0.045, title, fontsize=20, weight="bold")
        fig.text(box[0] - (0.085 if len(rows) == 2 else 0.19), box[1] + box[3] + 0.012, note, fontsize=15, color=MUTED)

    two = {"ours": BLUE, "baseline": GREY}
    get = lambda k: [(n, val[n][k], *ci[n][k]) for n in DETECTORS]
    bars([0.115, 0.555, 0.205, 0.21], "Tip changes found", "of 40, more is better", get("found"), 40, "{:.0f}".format, two)
    bars([0.445, 0.555, 0.205, 0.21], "Delay until the alarm", "median, scan lines, less is better", get("median"), 500, "{:.0f}".format, two)
    bars([0.775, 0.555, 0.195, 0.21], "Kind of damage named", "macro-F1, 1 = perfect", get("f1"), 1, "{:.2f}".format, two)
    names = {"ours": "our network", "constant": "constant 18 nm", "Villarrubia": "classical estimate", "baseline": "baseline"}
    four = {"our network": BLUE, "constant 18 nm": LIGHT, "classical estimate": LIGHT, "baseline": GREY}
    for part, x, title, note, top in (("radius", 0.22, "Error of the tip radius", "mean, nm, less is better", 16), ("surface", 0.70, "Error of the repaired image", "mean, nm, less is better", 5.5)):
        bars([x, 0.165, 0.27, 0.245], title, note, [(names[k], *mean[part, k]) for k in names], top, "{:.1f}".format, four)
    fig.text(0.03, 0.066, "Black lines: 95 % range from resampling the scans. A missed or too early alarm counts with all remaining lines. Radius from 20 scans, image from 34.\n"
             "Radius and image: behind our alarm at its own single level (0.87), where 2 of the 10 undamaged scans alarm. Limits: the lead of the network over the constant\n"
             "radius is not settled on these 20 scans; on mostly empty samples about half of the damage stays unseen (our own simulated scans).",
             fontsize=13, color=MUTED, va="center", linespacing=1.45)
    fig.savefig(HERE / "official_figure.png", dpi=120)

    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")  # the top row alone, for the video slide; `bars` draws into `fig`
    plt.rcParams["font.size"] = 22
    fig.text(0.04, 0.875, "Our alarm finds 30 of 40 tip changes,\nthe organisers' baseline 2 of 40", fontsize=36, weight="bold", va="center", linespacing=1.25)
    fig.text(0.04, 0.755, "50 official validation scans, no false alarm on the 10 undamaged ones", fontsize=21, color=MUTED)
    bars([0.125, 0.22, 0.2, 0.36], "Tip changes found", "of 40, more is better", get("found"), 40, "{:.0f}".format, two)
    bars([0.455, 0.22, 0.2, 0.36], "Delay until the alarm", "median lines, less is better", get("median"), 500, "{:.0f}".format, two)
    bars([0.785, 0.22, 0.17, 0.36], "Kind of damage", "score, 1 = perfect", get("f1"), 1, "{:.2f}".format, two)
    fig.text(0.04, 0.085, "Simulated scans. Alarm level set the organisers' way, on the 10 undamaged scans. Black lines: 95 % range from resampling the scans.\n"
             "On mostly empty samples about half of the damage stays unseen (our own simulated scans).", fontsize=15, color=MUTED, va="center", linespacing=1.45)
    fig.savefig(HERE / "official_figure_slide.png", dpi=120)


if __name__ == "__main__":
    main()
