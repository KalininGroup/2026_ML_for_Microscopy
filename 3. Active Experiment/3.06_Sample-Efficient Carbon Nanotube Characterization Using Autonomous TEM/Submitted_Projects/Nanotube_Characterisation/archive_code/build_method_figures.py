"""Figures for the data, prior, survey and measurement sections of the full report.

Writes into output/visualisations/:
  method_01_specimen_rule.png  - main diameter vs catalyst size, and temperature ranges
  method_02_prior_cases.png    - recipe prior vs true distribution for three eval specimens
  method_03_survey_target.png  - a real temtwin survey frame, a targeted high-mag frame,
                                 and the intensity profile across one detected tube

Needs temtwin and the tem_cnt_data checkout:
    python3 archive_code/build_method_figures.py --cnt-data ~/repositories/cab-ucf/tem_cnt_data
"""
from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "solution"))

import agent as A                                                     # noqa: E402
from measure import measure, scout_targets                            # noqa: E402
from prior import (fit_mixture_prior, predict_mixture_prior,          # noqa: E402
                   reactor_log, reference_quantiles, QUANTILES)

VIS = ROOT / "output" / "visualisations"
TEAL, RUST, GREY = "#00616E", "#AB4C27", "#58636B"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9.5, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})


def specimens(data):
    out = []
    for split in ("train", "eval"):
        for p in sorted((data / split).glob("S*.toml"), key=lambda p: int(p.stem[1:])):
            text = p.read_text()
            log = reactor_log(text.splitlines()[0])
            kinds = [k for f in tomllib.loads(text)["cnt"] for k in f["kind"]]
            main = max(kinds, key=lambda k: k["weight"])
            out.append({"split": split, "id": p.stem, "catalyst": log[0], "temp": log[1],
                        "main": main["d"][0], "n_pop": len(kinds)})
    return out


def fig_rule(data):
    rows = specimens(data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for split, marker, colour in (("train", "o", TEAL), ("eval", "s", RUST)):
        g = [r for r in rows if r["split"] == split]
        ax1.scatter([r["catalyst"] for r in g], [r["main"] for r in g], marker=marker,
                    s=26, color=colour, label=f"{split} ({len(g)})", alpha=0.85)
    x = np.linspace(0, 17.5, 50)
    ax1.plot(x, 0.85 * x, "k--", lw=1, label="diameter = 0.85 x catalyst")
    ax1.set_xlabel("Catalyst particle size from the reactor log (nm)")
    ax1.set_ylabel("Median diameter of main population (nm)")
    ax1.set_title("The main diameter follows the catalyst size")
    ax1.legend(fontsize=8)
    tr = [r["temp"] for r in rows if r["split"] == "train"]
    ev = [r["temp"] for r in rows if r["split"] == "eval"]
    bins = np.arange(650, 1110, 25)
    ax2.hist([tr, ev], bins=bins, color=[TEAL, RUST], label=["train", "eval"])
    ax2.axvline(max(tr), color="k", ls="--", lw=1)
    ax2.text(max(tr) + 6, ax2.get_ylim()[1] * 0.85, f"hottest training\nrun: {max(tr):.0f} \u00b0C",
             fontsize=8)
    ax2.set_xlabel("Reactor temperature (\u00b0C)")
    ax2.set_ylabel("Number of specimens")
    ax2.set_title("Evaluation runs are hotter than any training run")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(VIS / "method_01_specimen_rule.png")
    plt.close(fig)
    print("wrote method_01_specimen_rule.png")


def fig_prior_cases(data):
    model = fit_mixture_prior(data / "train")
    cases = [("S12", "Recipe works well"), ("S1", "Hidden thick population"),
             ("S15", "Wrong spread")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for ax, (sid, title) in zip(axes, cases):
        path = data / "eval" / f"{sid}.toml"
        truth = reference_quantiles(path)
        prior = predict_mixture_prior(model, reactor_log(path.read_text().splitlines()[0]))
        w1 = float(np.abs(prior - truth).mean())
        ax.plot(QUANTILES, truth, color=GREY, lw=2, label="true distribution")
        ax.plot(QUANTILES, prior, color=TEAL, lw=1.6, ls="--", label="recipe prior")
        ax.fill_between(QUANTILES, truth, prior, color=RUST, alpha=0.18, label="gap = W1")
        ax.set_title(f"eval {sid}: {title}\nW1 = {w1:.2f} nm", fontsize=9.5)
        ax.set_xlabel("Quantile (fraction of tubes)")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.tick_params(axis="y", which="minor", labelsize=7)
    axes[0].set_ylabel("Diameter (nm, log scale)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(VIS / "method_02_prior_cases.png")
    plt.close(fig)
    print("wrote method_02_prior_cases.png")


def profile_across(image, tube, half_px=None):
    """Average intensity profile perpendicular to a detected tube."""
    a = np.deg2rad(tube.angle_deg)
    d_px = tube.diameter_nm / tube.pixel_nm
    half_px = half_px or max(12, int(1.6 * d_px))
    t = np.arange(-half_px, half_px + 1)
    best = None
    for sign in (1, -1):
        along = np.array([np.cos(a), sign * np.sin(a)])      # (col, row)
        normal = np.array([-along[1], along[0]])
        profs = []
        for s in np.linspace(-0.3, 0.3, 9) * tube.visible_length_nm / tube.pixel_nm:
            cols = tube.x_px + s * along[0] + t * normal[0]
            rows = tube.y_px + s * along[1] + t * normal[1]
            profs.append(map_coordinates(image, [rows, cols], order=1, mode="nearest"))
        prof = np.mean(profs, axis=0)
        contrast = prof.max() - prof.min()
        if best is None or contrast > best[0]:
            best = (contrast, prof)
    return t, best[1]


def fig_survey_target(data, seed=19):
    import temtwin
    spec = (data / "train" / "S3.toml").read_text()
    scope, _ = temtwin.open("train-S3", samples=[spec], n=384, seed=seed)
    positions = A.fields(seed, 12, 1.45e-6)
    for _ in range(12):
        survey = A.acquire(scope, next(positions), A.SURVEY)
        targets = scout_targets(survey.data, survey.dx * 1e9)[:2]
        for off in targets:
            frame = A.acquire(scope, None, A.BALANCED, off)
            tubes = measure(frame.data, frame.dx * 1e9, optics=A.BALANCED)
            if tubes:
                return _draw_survey_target(survey, targets, off, frame, tubes)
    raise RuntimeError("no target produced a detection")


def _draw_survey_target(survey, targets, off, frame, tubes):
    s_img = np.asarray(survey.data, float)
    h, w = s_img.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(11, 3.9),
                                     gridspec_kw={"width_ratios": [1, 1, 1.05]})
    a1.imshow(s_img, cmap="gray")
    for i, t in enumerate(targets):
        px, py = cx + t[0] / survey.dx, cy + t[1] / survey.dx
        chosen = np.allclose(t, off)
        a1.add_patch(plt.Circle((px, py), 22, fill=False, lw=1.8,
                                color=RUST if chosen else "yellow"))
        a1.text(px + 25, py, f"target {i+1}", color=RUST if chosen else "yellow", fontsize=8)
    span = w * survey.dx * 1e9
    a1.set_title(f"1. Survey: 6,000x, {span:.0f} nm wide\n{survey.dx*1e9:.1f} nm per pixel", fontsize=9)
    a1.axis("off")

    f_img = np.asarray(frame.data, float)
    a2.imshow(f_img, cmap="gray")
    tube = tubes[0]
    a = np.deg2rad(tube.angle_deg)
    L = tube.visible_length_nm / tube.pixel_nm / 2
    for sign, colour in ((1, RUST),):
        a2.plot([tube.x_px - L * np.cos(a), tube.x_px + L * np.cos(a)],
                [tube.y_px - sign * L * np.sin(a), tube.y_px + sign * L * np.sin(a)],
                color=colour, lw=1.2, alpha=0.8)
    for tb in tubes:
        a2.plot(tb.x_px, tb.y_px, "o", ms=5, color=RUST)
        a2.text(tb.x_px + 6, tb.y_px - 6, f"{tb.diameter_nm:.1f} nm\nconf {tb.confidence:.2f}",
                color=RUST, fontsize=7.5,
                bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=1))
    fspan = f_img.shape[0] * frame.dx * 1e9
    a2.set_title(f"2. Target at 120,000x, {fspan:.0f} nm wide\n{len(tubes)} tube(s) detected",
                 fontsize=9)
    a2.axis("off")

    t, prof = profile_across(f_img, tube)
    x_nm = t * tube.pixel_nm
    a3.plot(x_nm, prof, color=TEAL, lw=1.6)
    lo, hi = -tube.diameter_nm / 2, tube.diameter_nm / 2
    for x in (lo, hi):
        a3.axvline(x, color=RUST, ls="--", lw=1)
    yl = a3.get_ylim()
    a3.annotate("", xy=(hi, yl[0] + 0.12 * (yl[1] - yl[0])), xytext=(lo, yl[0] + 0.12 * (yl[1] - yl[0])),
                arrowprops=dict(arrowstyle="<->", color=RUST))
    a3.text(0, yl[0] + 0.16 * (yl[1] - yl[0]), f"measured {tube.diameter_nm:.2f} nm",
            ha="center", color=RUST, fontsize=8.5)
    a3.set_xlabel("Distance across the tube (nm)")
    a3.set_ylabel("Image intensity (counts)")
    a3.set_title("3. Intensity across the tube:\ntwo walls = two dips", fontsize=9)
    fig.tight_layout()
    fig.savefig(VIS / "method_03_survey_target.png")
    plt.close(fig)
    print("wrote method_03_survey_target.png",
          [(round(tb.diameter_nm, 2), round(tb.confidence, 2), round(tb.visible_length_nm, 1)) for tb in tubes])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cnt-data", type=Path, required=True)
    args = ap.parse_args()
    fig_rule(args.cnt_data)
    fig_prior_cases(args.cnt_data)
    fig_survey_target(args.cnt_data)


if __name__ == "__main__":
    main()
