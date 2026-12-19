"""Controlled validation of stage-constrained subpixel registration."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .registration import register_pair_stage_constrained, shift_with_valid_mask


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "official" / "challenges" / "05-sample-instrument-beam" / "data"
RESULTS = ROOT / "results" / "phase2"
FIGURES = ROOT / "figures" / "phase2" / "registration"
COLORS = {"sample": "#2A9D8F", "instrument": "#E76F51", "beam": "#457B9D"}


def save_all(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", dpi=300 if suffix == "png" else None, bbox_inches="tight")


def synthetic_trials(rng: np.random.Generator) -> pd.DataFrame:
    sources = [
        ("case-004", 0.8929),
        ("case-001", 1.7857),
        ("case-003", 0.2679),
    ]
    rows = []
    for case, pixel_a in sources:
        original = np.load(DATA / "series" / f"{case}.npz")["frames"][0].astype(float)
        latent = gaussian_filter(original, 0.55)
        for trial in range(12):
            image_dx, image_dy = rng.uniform(-2.0, 2.0, size=2)
            shifted, valid = shift_with_valid_mask(latent, image_dx, image_dy, order=3)
            fill = float(np.median(latent))
            shifted[~valid] = fill
            reference = rng.poisson(np.clip(latent, 0, None)).astype(float)
            moving = rng.poisson(np.clip(shifted, 0, None)).astype(float)
            truth_dx, truth_dy = -image_dx, -image_dy
            sigma_px = 0.02 * 10.0 / pixel_a
            expected_dx = truth_dx + rng.normal(0, sigma_px)
            expected_dy = truth_dy + rng.normal(0, sigma_px)
            result = register_pair_stage_constrained(
                reference,
                moving,
                expected_dx,
                expected_dy,
                stage_sigma_px=sigma_px,
            )
            rows.append(
                {
                    "case": case,
                    "trial": trial,
                    "pixel_A": pixel_a,
                    "truth_dx": truth_dx,
                    "truth_dy": truth_dy,
                    "expected_dx": expected_dx,
                    "expected_dy": expected_dy,
                    "estimated_dx": result.dx,
                    "estimated_dy": result.dy,
                    "stage_error_px": float(np.hypot(expected_dx - truth_dx, expected_dy - truth_dy)),
                    "refined_error_px": float(np.hypot(result.dx - truth_dx, result.dy - truth_dy)),
                    "score_gain": result.score - result.stage_only_score,
                    "confidence_gap": result.confidence_gap,
                    "overlap_fraction": result.overlap_fraction,
                }
            )
    return pd.DataFrame(rows)


def development_checks() -> pd.DataFrame:
    selected = {"case-003", "case-004", "case-013", "case-020", "case-031", "case-055"}
    cases = {
        row["case"]: row
        for row in csv.DictReader((DATA / "cases.csv").open(encoding="utf-8"))
        if row["case"] in selected
    }
    labels = {
        row["case"]: row["origin"]
        for row in csv.DictReader((DATA / "dev_labels.csv").open(encoding="utf-8"))
    }
    rows = []
    for case_id in sorted(selected):
        case = cases[case_id]
        loaded = np.load(DATA / case["file"])
        frames = loaded["frames"]
        stage_px = loaded["stage_nm"] * 10.0 / float(case["pixel_A"])
        expected = stage_px - stage_px[0]
        sigma_px = 0.02 * 10.0 / float(case["pixel_A"])
        for frame in range(1, len(frames)):
            result = register_pair_stage_constrained(
                frames[0], frames[frame], expected[frame, 0], expected[frame, 1], sigma_px
            )
            rows.append(
                {
                    "case": case_id,
                    "origin": labels[case_id],
                    "frame": frame + 1,
                    "stage_only_ncc": result.stage_only_score,
                    "refined_objective": result.score,
                    "score_gain": result.score - result.stage_only_score,
                    "residual_shift_px": float(np.hypot(result.residual_dx, result.residual_dy)),
                    "confidence_gap": result.confidence_gap,
                    "overlap_fraction": result.overlap_fraction,
                }
            )
    return pd.DataFrame(rows)


def make_figure(synthetic: pd.DataFrame, development: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), constrained_layout=True)
    ax = axes[0]
    ax.scatter(synthetic.stage_error_px, synthetic.refined_error_px, color="#264653", alpha=0.75, s=28)
    limit = max(synthetic.stage_error_px.max(), synthetic.refined_error_px.max()) * 1.05
    ax.plot([0, limit], [0, limit], color="#777777", lw=1.2)
    ax.set(
        xlabel="Stage-prior error (px)",
        ylabel="Refined registration error (px)",
        title="Controlled subpixel displacements",
        xlim=(0, limit),
        ylim=(0, limit),
    )

    ax = axes[1]
    positions = np.arange(3)
    data = [
        synthetic.loc[synthetic.case == case, "refined_error_px"].values
        for case in ["case-004", "case-001", "case-003"]
    ]
    ax.boxplot(data, positions=positions, widths=0.55, patch_artist=True,
               boxprops={"facecolor": "#A8DADC", "edgecolor": "#264653"},
               medianprops={"color": "#264653", "linewidth": 1.5})
    ax.set_xticks(positions, ["Si lattice", "Apoferritin", "Graphene"])
    ax.set(ylabel="Absolute shift error (px)", title="Texture and lattice stress test")

    ax = axes[2]
    for origin in ("sample", "instrument", "beam"):
        subset = development[development.origin == origin]
        ax.scatter(
            subset.residual_shift_px,
            subset.score_gain,
            label=origin,
            color=COLORS[origin],
            s=35,
            alpha=0.85,
        )
    ax.axhline(0, color="#777777", lw=1.0)
    ax.set(
        xlabel="Correction beyond stage log (px)",
        ylabel="Overlap-correlation gain",
        title="Representative development frames",
    )
    ax.legend(frameon=False)
    save_all(fig, "registration_validation")
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261216)
    synthetic = synthetic_trials(rng)
    development = development_checks()
    synthetic.to_csv(RESULTS / "registration_synthetic_trials.csv", index=False)
    development.to_csv(RESULTS / "registration_development_checks.csv", index=False)
    summary = {
        "n_synthetic_trials": int(len(synthetic)),
        "stage_prior_rmse_px": float(np.sqrt(np.mean(synthetic.stage_error_px**2))),
        "refined_rmse_px": float(np.sqrt(np.mean(synthetic.refined_error_px**2))),
        "stage_prior_median_error_px": float(synthetic.stage_error_px.median()),
        "refined_median_error_px": float(synthetic.refined_error_px.median()),
        "fraction_refined_better": float((synthetic.refined_error_px < synthetic.stage_error_px).mean()),
        "development_median_score_gain": float(development.score_gain.median()),
        "development_min_overlap_fraction": float(development.overlap_fraction.min()),
    }
    (RESULTS / "registration_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_figure(synthetic, development)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
