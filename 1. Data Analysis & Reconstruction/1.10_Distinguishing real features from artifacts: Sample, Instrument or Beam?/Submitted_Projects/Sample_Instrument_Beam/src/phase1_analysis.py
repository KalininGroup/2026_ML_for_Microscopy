"""Phase 1 audit for Challenge 5: sample, instrument, or beam.

This script reads the official repository without modifying it. It writes tabular
results to results/ and figures to figures/.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.ndimage import median_filter
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parents[1]
CHALLENGE = ROOT / "official" / "challenges" / "05-sample-instrument-beam"
DATA = CHALLENGE / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CASE_FIGURES = FIGURES / "dev_cases"

sys.path.insert(0, str(CHALLENGE))
import baseline  # noqa: E402  (the official, unmodified implementation)


ORIGINS = ["sample", "instrument", "beam"]
CONTESTED = {"gr", "bio"}


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.ravel() - float(a.mean())
    b0 = b.ravel() - float(b.mean())
    den = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return float(np.dot(a0, b0) / den) if den else 0.0


def safe_spearman(values: np.ndarray) -> float:
    if np.ptp(values) == 0:
        return 0.0
    return float(spearmanr(np.arange(len(values)), values).statistic)


def normalized_slope(values: np.ndarray) -> float:
    scale = max(float(np.mean(np.abs(values))), 1e-12)
    return float(np.polyfit(np.arange(len(values)), values, 1)[0] / scale)


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Integer phase-correlation displacement from a to b, in x/y pixels."""
    fa = np.fft.fft2(a - a.mean())
    fb = np.fft.fft2(b - b.mean())
    cross = fb * np.conj(fa)
    corr = np.fft.ifft2(cross / (np.abs(cross) + 1e-12)).real
    y, x = np.unravel_index(np.argmax(corr), corr.shape)
    h, w = a.shape
    x = x if x <= w // 2 else x - w
    y = y if y <= h // 2 else y - h
    return float(x), float(y)


def spectral_summary(frame: np.ndarray) -> tuple[float, float, float, float, float]:
    """Low/mid/high power fractions, spectral centroid, and anisotropy."""
    h, w = frame.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2((frame - frame.mean()) * window))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    rr = np.hypot(xx, yy)
    valid = rr > 0.02
    power = spectrum[valid]
    radii = rr[valid]
    total = float(power.sum()) + 1e-12
    low = float(power[radii < 0.10].sum() / total)
    mid = float(power[(radii >= 0.10) & (radii < 0.25)].sum() / total)
    high = float(power[radii >= 0.25].sum() / total)
    centroid = float((power * radii).sum() / total)
    x2 = float((spectrum * xx**2).sum() / (spectrum.sum() + 1e-12))
    y2 = float((spectrum * yy**2).sum() / (spectrum.sum() + 1e-12))
    xy = float((spectrum * xx * yy).sum() / (spectrum.sum() + 1e-12))
    eig = np.linalg.eigvalsh(np.array([[x2, xy], [xy, y2]]))
    anisotropy = float((eig[1] - eig[0]) / (eig.sum() + 1e-12))
    return low, mid, high, centroid, anisotropy


def rule_details(x: dict) -> tuple[float, float, str]:
    if x["hot"] >= baseline.HOT_PIXELS:
        return np.nan, np.nan, "hot pixels"
    if x["column"] >= baseline.COLUMN:
        return np.nan, np.nan, "column defect"
    if x["drift"] >= baseline.DRIFT_PX:
        return np.nan, np.nan, "unlogged drift"
    m = np.r_[1.0, np.asarray(x["match"]) / max(np.median(x["step"]), 0.05)]
    drops = -np.diff(np.minimum.accumulate(m))
    total = float(drops.sum())
    largest = float(drops.max()) if len(drops) else 0.0
    if total < baseline.FLAT:
        return total, largest, "flat after registration"
    if largest > baseline.JUMP * total:
        return total, largest, "single correlation jump"
    return total, largest, "progressive correlation loss"


def extract_case(case: dict, label: str | None) -> dict:
    loaded = np.load(DATA / case["file"])
    frames = loaded["frames"].astype(np.float64)
    stage = loaded["stage_nm"].astype(np.float64)
    pixel_a = float(case["pixel_A"])
    official = baseline.features(frames, stage, pixel_a)
    prediction = baseline.classify(official)
    total_drop, largest_drop, reason = rule_details(official)

    normalized = frames / frames.mean(axis=(1, 2), keepdims=True)
    stage_px = stage * 10.0 / pixel_a
    registered = np.stack(
        [baseline.fshift(frame, *(pos - stage_px[0])) for frame, pos in zip(normalized, stage_px)]
    )
    crop = min(int(np.ceil(np.abs(stage_px - stage_px[0]).max())) + 2, 40)
    if crop and registered.shape[1] > 2 * crop and registered.shape[2] > 2 * crop:
        registered = registered[:, crop:-crop, crop:-crop]

    raw_corr = np.array([correlation(normalized[0], frame) for frame in normalized[1:]])
    reg_corr = np.array([correlation(registered[0], frame) for frame in registered[1:]])
    reg_rms = np.sqrt(np.mean((registered[1:] - registered[0]) ** 2, axis=(1, 2)))
    adjacent_rms = np.sqrt(np.mean(np.diff(registered, axis=0) ** 2, axis=(1, 2)))

    means = frames.mean(axis=(1, 2))
    stds = frames.std(axis=(1, 2))
    contrasts = stds / np.maximum(means, 1e-12)
    q01 = np.quantile(frames, 0.01, axis=(1, 2))
    q99 = np.quantile(frames, 0.99, axis=(1, 2))

    spectra = np.asarray([spectral_summary(frame) for frame in normalized])
    low, mid, high, centroid, anisotropy = spectra.T

    observed = np.asarray([phase_shift(normalized[0], frame) for frame in normalized])
    expected = stage_px - stage_px[0]
    phase_residual_a = (observed - expected) * pixel_a

    local = np.stack([median_filter(frame, 5) for frame in frames])
    poisson_z = (frames - local) / np.sqrt(np.maximum(local, 1.0))
    persistent_hot = int(np.sum(np.sum(poisson_z > 7.0, axis=0) >= 3))
    column_profile = normalized.mean(axis=1)
    persistent_column_cv = float(np.max(np.std(column_profile, axis=0)))

    dose_per_frame = float(case["dose_e_per_A2_per_s"]) * float(case["frame_interval_s"])
    stage_step = np.linalg.norm(np.diff(stage, axis=0), axis=1)
    row = {
        "case": case["case"],
        "split": case["split"],
        "origin": label or "",
        "specimen": case["specimen"],
        "kV": int(case["kV"]),
        "pixel_A": pixel_a,
        "dose_e_per_A2_per_s": float(case["dose_e_per_A2_per_s"]),
        "dose_per_frame_e_per_A2": dose_per_frame,
        "counts_per_px_metadata": int(case["counts_per_px"]),
        "n_frames": int(frames.shape[0]),
        "height": int(frames.shape[1]),
        "width": int(frames.shape[2]),
        "dtype": str(loaded["frames"].dtype),
        "stage_shape": "x".join(str(x) for x in stage.shape),
        "stage_path_nm": float(stage_step.sum()),
        "stage_max_displacement_nm": float(np.linalg.norm(stage - stage[0], axis=1).max()),
        "baseline_prediction": prediction,
        "baseline_correct": bool(prediction == label) if label else "",
        "baseline_reason": reason,
        "baseline_drift_px": official["drift"],
        "baseline_hot_pixels": official["hot"],
        "baseline_column_score": official["column"],
        "baseline_total_drop": total_drop,
        "baseline_largest_drop": largest_drop,
        "mean_counts_start": float(means[0]),
        "mean_counts_end": float(means[-1]),
        "mean_counts_normalized_slope": normalized_slope(means),
        "mean_counts_time_spearman": safe_spearman(means),
        "contrast_start": float(contrasts[0]),
        "contrast_end": float(contrasts[-1]),
        "contrast_normalized_slope": normalized_slope(contrasts),
        "dynamic_range_slope": normalized_slope(q99 - q01),
        "raw_corr_end": float(raw_corr[-1]),
        "registered_corr_end": float(reg_corr[-1]),
        "stage_alignment_gain": float(np.mean(reg_corr - raw_corr)),
        "registered_rms_end": float(reg_rms[-1]),
        "registered_rms_time_spearman": safe_spearman(reg_rms),
        "adjacent_rms_mean": float(adjacent_rms.mean()),
        "adjacent_rms_cv": float(adjacent_rms.std() / (adjacent_rms.mean() + 1e-12)),
        "phase_residual_max_A": float(np.linalg.norm(phase_residual_a, axis=1).max()),
        "fft_low_fraction_start": float(low[0]),
        "fft_low_fraction_end": float(low[-1]),
        "fft_high_fraction_start": float(high[0]),
        "fft_high_fraction_end": float(high[-1]),
        "fft_high_normalized_slope": normalized_slope(high),
        "fft_high_time_spearman": safe_spearman(high),
        "fft_centroid_slope": normalized_slope(centroid),
        "fft_anisotropy_max_change": float(np.max(np.abs(anisotropy - anisotropy[0]))),
        "persistent_hot_pixels": persistent_hot,
        "persistent_column_cv": persistent_column_cv,
    }
    return row


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    return float(100 * f1_score(y_true, y_pred, labels=ORIGINS, average="macro", zero_division=0))


def plot_case(case: dict, label: str) -> None:
    loaded = np.load(DATA / case["file"])
    frames = loaded["frames"].astype(float)
    stage = loaded["stage_nm"].astype(float)
    pred = baseline.classify(baseline.features(frames, stage, float(case["pixel_A"])))
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
    lo, hi = np.percentile(frames, [0.5, 99.5])
    for ax, index in zip(axes[0], [0, 2, 4]):
        ax.imshow(frames[index], cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(f"Frame {index + 1}, t={index * float(case['frame_interval_s']):g} s")
        ax.axis("off")

    ax = axes[1, 0]
    ax.plot(stage[:, 0], stage[:, 1], "o-", color="#2a6fbb")
    for i, (x, y) in enumerate(stage):
        ax.annotate(str(i + 1), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Stage x (nm)", ylabel="Stage y (nm)", title="Logged stage trajectory")
    ax.set_aspect("equal", adjustable="datalim")

    ax = axes[1, 1]
    bins = np.linspace(lo, hi, 80)
    for i in [0, 2, 4]:
        ax.hist(frames[i].ravel(), bins=bins, histtype="step", density=True, label=f"F{i + 1}")
    ax.set(xlabel="Counts / pixel", ylabel="Density", title="Intensity distributions")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 2]
    for i, color in [(0, "#2a6fbb"), (4, "#d1495b")]:
        power = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(frames[i] - frames[i].mean()))))
        ax.contour(power, levels=8, colors=color, linewidths=0.7, alpha=0.75)
    ax.set_title("FFT contours: F1 blue, F5 red")
    ax.axis("off")
    fig.suptitle(
        f"{case['case']} | {case['specimen']} | truth={label} | baseline={pred}",
        fontsize=14,
    )
    fig.savefig(CASE_FIGURES / f"{case['case']}.png", dpi=150)
    plt.close(fig)


def plot_representatives(cases_by_id: dict[str, dict], dev: pd.DataFrame) -> None:
    selected = []
    for origin in ORIGINS:
        subset = dev[(dev.origin == origin) & (dev.baseline_correct == True)]  # noqa: E712
        if subset.empty:
            subset = dev[dev.origin == origin]
        target = subset.stage_max_displacement_nm.median()
        selected.append(subset.iloc[(subset.stage_max_displacement_nm - target).abs().argmin()])

    fig, axes = plt.subplots(3, 5, figsize=(15, 9), constrained_layout=True)
    for row_index, row in enumerate(selected):
        case = cases_by_id[row["case"]]
        frames = np.load(DATA / case["file"])["frames"].astype(float)
        lo, hi = np.percentile(frames, [0.5, 99.5])
        for frame_index, ax in enumerate(axes[row_index]):
            ax.imshow(frames[frame_index], cmap="gray", vmin=lo, vmax=hi)
            ax.axis("off")
            if row_index == 0:
                ax.set_title(f"Frame {frame_index + 1}")
        axes[row_index, 0].text(
            -0.04,
            0.5,
            f"{row['origin']}\n{row['case']} ({row['specimen']})",
            transform=axes[row_index, 0].transAxes,
            ha="right",
            va="center",
            rotation=90,
            fontsize=11,
        )
    fig.suptitle("Representative labeled sequences (per-series contrast scaling)", fontsize=15)
    fig.savefig(FIGURES / "representative_labeled_sequences.png", dpi=180)
    plt.close(fig)


def plot_overview(all_features: pd.DataFrame, dev: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    sns.countplot(data=all_features, x="specimen", hue="split", ax=axes[0, 0])
    axes[0, 0].set_title("Cases by specimen and split")
    sns.countplot(data=dev, x="origin", hue="specimen", ax=axes[0, 1])
    axes[0, 1].set_title("Development labels by specimen")
    sns.boxplot(data=all_features, x="split", y="stage_max_displacement_nm", ax=axes[1, 0])
    axes[1, 0].set_title("Logged stage displacement")
    sns.scatterplot(
        data=all_features,
        x="dose_e_per_A2_per_s",
        y="counts_per_px_metadata",
        hue="specimen",
        style="split",
        ax=axes[1, 1],
    )
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_title("Acquisition conditions")
    fig.savefig(FIGURES / "dataset_overview.png", dpi=180)
    plt.close(fig)


def plot_baseline(dev: pd.DataFrame, matrix: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=ORIGINS,
        yticklabels=ORIGINS,
        cbar=False,
        ax=axes[0],
    )
    axes[0].set(xlabel="Predicted", ylabel="True", title="Official baseline on 30 development cases")
    plot_data = dev.copy()
    plot_data["outcome"] = np.where(plot_data.baseline_correct, "correct", "error")
    plot_data["drop_concentration"] = (
        plot_data.baseline_largest_drop / plot_data.baseline_total_drop
    )
    sns.scatterplot(
        data=plot_data,
        x="baseline_total_drop",
        y="drop_concentration",
        hue="origin",
        style="outcome",
        s=90,
        ax=axes[1],
    )
    axes[1].axhline(baseline.JUMP, color="black", ls="--", lw=1, label="jump threshold")
    axes[1].axvline(baseline.FLAT, color="gray", ls=":", lw=1, label="flat threshold")
    axes[1].set(
        ylabel="Largest drop / total drop",
        title="Correlation-loss rule space (non-defect cases)",
    )
    fig.savefig(FIGURES / "baseline_performance_and_failures.png", dpi=180)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    CASE_FIGURES.mkdir(exist_ok=True)
    cases = list(csv.DictReader((DATA / "cases.csv").open(newline="", encoding="utf-8")))
    labels = {
        row["case"]: row["origin"]
        for row in csv.DictReader((DATA / "dev_labels.csv").open(newline="", encoding="utf-8"))
    }
    cases_by_id = {row["case"]: row for row in cases}

    rows = [extract_case(case, labels.get(case["case"])) for case in cases]
    features = pd.DataFrame(rows).sort_values("case")
    features.to_csv(RESULTS / "physics_features_all_cases.csv", index=False)
    inventory_columns = [
        "case",
        "split",
        "origin",
        "specimen",
        "kV",
        "pixel_A",
        "dose_e_per_A2_per_s",
        "counts_per_px_metadata",
        "n_frames",
        "height",
        "width",
        "dtype",
        "stage_shape",
        "stage_path_nm",
        "stage_max_displacement_nm",
    ]
    features[inventory_columns].to_csv(RESULTS / "dataset_inventory.csv", index=False)

    dev = features[features.split == "dev"].copy()
    dev.to_csv(RESULTS / "baseline_dev_case_audit.csv", index=False)
    summary_features = [
        "stage_alignment_gain",
        "mean_counts_normalized_slope",
        "contrast_normalized_slope",
        "registered_corr_end",
        "registered_rms_time_spearman",
        "fft_high_normalized_slope",
        "fft_high_time_spearman",
        "fft_anisotropy_max_change",
        "persistent_hot_pixels",
        "phase_residual_max_A",
    ]
    dev.groupby("origin")[summary_features].agg(["median", "mean", "std"]).to_csv(
        RESULTS / "physics_feature_class_summary.csv"
    )
    y_true = dev.origin.tolist()
    y_pred = dev.baseline_prediction.tolist()
    matrix = confusion_matrix(y_true, y_pred, labels=ORIGINS)
    pd.DataFrame(matrix, index=ORIGINS, columns=ORIGINS).to_csv(RESULTS / "baseline_dev_confusion.csv")
    contested = dev[dev.specimen.isin(CONTESTED)]
    metrics = {
        "n_dev": len(dev),
        "class_counts": dict(Counter(y_true)),
        "accuracy_percent": round(100 * accuracy_score(y_true, y_pred), 2),
        "macro_f1_percent": round(macro_f1(y_true, y_pred), 2),
        "per_class_f1_percent": {
            origin: round(100 * score, 2)
            for origin, score in zip(
                ORIGINS,
                f1_score(y_true, y_pred, labels=ORIGINS, average=None, zero_division=0),
            )
        },
        "contested_n": len(contested),
        "contested_macro_f1_percent": round(
            macro_f1(contested.origin.tolist(), contested.baseline_prediction.tolist()), 2
        ),
        "development_final_like_score": round(
            (
                macro_f1(y_true, y_pred)
                + macro_f1(contested.origin.tolist(), contested.baseline_prediction.tolist())
            )
            / 2,
            2,
        ),
        "confusion_true_rows_predicted_columns": {
            true: {pred: int(matrix[i, j]) for j, pred in enumerate(ORIGINS)}
            for i, true in enumerate(ORIGINS)
        },
        "errors": dev.loc[
            dev.baseline_correct != True,  # noqa: E712
            ["case", "specimen", "origin", "baseline_prediction", "baseline_reason"],
        ].to_dict(orient="records"),
    }
    (RESULTS / "baseline_dev_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    for case in cases:
        if case["case"] in labels:
            plot_case(case, labels[case["case"]])
    plot_representatives(cases_by_id, dev)
    plot_overview(features, dev)
    plot_baseline(dev, matrix)

    manifest = {
        "official_repository_commit": __import__("subprocess").check_output(
            ["git", "-C", str(ROOT / "official"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "cases": len(features),
        "dev_cases": len(dev),
        "test_cases": int((features.split == "test").sum()),
        "generated_dev_case_figures": len(list(CASE_FIGURES.glob("case-*.png"))),
        "official_repository_modified": bool(
            __import__("subprocess").check_output(
                ["git", "-C", str(ROOT / "official"), "status", "--porcelain"], text=True
            ).strip()
        ),
    }
    (RESULTS / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"metrics": metrics, "manifest": manifest}, indent=2))


if __name__ == "__main__":
    main()
