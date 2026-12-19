"""Validate detector-coordinate persistence and produce diagnostic figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from .detector import analyze_detector_persistence, column_z
from .registration import register_series


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "official" / "challenges" / "05-sample-instrument-beam" / "data"
RESULTS = ROOT / "results" / "phase2"
FIGURES = ROOT / "figures" / "phase2" / "detector"
FALSE_POSITIVE_CASES = {"case-004", "case-009", "case-060"}
TRUE_DEFECT_CASES = {"case-017", "case-020", "case-021", "case-045", "case-048", "case-067", "case-073"}


def save_all(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", dpi=300 if suffix == "png" else None, bbox_inches="tight")


def baseline_hot_mask(frames: np.ndarray) -> np.ndarray:
    local = median_filter(frames.astype(float), size=(1, 5, 5), mode="reflect")
    return np.any(frames > 3.5 * np.maximum(local, 1e-12), axis=0)


def analyze_cases() -> tuple[pd.DataFrame, dict[str, tuple]]:
    wanted = FALSE_POSITIVE_CASES | TRUE_DEFECT_CASES
    cases = {
        row["case"]: row
        for row in csv.DictReader((DATA / "cases.csv").open(encoding="utf-8"))
        if row["case"] in wanted
    }
    labels = {
        row["case"]: row["origin"]
        for row in csv.DictReader((DATA / "dev_labels.csv").open(encoding="utf-8"))
    }
    rows = []
    objects = {}
    for case_id in sorted(wanted):
        case = cases[case_id]
        loaded = np.load(DATA / case["file"])
        registered = register_series(loaded["frames"], loaded["stage_nm"], float(case["pixel_A"]))
        detector = analyze_detector_persistence(registered)
        baseline_mask = baseline_hot_mask(loaded["frames"])
        rows.append(
            {
                "case": case_id,
                "origin": labels[case_id],
                "audit_group": "baseline false positive" if case_id in FALSE_POSITIVE_CASES else "instrument flagged by public detector rule",
                "baseline_hot_count": int(baseline_mask.sum()),
                "persistent_hot_count_detector": detector.hot_count_detector,
                "persistent_hot_count_specimen": detector.hot_count_specimen,
                "hot_score_detector": detector.hot_score_detector,
                "hot_score_specimen": detector.hot_score_specimen,
                "hot_excess_log": detector.hot_excess_log,
                "persistent_column_count_detector": detector.column_count_detector,
                "persistent_column_count_specimen": detector.column_count_specimen,
                "column_score_detector": detector.column_score_detector,
                "column_score_specimen": detector.column_score_specimen,
                "motion_weight": detector.motion_weight,
            }
        )
        objects[case_id] = (case, loaded, registered, detector, baseline_mask)
    return pd.DataFrame(rows), objects


def case_figure(case_id: str, payload: tuple) -> None:
    case, loaded, registered, detector, baseline_mask = payload
    frames = loaded["frames"].astype(float)
    lo, hi = np.percentile(frames[0], [0.5, 99.5])
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), constrained_layout=True)
    axes[0, 0].imshow(frames[0], cmap="gray", vmin=lo, vmax=hi)
    yy, xx = np.where(baseline_mask)
    axes[0, 0].scatter(xx, yy, s=22, facecolors="none", edgecolors="#E76F51", linewidths=0.8)
    axes[0, 0].set_title(f"Official candidates: {baseline_mask.sum()}")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(detector.hot_persistence_detector, cmap="magma", vmin=0, vmax=1)
    yy, xx = np.where(detector.persistent_hot_mask_detector)
    axes[0, 1].scatter(xx, yy, s=26, facecolors="none", edgecolors="#2A9D8F", linewidths=1.0)
    axes[0, 1].set_title(f"Detector persistence: {detector.hot_count_detector}")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(detector.hot_persistence_specimen, cmap="magma", vmin=0, vmax=1)
    yy, xx = np.where(detector.persistent_hot_mask_specimen)
    axes[0, 2].scatter(xx, yy, s=26, facecolors="none", edgecolors="#457B9D", linewidths=1.0)
    axes[0, 2].set_title(f"Specimen persistence: {detector.hot_count_specimen}")
    axes[0, 2].axis("off")

    det_col = column_z(registered.stabilized)
    spec_col = column_z(registered.aligned_stabilized)
    for frame in range(len(frames)):
        axes[1, 0].plot(det_col[frame], color="#E76F51", alpha=0.35, lw=1.0)
        axes[1, 1].plot(spec_col[frame], color="#457B9D", alpha=0.35, lw=1.0)
    axes[1, 0].plot(np.median(np.abs(det_col), axis=0), color="#9C2F1C", lw=1.8)
    axes[1, 1].plot(np.median(np.abs(spec_col), axis=0), color="#1D4E70", lw=1.8)
    axes[1, 0].set(title="Detector-coordinate column scores", xlabel="Detector column", ylabel="Robust |z|")
    axes[1, 1].set(title="Specimen-aligned column scores", xlabel="Aligned column", ylabel="Robust |z|")

    axes[1, 2].bar(
        ["Official\nhot count", "Persistent\ndetector", "Persistent\nspecimen"],
        [baseline_mask.sum(), detector.hot_count_detector, detector.hot_count_specimen],
        color=["#E76F51", "#2A9D8F", "#457B9D"],
    )
    axes[1, 2].set_title("Candidate-count comparison")
    fig.suptitle(f"{case_id}: {case['specimen']} | persistence audit", fontsize=14)
    save_all(fig, f"{case_id}_detector_persistence")
    plt.close(fig)


def summary_figure(table: pd.DataFrame) -> None:
    table = table.sort_values(["audit_group", "case"], ascending=[False, True]).reset_index(drop=True)
    order = table.case.tolist()
    x = np.arange(len(order))
    width = 0.27
    fig, ax = plt.subplots(figsize=(11.5, 4.8), constrained_layout=True)
    ax.bar(x - width, table.baseline_hot_count, width, label="Official candidates", color="#E76F51")
    ax.bar(x, table.persistent_hot_count_detector, width, label="Detector-persistent", color="#2A9D8F")
    ax.bar(x + width, table.persistent_hot_count_specimen, width, label="Specimen-persistent", color="#457B9D")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(x, [c.replace("case-", "") for c in order])
    ax.set(xlabel="Development case", ylabel="Candidate pixels (symlog)", title="Noise-aware persistence rejects transient lattice/Poisson peaks")
    ax.legend(frameon=False, ncol=3)
    for boundary in [i + 0.5 for i in range(len(order) - 1) if table.audit_group.iloc[i] != table.audit_group.iloc[i + 1]]:
        ax.axvline(boundary, color="#777777", lw=1.0)
    save_all(fig, "detector_persistence_summary")
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    table, objects = analyze_cases()
    table.to_csv(RESULTS / "detector_persistence_audit.csv", index=False)
    for case_id in sorted(FALSE_POSITIVE_CASES | {"case-017", "case-048", "case-073"}):
        case_figure(case_id, objects[case_id])
    summary_figure(table)
    false_positive = table[table.case.isin(FALSE_POSITIVE_CASES)]
    true_defects = table[table.case.isin(TRUE_DEFECT_CASES)]
    summary = {
        "false_positive_cases": sorted(FALSE_POSITIVE_CASES),
        "official_candidate_total_false_positive_cases": int(false_positive.baseline_hot_count.sum()),
        "persistent_detector_hot_total_false_positive_cases": int(false_positive.persistent_hot_count_detector.sum()),
        "true_instrument_cases_with_persistent_hot_or_column": int(
            ((true_defects.persistent_hot_count_detector > 0) | (true_defects.persistent_column_count_detector > 0)).sum()
        ),
        "true_instrument_defect_cases_audited": int(len(true_defects)),
    }
    (RESULTS / "detector_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
