"""Non-interactive runner for single-channel Phase 3B.1 baseline experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import yaml
from skimage.segmentation import find_boundaries

from src.data_loader import build_dataset_inventory
from src.visualization import display_limits, save_figure

from .evaluation import boundary_overlap, candidate_region_statistics, mask_iou
from .threshold_methods import threshold_segmentation
from .topology_audit import topography_robustness_audit as intensity_robustness_audit
from .watershed_methods import marker_controlled_watershed


DEFAULT_CHANNEL = "Z Height"
SUPPORTED_CHANNELS = (DEFAULT_CHANNEL, "Aux4", "Aux5")


def load_config(path: Path | str) -> dict[str, Any]:
    """Read a YAML experiment configuration without applying implicit defaults."""
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {"dataset_root", "output_directory", "expected_shape", "threshold_grid", "watershed_grid", "selected_config_ids"}
    missing = required.difference(config or {})
    if missing:
        raise ValueError(f"Configuration missing required keys: {sorted(missing)}")
    return config


def discover_channel_inputs(
    project_root: Path,
    config: dict[str, Any],
    *,
    channel: str = DEFAULT_CHANNEL,
    material: str | None = None,
    position: str | None = None,
) -> pd.DataFrame:
    """Return exactly one source TIFF per requested material and position."""
    dataset_root = (project_root / config["dataset_root"]).resolve()
    inventory = build_dataset_inventory(dataset_root)
    expected_shape = tuple(config["expected_shape"])
    rows = inventory.loc[
        (inventory["channel"] == channel)
        & (inventory["material"].isin(config["materials"]))
        & (inventory["position"].isin(config["positions"]))
    ].copy()
    if material is not None:
        rows = rows.loc[rows["material"] == material].copy()
    if position is not None:
        rows = rows.loc[rows["position"] == position].copy()
    if rows["error"].notna().any():
        raise ValueError(f"One or more requested {channel} inputs are unreadable")
    expected_count = (1 if material is not None else len(config["materials"])) * (1 if position is not None else len(config["positions"]))
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} requested {channel} inputs, found {len(rows)}")
    if rows.duplicated(["material", "position"]).any():
        raise ValueError(f"More than one {channel} input exists for a material-position")
    if not rows["shape"].map(lambda value: tuple(value) == expected_shape).all():
        raise ValueError(f"Not all {channel} inputs have expected shape {expected_shape}")
    rows["input_kind"] = config["input_kind"] if channel == DEFAULT_CHANNEL else "original_source_tiff"
    rows["source_relative_to_repository"] = rows["path"].map(lambda value: str(Path(value).resolve().relative_to(project_root.parent.parent)))
    return rows.sort_values(["material", "position"], kind="stable").reset_index(drop=True)


discover_z_height_inputs = discover_channel_inputs


def _safe_name(*parts: str) -> str:
    return "_".join("".join(character if character.isalnum() else "_" for character in part).strip("_") for part in parts)


def _write_manifest(inputs: pd.DataFrame, output_path: Path, config: dict[str, Any]) -> None:
    records = []
    for row in inputs.to_dict("records"):
        records.append({
            "material": row["material"], "position": row["position"], "channel": row["channel"],
            "filename": row["filename"], "source_path": row["path"],
            "source_relative_to_repository": row["source_relative_to_repository"],
            "input_kind": row["input_kind"], "shape": list(row["shape"]), "dtype": row["dtype"],
            "minimum": row["minimum"], "maximum": row["maximum"], "mean": row["mean"],
            "preprocessing_source": (
                "source filename identifies flattened topography; no Phase 3B transformation before baseline methods"
                if row["channel"] == DEFAULT_CHANNEL else "original source TIFF; no Phase 3B transformation before baseline methods"
            ),
            "phase2_derived": False,
        })
    output_path.write_text(json.dumps({"inputs": records, "config": config}, indent=2), encoding="utf-8")


def _plot_selected_comparison(image: np.ndarray, labels_by_method: dict[str, np.ndarray], title: str, output_path: Path, percentiles: tuple[float, float], channel: str) -> None:
    figure, axes = plt.subplots(2, 4, figsize=(15, 7.4), constrained_layout=True)
    low, high = display_limits(image, percentiles)
    axes[0, 0].imshow(image, cmap="gray", vmin=low, vmax=high)
    axes[0, 0].set_title(f"{channel} input\n(display p1–p99)")
    for index, (method, labels) in enumerate(labels_by_method.items(), start=1):
        axes[0, index].imshow(labels, cmap="nipy_spectral", interpolation="nearest")
        axes[0, index].set_title(f"{method} candidate labels")
        axes[1, index - 1].imshow(image, cmap="gray", vmin=low, vmax=high)
        axes[1, index - 1].contour(find_boundaries(labels, mode="outer"), levels=[0.5], colors=["cyan"], linewidths=0.55)
        axes[1, index - 1].set_title(f"{method} overlay")
    axes[1, 3].imshow(image, cmap="gray", vmin=low, vmax=high)
    colors = {"otsu": "#f94144", "adaptive": "#f9c74f", "watershed": "#43aa8b"}
    for method, labels in labels_by_method.items():
        axes[1, 3].contour(find_boundaries(labels, mode="outer"), levels=[0.5], colors=[colors[method]], linewidths=0.5)
    axes[1, 3].set_title("candidate boundary comparison")
    for axis in axes.flat:
        axis.set(xticks=[], yticks=[])
    figure.suptitle(f"{title}: {channel}-only candidate morphology boundaries", y=1.02)
    save_figure(figure, output_path)
    plt.close(figure)


def _plot_individual_overlay(
    image: np.ndarray,
    labels: np.ndarray,
    *,
    title: str,
    output_path: Path,
    percentiles: tuple[float, float],
) -> None:
    """Save one readable candidate-boundary overlay without empty comparison axes."""
    figure, axis = plt.subplots(figsize=(5.5, 5.5), constrained_layout=True)
    low, high = display_limits(image, percentiles)
    axis.imshow(image, cmap="gray", vmin=low, vmax=high)
    axis.contour(find_boundaries(labels, mode="outer"), levels=[0.5], colors=["cyan"], linewidths=0.65)
    axis.set(title=title, xticks=[], yticks=[])
    save_figure(figure, output_path)
    plt.close(figure)


def _plot_material_panel(records: list[dict[str, Any]], output_path: Path, material: str, percentiles: tuple[float, float], channel: str) -> None:
    figure, axes = plt.subplots(len(records), 4, figsize=(12, 3.1 * len(records)), squeeze=False, constrained_layout=True)
    for row, record in enumerate(records):
        image, labels = record["image"], record["labels"]
        low, high = display_limits(image, percentiles)
        axes[row, 0].imshow(image, cmap="gray", vmin=low, vmax=high)
        axes[row, 0].set_ylabel(record["position"])
        for column, method in enumerate(("otsu", "adaptive", "watershed"), start=1):
            axes[row, column].imshow(labels[method], cmap="nipy_spectral", interpolation="nearest")
        for column, name in enumerate((channel, "Otsu", "Adaptive", "Watershed")):
            if row == 0:
                axes[row, column].set_title(name)
        for axis in axes[row]:
            axis.set(xticks=[], yticks=[])
    figure.suptitle(f"{material}: selected {channel} candidate-label baselines", y=1.01)
    save_figure(figure, output_path)
    plt.close(figure)


def _plot_summary_figures(metrics: pd.DataFrame, areas: pd.DataFrame, output_directory: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for config_id, subset in metrics.groupby("config_id", sort=True):
        axis.scatter([config_id] * len(subset), subset["region_count"], label=config_id, alpha=0.8)
    axis.set(title="Candidate region-count variation by configuration", xlabel="Configuration", ylabel="Candidate region count")
    axis.tick_params(axis="x", rotation=45)
    save_figure(figure, output_directory / "region_count_comparison.png")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for config_id, subset in areas.groupby("config_id", sort=True):
        if not subset.empty:
            axis.hist(subset["area_pixels"], bins=30, histtype="step", density=True, label=config_id, alpha=0.8)
    axis.set(title="Candidate-region area distributions (pixels only)", xlabel="Candidate region area (pixels)", ylabel="Density")
    axis.legend(fontsize=6, ncol=2)
    save_figure(figure, output_directory / "region_area_distributions.png")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for config_id, subset in metrics.groupby("config_id", sort=True):
        axes[0].scatter(subset["region_count"], subset["boundary_length_pixels"], label=config_id)
        axes[1].scatter(subset["region_count"], subset["very_small_region_count"], label=config_id)
    axes[0].set(title="Boundary-length sensitivity", xlabel="Candidate region count", ylabel="Boundary pixels")
    axes[1].set(title="Small-region sensitivity", xlabel="Candidate region count", ylabel="Very small regions")
    axes[1].legend(fontsize=6, ncol=2)
    save_figure(figure, output_directory / "parameter_sensitivity.png")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for config_id, subset in metrics.groupby("config_id", sort=True):
        axis.scatter([config_id] * len(subset), subset["boundary_length_pixels"], label=config_id, alpha=0.8)
    axis.set(title="Candidate boundary-length variation by configuration", xlabel="Configuration", ylabel="Boundary length (pixels)")
    axis.tick_params(axis="x", rotation=45)
    save_figure(figure, output_directory / "boundary_length_comparison.png")
    plt.close(figure)


def _plot_failure_cases(
    records: list[dict[str, Any]],
    selected_metrics: pd.DataFrame,
    output_path: Path,
    percentiles: tuple[float, float],
) -> None:
    """Show diagnostic failure examples selected by precomputed, explicit metrics."""
    lookup = {(item["material"], item["position"]): item for item in records}
    adaptive = selected_metrics.loc[selected_metrics["config_id"].str.startswith("adaptive")]
    watershed = selected_metrics.loc[selected_metrics["family"] == "watershed"]
    examples = [
        ("Highest selected adaptive candidate count", adaptive.loc[adaptive["region_count"].idxmax()], "adaptive"),
        ("Highest selected watershed border-region fraction", watershed.loc[watershed["border_region_fraction"].idxmax()], "watershed"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(10, 10), constrained_layout=True)
    for row, (reason, metric, method) in enumerate(examples):
        record = lookup[(metric["material"], metric["position"])]
        image, labels = record["image"], record["labels"][method]
        low, high = display_limits(image, percentiles)
        axes[row, 0].imshow(image, cmap="gray", vmin=low, vmax=high)
        input_name = "input" if record["channel"] == DEFAULT_CHANNEL else f"{record['channel']} input"
        axes[row, 0].set_title(f"{metric['material']} {metric['position']}: {input_name}")
        axes[row, 1].imshow(image, cmap="gray", vmin=low, vmax=high)
        axes[row, 1].contour(find_boundaries(labels, mode="outer"), levels=[0.5], colors=["cyan"], linewidths=0.6)
        axes[row, 1].set_title(f"{reason}\n{method}: {int(metric['region_count'])} candidate regions")
    for axis in axes.flat:
        axis.set(xticks=[], yticks=[])
    figure.suptitle("Diagnostic failure cases: candidate morphology only", y=1.01)
    save_figure(figure, output_path)
    plt.close(figure)


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    """Render a compact Markdown table without optional formatting dependencies."""
    def render(value: Any) -> str:
        return f"{value:.3f}" if isinstance(value, float) else str(value).replace("|", "\\|")
    return [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
        *("| " + " | ".join(render(row[column]) for column in columns) + " |" for _, row in frame.iterrows()),
    ]


def _write_report(
    project_root: Path,
    output_root: Path,
    inputs: pd.DataFrame,
    metrics: pd.DataFrame,
    agreements: pd.DataFrame,
    config: dict[str, Any],
) -> Path:
    selected = metrics.loc[metrics["selected_for_visualization"]].copy()
    selected_counts = selected.pivot(index=["material", "position"], columns="config_id", values="region_count").reset_index().rename(columns={
        config["selected_config_ids"]["otsu"]: "otsu_regions",
        config["selected_config_ids"]["adaptive"]: "adaptive_regions",
        config["selected_config_ids"]["watershed"]: "watershed_regions",
    })
    material_summary = selected.groupby(["material", "family"], as_index=False).agg(
        images=("filename", "count"), mean_candidate_regions=("region_count", "mean"),
        mean_boundary_pixels=("boundary_length_pixels", "mean"), mean_foreground_fraction=("foreground_fraction", "mean"),
        mean_border_region_fraction=("border_region_fraction", "mean"),
    )
    runtime_summary = metrics.groupby(["family", "config_id"], as_index=False).agg(
        outputs=("filename", "count"), mean_runtime_seconds=("runtime_seconds", "mean"), max_runtime_seconds=("runtime_seconds", "max"),
    )
    selected_otsu = selected.loc[selected["config_id"] == config["selected_config_ids"]["otsu"]]
    selected_adaptive = selected.loc[selected["config_id"] == config["selected_config_ids"]["adaptive"]]
    selected_watershed = selected.loc[selected["config_id"] == config["selected_config_ids"]["watershed"]]
    adaptive_failure = selected_adaptive.loc[selected_adaptive["region_count"].idxmax()]
    watershed_failure = selected_watershed.loc[selected_watershed["border_region_fraction"].idxmax()]
    lines = [
        "# Phase 3B.1 Z Height-only candidate segmentation baselines", "", "## Executive summary", "",
        f"All nine intended original flattened Z Height TIFFs were processed with eight predeclared configurations each ({len(metrics)} candidate-label outputs). These are diagnostic image-processing candidates, not verified physical grains, ferroelectric domains, or interphase boundaries.",
        "", "## Experiment objective and provenance", "",
        f"Inputs are the nine immutable `{config['input_kind']}` TIFFs recorded in `results/phase3b_baselines/manifests/input_provenance.json`. The Phase 2 derived files covered only HZO Position 2 and were not mixed into this uniform experiment.",
        "", "## Methodology and configurations", "",
        "The experiment used global Otsu, adaptive local thresholding, and marker-controlled gradient watershed. All morphology/marker settings are the explicit YAML grid in `configs/phase3b_baseline_config.yaml`; no per-image tuning occurred.",
        f"Threshold configurations: {', '.join(item['id'] for item in config['threshold_grid'])}.",
        f"Watershed configurations: {', '.join(item['id'] for item in config['watershed_grid'])}.",
        "The raw-topography audit reports excursion-component and local-maximum sensitivity because persistent-homology packages were unavailable. It is not a segmentation reference.",
        "", "## Experimental execution and results", "",
        f"All {len(inputs)} inputs had shape {tuple(config['expected_shape'])}. Candidate-region counts across all configurations range from {int(metrics.region_count.min())} to {int(metrics.region_count.max())}; this is sensitivity, not a true-grain count.",
        "", "### Per-image selected-configuration candidate counts", "",
        *_markdown_table(selected_counts, ["material", "position", "otsu_regions", "adaptive_regions", "watershed_regions"]),
        "", "### Material-wise selected-configuration diagnostics", "",
        *_markdown_table(material_summary, ["material", "family", "images", "mean_candidate_regions", "mean_boundary_pixels", "mean_foreground_fraction", "mean_border_region_fraction"]),
        "", "### Direct observations from the selected outputs", "",
        f"For the fixed selected configurations, Otsu produced {int(selected_otsu.region_count.min())}–{int(selected_otsu.region_count.max())} candidate regions per image, adaptive thresholding produced {int(selected_adaptive.region_count.min())}–{int(selected_adaptive.region_count.max())}, and watershed produced {int(selected_watershed.region_count.min())}–{int(selected_watershed.region_count.max())}. The higher adaptive counts are consistent with visual fragmentation of local-intensity structure; they are not evidence of greater physical fidelity.",
        f"The metric-selected adaptive diagnostic case is {adaptive_failure['material']} {adaptive_failure['position']} ({int(adaptive_failure['region_count'])} candidate regions). The metric-selected watershed border case is {watershed_failure['material']} {watershed_failure['position']} ({int(watershed_failure['region_count'])} candidate regions; border-region fraction {watershed_failure['border_region_fraction']:.3f}). Its overlay visibly includes candidate regions that touch the image edge, so edge behaviour remains a review item.",
        "Inspection of the comparison and material panels shows that all three methods follow many bright topographic features, but nearby bright structures are alternatively merged or split by method and parameter choice. The watershed output is less densely partitioned than adaptive in the selected failure case, yet still has dense candidate boundaries and must not be treated as a verified grain map.",
        "", "## Parameter sensitivity and cross-method agreement", "",
        "Detailed values are in `tables/segmentation_diagnostics.csv`, `tables/parameter_sensitivity_summary.csv`, and `tables/topography_robustness_audit.csv`. Selected-method candidate-mask IoU ranges from " + f"{agreements.mask_iou.min():.3f} to {agreements.mask_iou.max():.3f}; this is agreement between algorithms, not accuracy.",
        "", "### Runtime summary", "",
        *_markdown_table(runtime_summary, ["family", "config_id", "outputs", "mean_runtime_seconds", "max_runtime_seconds"]),
        "", "## Visual outputs and failure cases", "",
        "Nine selected-method panels are `figures/comparison_*.png`; material panels are `figures/material_*.png`. All candidate labels and boundary maps are in `masks/` and `boundaries/`; overlays are in `overlays/`.",
        "`figures/failure_case_panels.png` selects the highest selected adaptive candidate-count and highest selected watershed border-fraction examples by table values, not by subjective appearance. Summary plots are `region_count_comparison.png`, `region_area_distributions.png`, `boundary_length_comparison.png`, and `parameter_sensitivity.png`.",
        "", "## Scientific interpretation and limitations", "",
        "Adaptive thresholding can partition local contrast more densely than global Otsu; watershed labels are sensitive to smoothing and marker separation. Neither observation validates a boundary physically. No annotations, crystallographic reference, calibrated pixel size, registration, or non-Z-Height channel was used. Pixel quantities remain pixels or pixel-squared only, and three undocumented positions per material do not support statistical material or condition claims.",
        "", "## Recommended next step", "",
        "Review the parameter-sensitivity/failure panels and candidate overlays with Professor Yunseok Kim or the data provider. Obtain scan metadata plus an independent structural or expert boundary reference before selecting a candidate baseline or attempting any fusion, registration, or learning.",
        "", "## Unresolved questions for Professor Yunseok Kim", "",
        "- What are the scan size, pixel calibration, orientation, and flattening procedure for each Z Height TIFF?",
        "- Are correlated SEM/TEM/EBSD/4D-STEM maps or expert boundary annotations available for these fields of view?",
        "- Which visible morphology features correspond to verified grains versus terraces, defects, or other contrast?",
    ]
    report_path = project_root / "reports" / "phase3b_baseline_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_experiment(
    config_path: Path | str,
    *,
    channel: str = DEFAULT_CHANNEL,
    output_directory: Path | str | None = None,
    material: str | None = None,
    position: str | None = None,
    write_report: bool = True,
) -> dict[str, Path | None]:
    """Run the configured baseline grid on one input channel per field."""
    config_path = Path(config_path).resolve()
    project_root = config_path.parents[1]
    config = load_config(config_path)
    if channel not in SUPPORTED_CHANNELS:
        raise ValueError(f"Unsupported input channel: {channel}")
    if channel != DEFAULT_CHANNEL and output_directory is None:
        raise ValueError(f"{channel} requires a new output directory")
    output_root = (project_root / config["output_directory"]).resolve()
    if output_directory is not None:
        output_root = Path(output_directory).resolve()
        config["output_directory"] = str(output_root)
    inputs = discover_channel_inputs(project_root, config, channel=channel, material=material, position=position)
    if output_directory is not None:
        output_root.mkdir(parents=True, exist_ok=False)
    np.random.seed(int(config["random_seed"]))
    audit_table = "topography_robustness_audit.csv" if channel == DEFAULT_CHANNEL else "intensity_robustness_audit.csv"
    masks_dir, boundaries_dir, overlays_dir, figures_dir, tables_dir, manifest_dir = [output_root / name for name in ("masks", "boundaries", "overlays", "figures", "tables", "manifests")]
    for directory in (masks_dir, boundaries_dir, overlays_dir, figures_dir, tables_dir, manifest_dir):
        directory.mkdir(parents=True, exist_ok=True)
    _write_manifest(inputs, manifest_dir / "input_provenance.json", config)

    metric_rows: list[dict[str, Any]] = []
    area_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    selected_records: list[dict[str, Any]] = []
    percentiles = tuple(config["display_percentiles"])
    selected_ids = config["selected_config_ids"]
    for input_row in inputs.to_dict("records"):
        image = tifffile.imread(input_row["path"])
        base = {key: input_row[key] for key in ("material", "position", "filename", "input_kind", "source_relative_to_repository", "channel")}
        labels_by_id: dict[str, np.ndarray] = {}
        details_by_id: dict[str, dict[str, Any]] = {}
        for entry in config["threshold_grid"]:
            entry = dict(entry)
            config_id = entry.pop("id")
            started = time.perf_counter()
            mask, details = threshold_segmentation(image, **entry)
            stats, labels, areas = candidate_region_statistics(mask, very_small_area=config["very_small_area_pixels"])
            details["runtime_seconds"] = time.perf_counter() - started
            labels_by_id[config_id], details_by_id[config_id] = labels, details
            tifffile.imwrite(masks_dir / f"{_safe_name(base['material'], base['position'], config_id)}.tiff", labels.astype(np.uint16))
            tifffile.imwrite(boundaries_dir / f"{_safe_name(base['material'], base['position'], config_id)}_boundary.tiff", find_boundaries(labels, mode="outer").astype(np.uint8))
            row = {**base, "family": "threshold", "config_id": config_id, **details, **stats, "selected_for_visualization": config_id in selected_ids.values()}
            metric_rows.append(row)
            area_rows.extend({**base, "config_id": config_id, "family": "threshold", "area_pixels": int(area)} for area in areas)
        for entry in config["watershed_grid"]:
            entry = dict(entry)
            config_id = entry.pop("id")
            started = time.perf_counter()
            labels, details = marker_controlled_watershed(image, **entry)
            stats, cleaned_labels, areas = candidate_region_statistics(labels, very_small_area=config["very_small_area_pixels"])
            details["runtime_seconds"] = time.perf_counter() - started
            labels_by_id[config_id], details_by_id[config_id] = cleaned_labels, details
            tifffile.imwrite(masks_dir / f"{_safe_name(base['material'], base['position'], config_id)}.tiff", cleaned_labels.astype(np.uint16))
            tifffile.imwrite(boundaries_dir / f"{_safe_name(base['material'], base['position'], config_id)}_boundary.tiff", find_boundaries(cleaned_labels, mode="outer").astype(np.uint8))
            row = {**base, "family": "watershed", "config_id": config_id, **details, **stats, "selected_for_visualization": config_id in selected_ids.values()}
            metric_rows.append(row)
            area_rows.extend({**base, "config_id": config_id, "family": "watershed", "area_pixels": int(area)} for area in areas)
        selected_labels = {method: labels_by_id[config_id] for method, config_id in selected_ids.items()}
        stem = _safe_name(base["material"], base["position"])
        _plot_selected_comparison(image, selected_labels, f"{base['material']} {base['position']}", figures_dir / f"comparison_{stem}.png", percentiles, channel)
        overlay_title = f"{base['material']} {base['position']}"
        if channel != DEFAULT_CHANNEL:
            overlay_title = f"{overlay_title} {channel}"
        for method, labels in selected_labels.items():
            _plot_individual_overlay(
                image,
                labels,
                title=f"{overlay_title}: {method} candidate boundary overlay",
                output_path=overlays_dir / f"overlay_{stem}_{method}.png",
                percentiles=percentiles,
            )
        selected_records.append({**base, "image": image, "labels": selected_labels})
        for audit in intensity_robustness_audit(image, **config["topography_audit"]):
            audit_rows.append({**base, **audit})

    metrics = pd.DataFrame(metric_rows)
    areas = pd.DataFrame(area_rows, columns=["material", "position", "filename", "input_kind", "source_relative_to_repository", "config_id", "family", "area_pixels", "channel"])
    audit = pd.DataFrame(audit_rows)
    agreements = []
    for record in selected_records:
        methods = list(record["labels"])
        for index, first in enumerate(methods):
            for second in methods[index + 1:]:
                first_labels, second_labels = record["labels"][first], record["labels"][second]
                agreements.append({
                    "material": record["material"], "position": record["position"], "method_a": first, "method_b": second,
                    "channel": channel,
                    "mask_iou": mask_iou(first_labels > 0, second_labels > 0),
                    "boundary_overlap": boundary_overlap(first_labels, second_labels),
                    "interpretation": "candidate-method agreement; not ground-truth accuracy",
                })
    agreement_frame = pd.DataFrame(agreements)
    metrics.to_csv(tables_dir / "segmentation_diagnostics.csv", index=False)
    areas.to_csv(tables_dir / "region_areas_pixels.csv", index=False)
    audit.to_csv(tables_dir / audit_table, index=False)
    agreement_frame.to_csv(tables_dir / "selected_method_agreement.csv", index=False)
    metrics.groupby(["family", "config_id"], dropna=False).agg(
        images=("filename", "count"), region_count_mean=("region_count", "mean"), region_count_std=("region_count", "std"),
        boundary_length_mean_pixels=("boundary_length_pixels", "mean"), small_region_mean=("very_small_region_count", "mean"),
    ).reset_index().assign(channel=channel).to_csv(tables_dir / "parameter_sensitivity_summary.csv", index=False)
    metrics.groupby(["material", "family", "config_id"], dropna=False).agg(
        images=("filename", "count"), region_count_mean=("region_count", "mean"), region_count_std=("region_count", "std"),
        boundary_length_mean_pixels=("boundary_length_pixels", "mean"), border_region_fraction_mean=("border_region_fraction", "mean"),
    ).reset_index().assign(channel=channel).to_csv(tables_dir / "materialwise_segmentation_summary.csv", index=False)
    metrics.groupby(["position", "family", "config_id"], dropna=False).agg(
        images=("filename", "count"), region_count_mean=("region_count", "mean"), boundary_length_mean_pixels=("boundary_length_pixels", "mean"),
        border_region_fraction_mean=("border_region_fraction", "mean"),
    ).reset_index().assign(channel=channel).to_csv(tables_dir / "positionwise_segmentation_summary.csv", index=False)
    experiment_summary = {
        "scope": "candidate morphological segmentation diagnostics; not physical grain identification",
        "input_count": int(len(inputs)),
        "candidate_output_count": int(len(metrics)),
        "inputs": inputs[["material", "position", "filename", "input_kind", "shape", "dtype", "channel"]].to_dict("records"),
        "configuration_ids": metrics["config_id"].drop_duplicates().tolist(),
        "region_count_range": {"minimum": int(metrics["region_count"].min()), "maximum": int(metrics["region_count"].max())},
        "tables": [
            "segmentation_diagnostics.csv", "region_areas_pixels.csv", "materialwise_segmentation_summary.csv",
            "positionwise_segmentation_summary.csv", "parameter_sensitivity_summary.csv",
            "selected_method_agreement.csv", audit_table,
        ],
    }
    (manifest_dir / "experiment_summary.json").write_text(
        json.dumps(experiment_summary, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value)),
        encoding="utf-8",
    )
    for material in sorted({record["material"] for record in selected_records}):
        records = [record for record in selected_records if record["material"] == material]
        _plot_material_panel(records, figures_dir / f"material_{_safe_name(material)}.png", material, percentiles, channel)
    _plot_summary_figures(metrics, areas, figures_dir)
    _plot_failure_cases(selected_records, metrics.loc[metrics["selected_for_visualization"]], figures_dir / "failure_case_panels.png", percentiles)
    report = None
    if write_report and channel == DEFAULT_CHANNEL and output_directory is None:
        report = _write_report(project_root, output_root, inputs, metrics, agreement_frame, config)
    return {"output_root": output_root, "report": report, "manifest": manifest_dir / "input_provenance.json"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3B.1 baseline experiments on one channel.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase3b_baseline_config.yaml"))
    parser.add_argument("--material", help="Run only one configured material (validation use).")
    parser.add_argument("--position", help="Run only one configured position (validation use).")
    parser.add_argument("--channel", choices=SUPPORTED_CHANNELS, default=DEFAULT_CHANNEL, help="Input channel (default: Z Height).")
    parser.add_argument("--output-dir", type=Path, help="New output directory, required for Aux4 and Aux5.")
    arguments = parser.parse_args()
    if arguments.channel != DEFAULT_CHANNEL and arguments.output_dir is None:
        parser.error("--output-dir is required for Aux4 and Aux5")
    if arguments.output_dir is not None and arguments.output_dir.exists():
        parser.error("--output-dir must not exist")
    outputs = run_experiment(
        arguments.config,
        channel=arguments.channel,
        output_directory=arguments.output_dir,
        material=arguments.material,
        position=arguments.position,
        write_report=not bool(arguments.material or arguments.position),
    )
    print(f"Phase 3B.1 outputs: {outputs['output_root']}")
    if outputs["report"] is not None:
        print(f"Report: {outputs['report']}")


if __name__ == "__main__":
    main()
