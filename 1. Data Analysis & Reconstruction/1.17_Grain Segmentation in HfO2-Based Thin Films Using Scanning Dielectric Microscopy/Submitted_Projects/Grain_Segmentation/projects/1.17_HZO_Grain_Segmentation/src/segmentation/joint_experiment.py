"""Reproduce the HZO Position 2 exploratory joint-channel experiment."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from skimage.segmentation import find_boundaries

from src.visualization import save_figure

from .evaluation import candidate_region_statistics, mask_iou
from .experiment_runner import discover_channel_inputs, load_config
from .joint_channels import NOMINAL, PREPROCESSING, TRANSLATIONS, preprocess, segment_pair, translation_scores


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _load_reference(config: dict, directory: Path, channel: str, filename: str) -> dict[str, np.ndarray]:
    manifest = json.loads((directory / "manifests/input_provenance.json").read_text(encoding="utf-8"))
    record, = manifest["inputs"]
    if (record["channel"], record["material"], record["position"], record["filename"]) != (
        channel, "HZO", "Position 2", filename
    ):
        raise ValueError(f"{directory} does not describe the requested {channel} source TIFF")
    keys = ("threshold_grid", "watershed_grid", "selected_config_ids", "very_small_area_pixels")
    if any(manifest["config"][key] != config[key] for key in keys):
        raise ValueError(f"{directory} has a different baseline grid")
    ids = [row["id"] for key in ("threshold_grid", "watershed_grid") for row in config[key]]
    return {
        key: tifffile.imread(directory / "masks" / f"HZO_Position_2_{key}.tiff")
        for key in ids
    }


def _agreement(first: np.ndarray, second: np.ndarray, *, margin: int = 0) -> dict:
    crop = np.s_[margin:-margin, margin:-margin] if margin else np.s_[:, :]
    first_boundary = find_boundaries(first, mode="outer")
    second_boundary = find_boundaries(second, mode="outer")
    return {
        "foreground_iou": mask_iou(first[crop] > 0, second[crop] > 0),
        "boundary_iou": mask_iou(first_boundary[crop], second_boundary[crop]),
    }


def _registration_panel(scores: pd.DataFrame, destination: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.7), layout="constrained")
    whole = scores[scores["tile"] == "whole_interior"]
    for axis, (metric, group) in zip(axes, whole.groupby("metric"), strict=True):
        scale = group.pivot(index="dy", columns="dx", values="score")
        extent = (scale.columns.min() - 0.5, scale.columns.max() + 0.5,
                  scale.index.max() + 0.5, scale.index.min() - 0.5)
        plot = axis.imshow(scale, extent=extent, cmap="viridis")
        best = group.loc[group["score"].idxmax()]
        axis.scatter(best.dx, best.dy, s=90, marker="s", facecolors="none", edgecolors="white")
        axis.scatter(0, 0, s=45, marker="+", color="white")
        axis.set(title=metric.replace("_", " "), xlabel="Aux5 column shift (px)", ylabel="Aux5 row shift (px)")
        fig.colorbar(plot, ax=axis, shrink=0.8)
    save_figure(fig, destination)
    plt.close(fig)


def _candidate_panel(
    aux4: np.ndarray, aux5: np.ndarray, panels: list[tuple[str, np.ndarray]], destination: Path
) -> None:
    fig, axes = plt.subplots(len(panels) + 1, 3, figsize=(9, 2.45 * (len(panels) + 1)), layout="constrained")
    for axis in axes.flat:
        axis.set(xticks=[], yticks=[])
    for axis, image, title in zip(axes[0, :2], (aux4, aux5), ("Stored Aux4 amplitude code", "Stored Aux5 phase code"), strict=True):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title)
    axes[0, 2].set_axis_off()
    for row, (title, labels) in zip(axes[1:], panels, strict=True):
        boundary = find_boundaries(labels, mode="outer")
        row[0].imshow(labels, cmap="nipy_spectral", interpolation="nearest")
        row[1].imshow(boundary, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        background = aux5 if title.startswith("Aux5") else aux4
        row[2].imshow(background, cmap="gray", vmin=0, vmax=255)
        if boundary.any():
            row[2].contour(boundary, levels=[0.5], colors=["cyan"], linewidths=0.35)
        row[0].set_title(title)
        row[1].set_title("Boundary pixels")
        row[2].set_title("Overlay on Aux5" if background is aux5 else "Overlay on Aux4")
    save_figure(fig, destination)
    plt.close(fig)


def _sensitivity_panel(preprocessing: pd.DataFrame, shifts: pd.DataFrame, destination: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method, group in preprocessing.groupby("method"):
        settings = [f"{c}% / {s:g}" for c, s in zip(group.clip_percent, group.sigma_pixels, strict=True)]
        axes[0].plot(settings, group.boundary_iou, ".-", label=method.replace("_", " "))
    for method, group in shifts.groupby("method"):
        settings = [f"{y},{x}" for y, x in zip(group.dy, group.dx, strict=True)]
        axes[1].plot(settings, group.boundary_iou, ".-", label=method.replace("_", " "))
    axes[0].set(title="Preprocessing perturbations", xlabel="Clipping per tail / Gaussian sigma (px)")
    axes[1].set(title="Aux5 translation perturbations", xlabel="Row, column shift (px)")
    for axis in axes:
        axis.set(ylabel="Boundary IoU with nominal setting", ylim=(0, 1.05))
        axis.tick_params(axis="x", rotation=42)
    axes[0].legend(fontsize=8, loc="lower left")
    save_figure(fig, destination)
    plt.close(fig)


def run(config_path: Path, aux4_results: Path, aux5_results: Path, output: Path) -> None:
    config_path = config_path.resolve()
    config = load_config(config_path)
    selected = config["selected_config_ids"]
    threshold_options = next(row.copy() for row in config["threshold_grid"] if row["id"] == selected["adaptive"])
    threshold_options.pop("id")
    marker_distance = next(row["marker_min_distance"] for row in config["watershed_grid"] if row["id"] == selected["watershed"])
    sources, references = {}, {}
    for channel, directory in (("Aux4", aux4_results), ("Aux5", aux5_results)):
        rows = discover_channel_inputs(config_path.parents[1], config, channel=channel, material="HZO", position="Position 2")
        sources[channel] = Path(rows.iloc[0]["path"])
        references[channel] = _load_reference(config, directory, channel, sources[channel].name)
    aux4, aux5 = [tifffile.imread(sources[channel]) for channel in ("Aux4", "Aux5")]
    for channel, archived in references.items():
        if any(image.shape != aux4.shape for image in archived.values()):
            raise ValueError(f"Unexpected baseline mask shape for {channel}")
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("masks", "boundaries", "figures", "tables"):
        (output / folder).mkdir()
    tables, figures = output / "tables", output / "figures"
    scores = pd.DataFrame(translation_scores(aux4, aux5))
    scores.to_csv(tables / "translation_scores.csv", index=False)
    zero = scores.loc[(scores.dy == 0) & (scores.dx == 0), ["metric", "tile", "score"]].rename(columns={"score": "zero_score"})
    best = scores.loc[scores.groupby(["metric", "tile"]).score.idxmax()].merge(zero, on=["metric", "tile"])
    best.to_csv(tables / "translation_peaks.csv", index=False)

    nominal = {}
    preprocessing_rows = []
    for clip, sigma in PREPROCESSING:
        prepared = [preprocess(image, clip, sigma) for image in (aux4, aux5)]
        for method, candidate in segment_pair(*prepared, threshold_options, marker_distance).items():
            stats, labels, _ = candidate_region_statistics(candidate, very_small_area=config["very_small_area_pixels"])
            if (clip, sigma) == NOMINAL:
                nominal[method] = labels
            boundary = find_boundaries(labels, mode="outer")
            stem = f"{method}_clip{clip}_sigma{sigma:g}"
            tifffile.imwrite(output / "masks" / f"{stem}.tiff", labels.astype(np.uint16))
            tifffile.imwrite(output / "boundaries" / f"{stem}.tiff", boundary.astype(np.uint8))
            preprocessing_rows.append(dict(method=method, clip_percent=clip, sigma_pixels=sigma, **stats,
                                           **_agreement(nominal[method], labels)))

    shift_rows = []
    prepared = [preprocess(image, *NOMINAL) for image in (aux4, aux5)]
    for dy, dx in TRANSLATIONS:
        for method, candidate in segment_pair(*prepared, threshold_options, marker_distance, dy=dy, dx=dx).items():
            stats, labels, _ = candidate_region_statistics(candidate, very_small_area=config["very_small_area_pixels"])
            shift_rows.append(dict(method=method, dy=dy, dx=dx, margin_pixels=8,
                                   region_count_full_frame=stats["region_count"], **_agreement(nominal[method], labels, margin=8)))

    baseline_rows, comparisons = [], []
    for channel, archived in references.items():
        for key, labels in archived.items():
            stats, _, _ = candidate_region_statistics(labels, very_small_area=config["very_small_area_pixels"])
            baseline_rows.append(dict(channel=channel, config_id=key, selected=key in selected.values(), **stats))
            for method, fused in nominal.items():
                comparisons.append(dict(channel=channel, config_id=key, method=method, **_agreement(fused, labels)))
    preprocessing = pd.DataFrame(preprocessing_rows)
    shifts = pd.DataFrame(shift_rows)
    preprocessing.to_csv(tables / "preprocessing_sensitivity.csv", index=False)
    shifts.to_csv(tables / "shift_sensitivity.csv", index=False)
    pd.DataFrame(baseline_rows).to_csv(tables / "single_channel_baselines.csv", index=False)
    pd.DataFrame(comparisons).to_csv(tables / "joint_vs_single.csv", index=False)

    _registration_panel(scores, figures / "registration_scores.png")
    _sensitivity_panel(preprocessing, shifts, figures / "sensitivity.png")
    baseline_panels = [(f"{channel} adaptive baseline", references[channel][selected["adaptive"]]) for channel in references]
    joint_panels = [(method.replace("_", " ").capitalize(), labels) for method, labels in nominal.items()]
    _candidate_panel(aux4, aux5, baseline_panels + joint_panels, figures / "candidate_comparison.png")
    record = {
        "field": "HZO Position 2",
        "scope": "exploratory candidate morphology in stored pixel coordinates; no independent reference",
        "alignment": "zero transform; integer-shift diagnostics are exploratory",
        "registration_search_radius_pixels": 8,
        "rank_prefilter_sigma_pixels": 1.0,
        "inputs": {name: {"path": str(path), "sha256": _digest(path)} for name, path in sources.items()},
        "config_path": str(config_path),
        "config_sha256": _digest(config_path),
        "baseline_directories": {"Aux4": str(aux4_results.resolve()), "Aux5": str(aux5_results.resolve())},
        "baseline_adaptive_parameters": threshold_options,
        "watershed_marker_distance_pixels": marker_distance,
        "edge_scale_percentile": 95,
        "phase_edge_gate": "0.25 + 0.75 * normalized Aux4",
        "preprocessing_clip_per_tail_percent_and_sigma_pixels": PREPROCESSING,
        "aux5_shifts_row_column_pixels": TRANSLATIONS,
        "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-image", "pandas", "matplotlib", "tifffile")},
    }
    (output / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase3b_baseline_config.yaml"))
    parser.add_argument("--aux4-results", type=Path, required=True)
    parser.add_argument("--aux5-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.aux4_results, args.aux5_results, args.output_dir)


if __name__ == "__main__":
    main()
