"""Reproduce the full-field candidate-boundary pilot for HZO Position 2."""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries
import tifffile

from src.visualization import save_figure

from .boundary_core import partition_pair
from .evaluation import mask_iou
from .experiment_runner import discover_channel_inputs, load_config

CHANNELS = {"Z Height": "z_height", "Aux4": "aux4", "Aux5": "aux5"}
SETTINGS = {
    "nominal": (1.0, 0.12),
    "less_smoothing": (0.75, 0.12),
    "more_smoothing": (1.25, 0.12),
    "shallower_minima": (1.0, 0.096),
    "deeper_minima": (1.0, 0.144),
}
MIN_AREA = 16
TOLERANCE = 1


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _baseline(directory: Path, channel: str, source: Path, selected: dict) -> tuple[dict, dict]:
    path = directory / "manifests/input_provenance.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    record, = manifest["inputs"]
    expected = ("HZO", "Position 2", channel, source.name)
    if tuple(record[key] for key in ("material", "position", "channel", "filename")) != expected:
        raise ValueError(f"{directory} does not match the pilot source for {channel}")
    if manifest["config"]["selected_config_ids"] != selected:
        raise ValueError(f"{directory} does not match the selected control settings")
    masks, digests = {}, {}
    for method, config_id in selected.items():
        file = directory / "masks" / f"HZO_Position_2_{config_id}.tiff"
        masks[method] = tifffile.imread(file)
        digests[method] = {"filename": file.name, "sha256": _sha(file)}
    return masks, digests


def _edges(labels: np.ndarray) -> np.ndarray:
    return find_boundaries(labels, mode="thick", connectivity=1)


def _near(boundary: np.ndarray) -> np.ndarray:
    if not boundary.any():
        return np.zeros_like(boundary)
    return ndi.distance_transform_edt(~boundary) <= TOLERANCE


def _agreement(first: np.ndarray, second: np.ndarray) -> dict:
    near_first = _near(first)
    near_second = _near(second)
    from_first = float(near_second[first].mean()) if first.any() else None
    from_second = float(near_first[second].mean()) if second.any() else None
    return {
        "boundary_iou_exact": mask_iou(first, second) if (first | second).any() else None,
        "first_boundary_fraction_near_second": from_first,
        "second_boundary_fraction_near_first": from_second,
    }


def _inventory(labels: np.ndarray, flags: np.ndarray) -> tuple[dict, list[dict]]:
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    border = set(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])).tolist())
    diameters = 2 * np.sqrt(counts / np.pi)
    regions = [
        {"label": int(key), "area_pixels2": int(count), "diameter_pixels": float(diameter),
         "touches_frame": int(key) in border}
        for key, count, diameter in zip(ids, counts, diameters, strict=True)
    ]
    interior = [region["area_pixels2"] for region in regions if not region["touches_frame"]]
    return {
        "region_count": len(regions),
        "frame_touching_count": len(regions) - len(interior),
        "coverage": float(np.mean(labels > 0)),
        "uncertain_fraction": float(np.mean(flags > 0)),
        "retained_pixel_fraction": float(np.mean((labels > 0) & (flags == 0))),
        "area_median_pixels2": float(np.median(counts)) if len(counts) else None,
        "area_iqr_pixels2": float(np.diff(np.percentile(counts, [25, 75]))[0]) if len(counts) else None,
        "diameter_median_pixels": float(np.median(diameters)) if len(diameters) else None,
        "diameter_iqr_pixels": float(np.diff(np.percentile(diameters, [25, 75]))[0]) if len(diameters) else None,
        "interior_area_median_pixels2": float(np.median(interior)) if interior else None,
        "boundary_pixels": int(_edges(labels).sum()),
    }, regions


def _differences(control: np.ndarray, trial: np.ndarray, flags: np.ndarray) -> list[dict]:
    """Find relative examples. The control is not a trusted reference."""
    first, second = control.ravel(), trial.ravel()
    matrix = np.zeros((int(first.max()) + 1, int(second.max()) + 1), dtype=np.int64)
    np.add.at(matrix, (first, second), 1)
    old_area = matrix.sum(axis=1)
    passes = (matrix >= MIN_AREA) & (matrix >= 0.2 * old_area[:, None])
    passes[0, :] = False
    passes[:, 0] = False

    def example(name: str, candidates: np.ndarray, score: np.ndarray, source: np.ndarray) -> dict:
        ids = np.flatnonzero(candidates)
        if not len(ids):
            return {"case": name, "found": False}
        chosen = int(ids[np.argmax(score[ids])])
        rows, cols = np.nonzero(source == chosen)
        center = np.stack((rows, cols), axis=1)
        point = center[np.argmin(np.sum((center - center.mean(axis=0)) ** 2, axis=1))]
        return {"case": name, "found": True, "label": chosen, "row": int(point[0]), "column": int(point[1]),
                "pixels_in_example": int(len(rows))}

    new_area = matrix.sum(axis=0)
    old_only = ndi.label(_edges(control) & ~_near(_edges(trial)))[0]
    unclear = ndi.label(flags != 0)[0]

    def large_components(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        return sizes >= 4, sizes

    return [
        example("control_area_split_by_pilot", passes.sum(axis=1) >= 2, old_area, control),
        example("pilot_area_links_control_components", passes.sum(axis=0) >= 2, new_area, trial),
        example("control_contour_unmatched_in_pilot", *large_components(old_only), old_only),
        example("pilot_uncertainty_band", *large_components(unclear), unclear),
    ]


def _overlay(axis, image: np.ndarray, boundary: np.ndarray, color: tuple[float, float, float]) -> None:
    axis.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    layer = np.zeros((*boundary.shape, 4))
    layer[boundary] = (*color, 0.85)
    axis.imshow(layer, interpolation="nearest")


def _plot_overview(panels: dict, output: Path) -> None:
    figure, axes = plt.subplots(3, 5, figsize=(12, 7.6), layout="constrained")
    for row, (channel, (image, control, nominal, votes, flags)) in zip(axes, panels.items(), strict=True):
        row[0].imshow(image, cmap="gray", vmin=0, vmax=255)
        row[0].set_ylabel(channel)
        _overlay(row[1], image, _edges(control), (0.0, 0.8, 1.0))
        _overlay(row[2], image, _edges(nominal["single_scale"]), (1.0, 0.61, 0.16))
        _overlay(row[3], image, _edges(nominal["multi_scale"]), (1.0, 0.61, 0.16))
        row[4].imshow(votes, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        disputed = np.ma.masked_where(flags == 0, np.ones_like(flags))
        row[4].contour(disputed.filled(0), levels=[0.5], colors=["white"], linewidths=0.25)
        for axis in row:
            axis.set(xticks=[], yticks=[])
    for axis, title in zip(axes[0], ("Stored TIFF codes", "Adaptive control", "Single-scale", "Multi-scale", "Boundary vote fraction"), strict=True):
        axis.set_title(title)
    figure.colorbar(axes[0, 4].images[0], ax=axes[:, 4], shrink=0.58, label="Fraction of ten settings")
    save_figure(figure, output)
    plt.close(figure)


def _plot_examples(channel: str, image: np.ndarray, control: np.ndarray, trial: np.ndarray, flags: np.ndarray, examples: list[dict], output: Path) -> None:
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.2), layout="constrained")
    names = ("Control region split", "Control regions linked", "Unmatched control contour", "Perturbation uncertainty")
    for axis, title, example in zip(axes, names, examples, strict=True):
        axis.set_title(title, fontsize=11)
        axis.set(xticks=[], yticks=[])
        if not example["found"]:
            axis.text(0.5, 0.5, "No example under this rule", ha="center", va="center", transform=axis.transAxes)
            continue
        y, x = example["row"], example["column"]
        crop = np.s_[max(0, y - 25):y + 26, max(0, x - 25):x + 26]
        _overlay(axis, image[crop], _edges(control)[crop], (0.0, 0.8, 1.0))
        second = np.zeros((*image[crop].shape, 4))
        if title == names[-1]:
            second[(flags != 0)[crop]] = (1.0, 0.2, 0.6, 0.45)
        second[_edges(trial)[crop]] = (1.0, 0.6, 0.05, 0.9)
        axis.imshow(second, interpolation="nearest")
        axis.set_xlabel(f"Center (row, column) = ({y}, {x})")
    figure.suptitle(f"HZO Position 2, {channel}: adaptive control (cyan), multi-scale pilot (orange)")
    save_figure(figure, output)
    plt.close(figure)


def run(config: Path, baseline_directories: dict[str, Path], output: Path) -> None:
    config = config.resolve()
    settings = load_config(config)
    selected = settings["selected_config_ids"]
    data = {}
    for channel in CHANNELS:
        record = discover_channel_inputs(config.parents[1], settings, channel=channel, material="HZO", position="Position 2").iloc[0]
        source = Path(record["path"])
        image = tifffile.imread(source)
        controls, digests = _baseline(baseline_directories[channel], channel, source, selected)
        if any(control.shape != image.shape for control in controls.values()):
            raise ValueError(f"Control mask geometry disagrees with {source}")
        data[channel] = (image, controls, {"filename": source.name, "sha256": _sha(source), "controls": digests})
    output.mkdir(parents=True, exist_ok=False)
    for directory in ("maps", "figures", "tables"):
        (output / directory).mkdir()
    counts, regions, comparisons, sensitivity, cases = [], [], [], [], []
    overview = {}
    for channel, (image, controls, _) in data.items():
        nominal, perturbations, votes, informative = {}, {}, np.zeros(image.shape, dtype=np.uint8), True
        for name, (sigma, depth) in SETTINGS.items():
            trial, relief, has_markers = partition_pair(image, sigma=sigma, depth=depth)
            if name == "nominal":
                nominal, informative = trial, has_markers
                tifffile.imwrite(output / "maps" / f"{CHANNELS[channel]}_fine_relief.tiff", relief.astype(np.float32))
            for mode, labels in trial.items():
                boundary = _edges(labels)
                votes += _near(boundary)
                region_count = int(np.unique(labels[labels > 0]).size)
                perturbations[(name, mode)] = (region_count, boundary, has_markers)
        ensemble_size = len(perturbations)
        fraction = votes.astype(np.float32) / ensemble_size
        common_flags = ((votes > 0) & (votes < ensemble_size)).astype(np.uint8)
        flags_multiscale = None
        for mode, labels in nominal.items():
            flags = common_flags.copy()
            sizes = np.bincount(labels.ravel())
            flags[sizes[labels] < MIN_AREA] |= 2
            if not informative:
                flags |= 4
            if mode == "multi_scale":
                flags_multiscale = flags
            boundary = _edges(labels)
            stats, per_region = _inventory(labels, flags)
            counts.append(dict(channel=channel, method=mode, **stats))
            regions.extend(dict(channel=channel, method=mode, **region) for region in per_region)
            stem = output / "maps" / f"{CHANNELS[channel]}_{mode}"
            tifffile.imwrite(stem.with_name(f"{stem.name}_partition.tiff"), labels.astype(np.uint32))
            tifffile.imwrite(stem.with_name(f"{stem.name}_boundaries.tiff"), boundary.astype(np.uint8))
            tifffile.imwrite(stem.with_name(f"{stem.name}_uncertainty_flags.tiff"), flags)
            tifffile.imwrite(stem.with_name(f"{stem.name}_retained.tiff"), np.where(flags == 0, labels, 0).astype(np.uint32))
            for name, control in controls.items():
                baseline_stats, _ = _inventory(control, np.zeros_like(flags))
                comparisons.append(dict(channel=channel, method=mode, control=name,
                                        control_regions=baseline_stats["region_count"], control_coverage=baseline_stats["coverage"],
                                        coverage_iou=mask_iou(labels > 0, control > 0),
                                        **_agreement(boundary, _edges(control))))
            for name, (sigma, depth) in SETTINGS.items():
                count, other, markers = perturbations[(name, mode)]
                sensitivity.append(dict(channel=channel, method=mode, setting=name, sigma=sigma, depth=depth,
                                        region_count=count, informative_markers=markers, **_agreement(boundary, other)))
        stem = output / "maps" / f"{CHANNELS[channel]}_boundary_frequency.tiff"
        tifffile.imwrite(stem, fraction)
        examples = _differences(controls["adaptive"], nominal["multi_scale"], flags_multiscale)
        cases.extend(dict(channel=channel, **example) for example in examples)
        _plot_examples(channel, image, controls["adaptive"], nominal["multi_scale"], flags_multiscale, examples,
                       output / "figures" / f"{CHANNELS[channel]}_relative_examples.png")
        overview[channel] = (image, controls["adaptive"], nominal, fraction, flags_multiscale)
    for name, rows in (("summary", counts), ("region_sizes", regions), ("against_controls", comparisons),
                       ("sensitivity", sensitivity), ("relative_examples", cases)):
        pd.DataFrame(rows).to_csv(output / "tables" / f"{name}.csv", index=False)
    _plot_overview(overview, output / "figures" / "boundary_overview.png")
    manifest = {
        "field": "HZO Position 2", "channels_combined": False,
        "scope": "candidate image partitions; calibration, registration and independent reference unconfirmed",
        "inputs": {name: entry[2] for name, entry in data.items()},
        "baseline_config_sha256": _sha(config), "settings_sigma_pixels_and_minimum_depth": SETTINGS,
        "methods": ["single_scale", "multi_scale"], "tolerance_pixels": TOLERANCE,
        "relative_examples_control": selected["adaptive"],
        "uncertainty_bits": {"1": "some but not all of ten near-boundary votes",
                             "2": f"nominal label area under {MIN_AREA} pixels squared",
                             "4": "fewer than two informative nominal markers"},
        "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-image", "pandas", "matplotlib", "tifffile")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase3b_baseline_config.yaml"))
    parser.add_argument("--z-height-results", type=Path, required=True)
    parser.add_argument("--aux4-results", type=Path, required=True)
    parser.add_argument("--aux5-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, {"Z Height": args.z_height_results, "Aux4": args.aux4_results, "Aux5": args.aux5_results}, args.output_dir)


if __name__ == "__main__":
    main()
