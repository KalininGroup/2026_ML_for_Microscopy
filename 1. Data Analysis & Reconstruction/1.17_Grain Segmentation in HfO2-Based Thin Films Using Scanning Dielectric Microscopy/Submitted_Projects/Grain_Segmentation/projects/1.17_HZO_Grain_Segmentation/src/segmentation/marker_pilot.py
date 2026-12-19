"""Reproduce the HZO Position 2 marker density and weak-boundary pilot."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import tifffile

from src.visualization import save_figure

from .boundary_pilot import CHANNELS, MIN_AREA, _agreement, _baseline, _edges, _inventory, _near, _sha
from .experiment_runner import discover_channel_inputs, load_config
from .marker_refinement import gradient_relief, merge_weak_boundaries, shared_boundary_scores, watershed_with_markers

REFERENCE = (1.0, 0.12, 0.0)
COMBINATION = (1.5, 0.20, 6.0)
ABLATIONS = {
    "legacy": REFERENCE,
    "sigma_1_5": (1.5, 0.12, 0.0),
    "sigma_2": (2.0, 0.12, 0.0),
    "depth_0_20": (1.0, 0.20, 0.0),
    "depth_0_30": (1.0, 0.30, 0.0),
    "distance_3": (1.0, 0.12, 3.0),
    "distance_6": (1.0, 0.12, 6.0),
}
LOCAL_GRID = {
    "combination": COMBINATION,
    "local_sigma_1_25": (1.25, 0.20, 6.0),
    "local_sigma_1_75": (1.75, 0.20, 6.0),
    "local_depth_0_16": (1.5, 0.16, 6.0),
    "local_depth_0_24": (1.5, 0.24, 6.0),
    "local_distance_5": (1.5, 0.20, 5.0),
    "local_distance_7": (1.5, 0.20, 7.0),
}
MERGE_THRESHOLD = 0.25
MERGE_CONTACTS = 3


def _marker_stats(points: np.ndarray) -> dict:
    if len(points) < 2:
        return dict(nearest_marker_median_pixels=None, nearest_marker_min_pixels=None, nearest_marker_under_3_fraction=None)
    distances = cKDTree(points).query(points, k=2)[0][:, 1]
    return dict(nearest_marker_median_pixels=float(np.median(distances)),
                nearest_marker_min_pixels=float(distances.min()),
                nearest_marker_under_3_fraction=float(np.mean(distances < 3)))


def _density(data: pd.DataFrame, destination: Path) -> None:
    figure, axes = plt.subplots(3, 3, figsize=(10.8, 8.0), layout="constrained")
    factors = [
        ("sigma_pixels", "Gaussian sigma (px)", ("legacy", "sigma_1_5", "sigma_2")),
        ("depth", "h-minima depth", ("legacy", "depth_0_20", "depth_0_30")),
        ("min_distance_pixels", "Minimum marker spacing (px)", ("legacy", "distance_3", "distance_6")),
    ]
    for column, (parameter, title, names) in enumerate(factors):
        subset = data[data.setting.isin(names) & (data.variant == "marker_watershed")]
        for channel, group in subset.groupby("channel", sort=False):
            group = group.sort_values(parameter)
            x = group[parameter]
            axes[0, column].plot(x, group.region_count, "o-", label=channel)
            axes[1, column].plot(x, group.area_median_pixels2, "o-")
            axes[1, column].fill_between(x, group.area_q25_pixels2, group.area_q75_pixels2, alpha=0.16)
            axes[2, column].plot(x, group.legacy_boundary_iou_exact, "o-")
        axes[0, column].set_title(title)
        axes[2, column].set(ylim=(0, 1.05), xlabel=title)
    axes[0, 0].set_ylabel("Candidate regions")
    axes[1, 0].set_ylabel("Area median and IQR (px²)")
    axes[2, 0].set_ylabel("Boundary IoU vs legacy")
    axes[0, 0].legend(fontsize=8)
    save_figure(figure, destination)
    plt.close(figure)


def _distributions(regions: pd.DataFrame, destination: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), layout="constrained")
    for channel, axis in zip(CHANNELS, axes, strict=True):
        rows = regions[(regions.channel == channel) & ~regions.touches_frame]
        for method, group in rows.groupby("method", sort=False):
            values = np.sort(group.area_pixels2.values)
            axis.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=method.replace("_", " "))
        axis.set(xscale="log", xlabel="Candidate area (px²), log scale", title=channel)
    axes[0].set_ylabel("Cumulative fraction, interior labels")
    axes[-1].legend(fontsize=8, loc="lower right")
    save_figure(figure, destination)
    plt.close(figure)


def _draw(axis, image: np.ndarray, *, relief: bool = False) -> None:
    axis.imshow(image, cmap="gray", vmin=0, vmax=1 if relief else 255, interpolation="nearest")
    axis.set(xticks=[], yticks=[])


def _markers_panel(records: dict, destination: Path) -> None:
    figure, axes = plt.subplots(3, 4, figsize=(11, 8.3), layout="constrained")
    for (channel, (image, legacy, combo)), row in zip(records.items(), axes, strict=True):
        for axis, frame, points, relief in (
            (row[0], image, legacy[1], False), (row[1], legacy[0], legacy[1], True),
            (row[2], image, combo[1], False), (row[3], combo[0], combo[1], True),
        ):
            _draw(axis, frame, relief=relief)
            axis.scatter(points[:, 1], points[:, 0], s=3, c="#ff9234" if axis in row[:2] else "#31ded5", linewidths=0)
        row[0].set_ylabel(channel)
    for axis, title in zip(axes[0], ("Legacy markers / input", "Legacy markers / gradient",
                                    "Refined markers / input", "Refined markers / gradient"), strict=True):
        axis.set_title(title, fontsize=11)
    save_figure(figure, destination)
    plt.close(figure)


def _cases_panel(records: dict, destination: Path) -> None:
    figure, axes = plt.subplots(3, 4, figsize=(10.5, 8.4), layout="constrained")
    for (channel, (image, legacy, refined, merged, flags, weak, center)), row in zip(records.items(), axes, strict=True):
        y, x = center
        crop = np.s_[max(0, y - 28):y + 29, max(0, x - 28):x + 29]
        for axis, mask in zip(row, (legacy, refined, merged, legacy & ~refined), strict=True):
            _draw(axis, image[crop])
            layer = np.zeros((*image[crop].shape, 4))
            if axis is row[-1]:
                layer[flags[crop] != 0] = (1.0, 0.17, 0.71, 0.43)
            layer[mask[crop]] = (1.0, 0.61, 0.16, 0.9)
            if axis is row[-1]:
                layer[weak[crop]] = (0.25, 0.95, 1.0, 0.9)
            axis.imshow(layer, interpolation="nearest")
        row[0].set_ylabel(channel)
        row[-1].set_xlabel(f"Center (row, column) = ({y}, {x})")
    for axis, title in zip(axes[0], ("Legacy full-field", "Refined markers", "After pairwise merge", "Lost legacy / uncertain"), strict=True):
        axis.set_title(title, fontsize=11)
    save_figure(figure, destination)
    plt.close(figure)


def _relative_coalescence(legacy: np.ndarray, refined: np.ndarray) -> tuple[tuple[int, int], dict]:
    joins, counts = np.unique(np.column_stack((legacy.ravel(), refined.ravel())), axis=0, return_counts=True)
    sizes = np.bincount(legacy.ravel())
    keep = (counts >= 9) & (counts >= 0.30 * sizes[joins[:, 0]])
    hits = np.bincount(joins[keep, 1], minlength=int(refined.max()) + 1)
    picked = int(np.argmax(hits)) if hits.any() else int(refined[refined.shape[0] // 2, refined.shape[1] // 2])
    coords = np.argwhere(refined == picked)
    y, x = coords[np.argmin(np.sum((coords - coords.mean(axis=0)) ** 2, axis=1))]
    return (int(y), int(x)), dict(row=int(y), column=int(x), legacy_partitions_hit=int(hits[picked]),
                                  refined_label=picked)


def _local_stability(frame: pd.DataFrame, destination: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained", sharey=True)
    names = list(LOCAL_GRID)[1:]
    labels = ["σ−", "σ+", "h−", "h+", "d−", "d+"]
    for channel, axis in zip(CHANNELS, axes, strict=True):
        for method, group in frame[(frame.channel == channel) & frame.setting.isin(names)].groupby("variant"):
            values = group.set_index("setting").loc[names, "variant_nominal_boundary_iou_exact"]
            axis.plot(labels, values, "o-", label=method.replace("_", " "))
        axis.set(title=channel, ylim=(0, 1.05), xlabel="One-factor perturbation")
    axes[0].set_ylabel("Exact boundary IoU against nominal")
    axes[0].legend(fontsize=8)
    save_figure(figure, destination)
    plt.close(figure)


def run(config: Path, legacy: Path, control_runs: dict[str, Path], output: Path) -> None:
    config = config.resolve()
    settings = load_config(config)
    previous = json.loads((legacy / "manifest.json").read_text(encoding="utf-8"))
    if previous["field"] != "HZO Position 2" or previous["channels_combined"]:
        raise ValueError("The previous pilot must contain independent HZO Position 2 partitions")
    inputs = {}
    for channel, stem in CHANNELS.items():
        record = discover_channel_inputs(config.parents[1], settings, channel=channel, material="HZO", position="Position 2").iloc[0]
        source = Path(record["path"])
        image = tifffile.imread(source)
        digest = _sha(source)
        if digest != previous["inputs"][channel]["sha256"]:
            raise ValueError(f"{channel}: source fingerprint differs from the previous pilot")
        original_path = legacy / "maps" / f"{stem}_single_scale_partition.tiff"
        original = tifffile.imread(original_path)
        controls, digests = _baseline(control_runs[channel], channel, source, settings["selected_config_ids"])
        if any(array.shape != image.shape for array in [original, *controls.values()]):
            raise ValueError(f"{channel}: control and image shapes differ")
        inputs[channel] = (image, original, controls, {"filename": source.name, "sha256": digest,
                                                     "legacy_labels_sha256": _sha(original_path), "controls": digests})
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("maps", "figures", "tables"):
        (output / folder).mkdir()
    marker_views, case_views = {}, {}
    rows, comparisons, details, merges, abstentions, point_rows = [], [], [], [], [], []
    adjacency_rows, examples = [], []
    for channel, (image, original, controls, _) in inputs.items():
        stem = CHANNELS[channel]
        original_edge = _edges(original)
        reliefs = {}
        trials = {}
        points = {}
        accepted = {}
        for name, (sigma, depth, min_distance) in (ABLATIONS | LOCAL_GRID).items():
            if sigma not in reliefs:
                reliefs[sigma] = gradient_relief(image, sigma)
            relief = reliefs[sigma]
            trial, kept, raw = watershed_with_markers(relief, depth=depth, min_distance=min_distance)
            trials[(name, "marker_watershed")] = trial
            points[name] = (kept, raw)
            if name in LOCAL_GRID:
                merged, pairs = merge_weak_boundaries(trial, relief, threshold=MERGE_THRESHOLD, min_contacts=MERGE_CONTACTS)
                trials[(name, "pairwise_merge")] = merged
                accepted[name] = pairs
        if not np.array_equal(trials[("legacy", "marker_watershed")], original):
            raise ValueError(f"{channel}: zero-spacing control did not reproduce the archived labels")
        old_points = points["legacy"][0]
        new_points, raw_points = points["combination"]
        marker_views[channel] = (image, (reliefs[REFERENCE[0]], old_points), (reliefs[COMBINATION[0]], new_points))
        retained = set(map(tuple, new_points))
        for name, coordinates in (("legacy", old_points), ("combination", raw_points)):
            for y, x in coordinates:
                point_rows.append(dict(channel=channel, presentation=name, row=y, column=x,
                                       retained=name == "legacy" or (y, x) in retained))
        for name, (sigma, depth, min_distance) in (ABLATIONS | LOCAL_GRID).items():
            kept, raw = points[name]
            for variant in ("marker_watershed", "pairwise_merge"):
                if (name, variant) not in trials:
                    continue
                image_labels = trials[(name, variant)]
                contour = _edges(image_labels)
                stats, _ = _inventory(image_labels, np.zeros_like(image_labels, dtype=np.uint8))
                areas = np.bincount(image_labels.ravel())[1:]
                q25, q75 = np.percentile(areas[areas > 0], [25, 75])
                reference_edge = _edges(trials[("combination", variant)])
                rows.append(dict(channel=channel, setting=name, variant=variant, sigma_pixels=sigma, depth=depth,
                                 min_distance_pixels=min_distance, raw_markers=len(raw), retained_markers=len(kept),
                                 accepted_merges=len(accepted[name]) if variant == "pairwise_merge" else 0,
                                 **{key: value for key, value in stats.items() if key not in ("uncertain_fraction", "retained_pixel_fraction")},
                                 area_q25_pixels2=q25, area_q75_pixels2=q75, **_marker_stats(kept),
                                 legacy_boundary_iou_exact=_agreement(contour, original_edge)["boundary_iou_exact"],
                                 variant_nominal_boundary_iou_exact=_agreement(contour, reference_edge)["boundary_iou_exact"]))
        combo_edge = _edges(trials[("combination", "marker_watershed")])
        merge_edge = _edges(trials[("combination", "pairwise_merge")])
        removed = combo_edge & ~merge_edge
        case_flags = None
        for variant in ("marker_watershed", "pairwise_merge"):
            labels = trials[("combination", variant)]
            boundary = _edges(labels)
            votes = np.sum([_near(_edges(trials[(name, variant)])) for name in LOCAL_GRID], axis=0)
            frequency = votes.astype(np.float32) / len(LOCAL_GRID)
            flags = ((votes > 0) & (votes < len(LOCAL_GRID))).astype(np.uint8)
            sizes = np.bincount(labels.ravel())
            flags[sizes[labels] < MIN_AREA] |= 2
            if variant == "pairwise_merge":
                flags[removed] |= 4
                case_flags = flags
            if labels.max() < 2:
                flags |= 8
            stats, per_label = _inventory(labels, flags)
            abstentions.append(dict(channel=channel, variant=variant, **stats))
            details.extend(dict(channel=channel, method=variant, **region) for region in per_label)
            folder = output / "maps"
            for name, array, dtype in (
                ("partition", labels, np.uint32), ("boundaries", boundary, np.uint8),
                ("frequency", frequency, np.float32), ("uncertainty", flags, np.uint8),
                ("retained", np.where(flags == 0, labels, 0), np.uint32),
            ):
                tifffile.imwrite(folder / f"{stem}_{variant}_{name}.tiff", array.astype(dtype))
            for name, old in (controls | {"legacy_full_field": original}).items():
                control_stats, _ = _inventory(old, np.zeros_like(flags))
                comparisons.append(dict(channel=channel, variant=variant, control=name,
                                        candidate_count=stats["region_count"], control_count=control_stats["region_count"],
                                        candidate_coverage=stats["coverage"], control_coverage=control_stats["coverage"],
                                        **_agreement(boundary, _edges(old))))
        for name, old in (("legacy_full_field", original), ("adaptive_control", controls["adaptive"])):
            _, per_label = _inventory(old, np.zeros_like(old, dtype=np.uint8))
            details.extend(dict(channel=channel, method=name, **region) for region in per_label)
        merges.extend(dict(channel=channel, setting=name, **pair) for name, pairs in accepted.items() for pair in pairs)
        combo_labels = trials[("combination", "marker_watershed")]
        scores = shared_boundary_scores(combo_labels, reliefs[COMBINATION[0]])
        adjacency_rows.extend(dict(channel=channel, eligible=bool(row["contacts"] >= MERGE_CONTACTS and row["mean_edge"] < MERGE_THRESHOLD), **row) for row in scores)
        center, example = _relative_coalescence(original, combo_labels)
        examples.append(dict(channel=channel, **example))
        case_views[channel] = (image, original_edge, combo_edge, merge_edge, case_flags, removed, center)
    frame = pd.DataFrame(rows)
    detail_frame = pd.DataFrame(details)
    tables = output / "tables"
    frame.to_csv(tables / "parameter_study.csv", index=False)
    detail_frame.to_csv(tables / "region_areas.csv", index=False)
    pd.DataFrame(comparisons).to_csv(tables / "control_comparison.csv", index=False)
    pd.DataFrame(abstentions).to_csv(tables / "uncertainty_summary.csv", index=False)
    pd.DataFrame(point_rows).to_csv(tables / "marker_coordinates.csv", index=False)
    pd.DataFrame(adjacency_rows).to_csv(tables / "nominal_shared_boundaries.csv", index=False)
    pd.DataFrame(examples).to_csv(tables / "relative_coalescence_examples.csv", index=False)
    pd.DataFrame(merges, columns=["channel", "setting", "first_label", "second_label", "mean_edge", "contacts"]).to_csv(
        tables / "accepted_merges.csv", index=False
    )
    figures = output / "figures"
    _markers_panel(marker_views, figures / "marker_locations.png")
    _density(frame, figures / "parameter_effects.png")
    _distributions(detail_frame, figures / "interior_area_ecdf.png")
    _local_stability(frame, figures / "local_boundary_stability.png")
    _cases_panel(case_views, figures / "split_merge_uncertainty.png")
    manifest = {
        "field": "HZO Position 2", "channels_combined": False,
        "comparison_scope": "independent channels in stored pixel coordinates; no ground truth or calibration",
        "baseline_runs": {key: inputs[key][3] for key in inputs},
        "legacy_manifest_sha256": _sha(legacy / "manifest.json"), "baseline_configuration_sha256": _sha(config),
        "ablations_sigma_depth_distance": ABLATIONS, "local_sigma_depth_distance": LOCAL_GRID,
        "weak_pair_threshold": MERGE_THRESHOLD, "weak_pair_min_contacts": MERGE_CONTACTS,
        "uncertainty_bits": {"1": "partial one-pixel contour votes within variant",
                             "2": f"nominal area below {MIN_AREA} px squared",
                             "4": "pre-merge boundary pixel eliminated from merged map",
                             "8": "fewer than two regions in nominal partition"},
        "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-image", "pandas", "matplotlib", "tifffile")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase3b_baseline_config.yaml"))
    parser.add_argument("--legacy-pilot", type=Path, required=True)
    parser.add_argument("--z-height-results", type=Path, required=True)
    parser.add_argument("--aux4-results", type=Path, required=True)
    parser.add_argument("--aux5-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.legacy_pilot,
        {"Z Height": args.z_height_results, "Aux4": args.aux4_results, "Aux5": args.aux5_results}, args.output_dir)


if __name__ == "__main__":
    main()
