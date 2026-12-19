"""Run the unchanged baseline grid and marker refinement on SDM and PFM channels.

The existing experiment runner and data loader accept only Z Height, Aux4 and
Aux5 from one `SDM` tree. The organizers' later upload adds PFM scans (Aux2 In,
Aux3 In, Z Height) in a `PFM` folder next to `SDM`. This module feeds those
channels to the SAME functions with the SAME configuration, without modifying
the existing runner. Outputs are candidate morphological regions in pixels only;
they make no claim about physical grains, and PFM images are not ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from skimage.measure import regionprops

from .evaluation import candidate_region_statistics
from .experiment_runner import load_config
from .marker_pilot import COMBINATION, MERGE_CONTACTS, MERGE_THRESHOLD, REFERENCE
from .marker_refinement import gradient_relief, merge_weak_boundaries, watershed_with_markers
from .threshold_methods import threshold_segmentation
from .watershed_methods import marker_controlled_watershed

# label -> (modality folder, file-name token). Each must match exactly one file per field.
CHANNEL_SOURCES: dict[str, tuple[str, str]] = {
    "SDM Z Height": ("SDM", "Z Height"),
    "SDM Aux4": ("SDM", "Aux4 In"),
    "SDM Aux5": ("SDM", "Aux5 In"),
    "PFM Z Height": ("PFM", "Z Height"),
    "PFM Aux2": ("PFM", "Aux2 In"),
    "PFM Aux3": ("PFM", "Aux3 In"),
}
EDGE_BAND = 2  # outer band in pixels; the outermost 1-px ring of threshold masks is always empty


def equivalent_diameter(area: float) -> float:
    """Diameter of the circle with the given area (pixels), D = 2 sqrt(A / pi)."""
    return 2.0 * math.sqrt(float(area) / math.pi)


def find_channel_file(root: Path, material: str, position: str, modality: str, token: str) -> Path:
    """Return the single TIFF for a field/channel; fail loudly on zero or several."""
    matches = sorted((root / material / position / modality).glob(f"*{token}*.tiff"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one '{token}' file in {material}/{position}/{modality}, found {len(matches)}")
    return matches[0]


def edge_touching(labels: np.ndarray, width: int = EDGE_BAND) -> set[int]:
    band = np.concatenate([labels[:width].ravel(), labels[-width:].ravel(), labels[:, :width].ravel(), labels[:, -width:].ravel()])
    return set(np.unique(band[band > 0]).tolist())


def region_rows(labels: np.ndarray) -> list[dict[str, Any]]:
    touching = edge_touching(labels)
    return [
        dict(label=int(r.label), area_pixels2=int(r.area), diameter_pixels=equivalent_diameter(r.area), touches_edge_band=r.label in touching)
        for r in regionprops(labels)
    ]


def run_grid(image: np.ndarray, config: dict[str, Any]) -> dict[str, np.ndarray]:
    """The configured threshold and watershed grid, exactly as experiment_runner applies it."""
    out: dict[str, np.ndarray] = {}
    for entry in config["threshold_grid"]:
        entry = dict(entry)
        config_id = entry.pop("id")
        mask, _ = threshold_segmentation(image, **entry)
        _, labels, _ = candidate_region_statistics(mask, very_small_area=config["very_small_area_pixels"])
        out[config_id] = labels
    for entry in config["watershed_grid"]:
        entry = dict(entry)
        config_id = entry.pop("id")
        labels, _ = marker_controlled_watershed(image, **entry)
        _, cleaned, _ = candidate_region_statistics(labels, very_small_area=config["very_small_area_pixels"])
        out[config_id] = cleaned
    return out


def run_refinement(image: np.ndarray) -> dict[str, Any]:
    """Legacy full-field watershed and the nominal marker-refined partition (+ weak-boundary merge)."""
    legacy_sigma, legacy_depth, legacy_distance = REFERENCE
    sigma, depth, distance = COMBINATION
    legacy, _, _ = watershed_with_markers(gradient_relief(image, legacy_sigma), depth=legacy_depth, min_distance=legacy_distance)
    relief = gradient_relief(image, sigma)
    refined, retained, raw = watershed_with_markers(relief, depth=depth, min_distance=distance)
    merged, accepted = merge_weak_boundaries(refined, relief, threshold=MERGE_THRESHOLD, min_contacts=MERGE_CONTACTS)
    return dict(legacy=legacy, refined=refined, merged=merged, raw_markers=len(raw), retained_markers=len(retained), accepted_merges=len(accepted))


def count_regions(labels: np.ndarray) -> int:
    """Number of distinct positive labels. Marker partitions keep non-contiguous marker ids,
    so ``labels.max()`` would count raw markers, not regions."""
    return int(np.unique(labels[labels > 0]).size)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def run(root: Path, config_path: Path, output: Path, channels: list[str], source_note: dict[str, Any]) -> None:
    config = load_config(config_path)
    output.mkdir(parents=True, exist_ok=False)  # never overwrite
    diag, areas, marker_rows, inputs = [], [], [], []
    for channel in channels:
        modality, token = CHANNEL_SOURCES[channel]
        slug = channel.replace(" ", "_")
        for material in config["materials"]:
            for position in config["positions"]:
                path = find_channel_file(root, material, position, modality, token)
                image = tifffile.imread(path)
                if tuple(image.shape) != tuple(config["expected_shape"]):
                    raise ValueError(f"{path.name}: shape {image.shape}")
                inputs.append(dict(channel=channel, material=material, position=position, file=str(path.relative_to(root)), sha256=sha256_file(path)))
                base = dict(channel=channel, material=material, position=position)
                stem = f"{material}_{position.replace(' ', '_')}"
                for config_id, labels in run_grid(image, config).items():
                    (output / "masks" / slug).mkdir(parents=True, exist_ok=True)
                    tifffile.imwrite(output / "masks" / slug / f"{stem}_{config_id}.tiff", labels.astype(np.uint16))
                    stats, _, _ = candidate_region_statistics(labels, very_small_area=config["very_small_area_pixels"])
                    diag.append({**base, "config_id": config_id, **stats})
                    areas.extend({**base, "config_id": config_id, **row} for row in region_rows(labels))
                result = run_refinement(image)
                (output / "partitions" / slug).mkdir(parents=True, exist_ok=True)
                for name in ("legacy", "refined", "merged"):
                    tifffile.imwrite(output / "partitions" / slug / f"{stem}_{name}.tiff", result[name].astype(np.uint32))
                    areas.extend({**base, "config_id": f"marker_{name}", **row} for row in region_rows(result[name]))
                counts = {name: count_regions(result[name]) for name in ("legacy", "refined", "merged")}
                # every region of the refined partition grows from exactly one retained marker
                assert counts["refined"] == result["retained_markers"], (channel, material, position, counts, result["retained_markers"])
                marker_rows.append({**base, "legacy_regions": counts["legacy"], "raw_markers": result["raw_markers"],
                                    "retained_markers": result["retained_markers"], "refined_regions": counts["refined"],
                                    "merged_regions": counts["merged"], "accepted_merges": result["accepted_merges"]})
    tables = output / "tables"
    tables.mkdir()
    pd.DataFrame(diag).to_csv(tables / "segmentation_diagnostics.csv", index=False)
    pd.DataFrame(areas).to_csv(tables / "region_areas.csv", index=False)
    pd.DataFrame(marker_rows).to_csv(tables / "marker_refinement_counts.csv", index=False)
    manifest = dict(
        purpose="candidate morphological regions in pixels; not validated grains",
        config=str(config_path),
        config_sha256=sha256_file(config_path),
        legacy_refinement=REFERENCE,
        nominal_refinement=COMBINATION,
        merge=dict(threshold=MERGE_THRESHOLD, min_contacts=MERGE_CONTACTS),
        edge_band_pixels=EDGE_BAND,
        channels=channels,
        source=source_note,
        inputs=inputs,
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hackathon-root", type=Path, required=True, help="folder with <Material>/Position N/{SDM,PFM}/")
    parser.add_argument("--config", type=Path, default=Path("configs/phase3b_baseline_config.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True, help="must not exist")
    parser.add_argument("--channels", nargs="+", default=list(CHANNEL_SOURCES), choices=list(CHANNEL_SOURCES))
    parser.add_argument("--source-commit", default="", help="organizer commit the inputs came from (recorded in the manifest)")
    args = parser.parse_args()
    run(args.hackathon_root.resolve(), args.config.resolve(), args.output_dir.resolve(), args.channels, dict(commit=args.source_commit))


if __name__ == "__main__":
    main()
