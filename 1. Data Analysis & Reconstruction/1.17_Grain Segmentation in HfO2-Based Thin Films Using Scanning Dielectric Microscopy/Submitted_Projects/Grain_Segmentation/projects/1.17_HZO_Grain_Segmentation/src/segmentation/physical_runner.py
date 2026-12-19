"""Run the unchanged baseline grid and marker refinement on physical SmartScan values.

The organizers' final upload (snapshot f4c949c) stores both scan directions and
an Error Signal channel for every scan. Its embedded 8-bit image is a display
preview (for Z Height the XEI display range clips the data). This module reads
the float32 values (tag 50434 x header gain, flipped vertically, see
`src/smartscan_io.py`), converts each image to uint8 by ONE fixed rule
(linear stretch between the 0.5th and 99.5th percentile, clipping at most 1 % of
pixels, recorded per image), and feeds the SAME segmentation functions and
configuration as before. Outputs are candidate morphological regions in pixels
(and nm through the organizer-stated 500 nm / 256 px). They are not validated grains.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile

from ..smartscan_io import read_smartscan
from .evaluation import candidate_region_statistics
from .experiment_runner import load_config
from .marker_pilot import COMBINATION, MERGE_CONTACTS, MERGE_THRESHOLD, REFERENCE
from .multimodal_runner import EDGE_BAND, count_regions, region_rows, run_grid, run_refinement

# label -> (modality folder, file-name token before the direction)
CHANNELS: dict[str, tuple[str, str]] = {
    "SDM Z Height": ("SDM", "Z Height"),
    "SDM Aux4": ("SDM", "Aux4 In"),  # SDM amplitude
    "SDM Aux5": ("SDM", "Aux5 In"),  # SDM phase
    "SDM Error": ("SDM", "Error Signal"),  # amplitude feedback error, um
    "PFM Z Height": ("PFM", "Z Height"),
    "PFM Aux2": ("PFM", "Aux2 In"),  # PFM amplitude
    "PFM Aux3": ("PFM", "Aux3 In"),  # PFM phase
    "PFM Error": ("PFM", "Error Signal"),  # deflection feedback error, nN
}
DIRECTIONS = ("Forward", "Backward")
PERCENTILES = (0.5, 99.5)
NM_PER_PIXEL = 500.0 / 256.0  # organizer statement: 0.5 um scan, 256 px (about 1.95 nm per pixel)


def find_file(root: Path, material: str, position: str, modality: str, token: str, direction: str) -> Path:
    matches = sorted((root / material / position / modality).glob(f"*{token}_{direction}_*.tiff"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one '{token}_{direction}' file in {material}/{position}/{modality}, found {len(matches)}")
    return matches[0]


def to_uint8(values: np.ndarray, percentiles: tuple[float, float] = PERCENTILES) -> tuple[np.ndarray, float]:
    """Linear stretch between two percentiles to 0..255. Returns the image and the clipped fraction."""
    lo, hi = np.percentile(values, percentiles)
    if hi <= lo:
        raise ValueError("constant image")
    scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    clipped = float(np.mean((values < lo) | (values > hi)))
    return np.round(scaled * 255.0).astype(np.uint8), clipped


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root: Path, config_path: Path, output: Path, channels: list[str], directions: tuple[str, ...], source_note: dict[str, Any]) -> None:
    config = load_config(config_path)
    output.mkdir(parents=True, exist_ok=False)  # never overwrite
    diag, areas, marker_rows, inputs = [], [], [], []
    for channel in channels:
        modality, token = CHANNELS[channel]
        for direction in directions:
            slug = f"{channel.replace(' ', '_')}__{direction}"
            for material in config["materials"]:
                for position in config["positions"]:
                    path = find_file(root, material, position, modality, token, direction)
                    scan = read_smartscan(path)
                    if scan.values.shape != tuple(config["expected_shape"]):
                        raise ValueError(f"{path.name}: shape {scan.values.shape}")
                    image, clipped = to_uint8(scan.values)
                    v = scan.values
                    inputs.append(dict(channel=channel, direction=direction, material=material, position=position,
                                       file=str(path.relative_to(root)), sha256=sha256_file(path), unit=scan.unit, gain=scan.gain,
                                       mean=float(v.mean()), std=float(v.std()), min=float(v.min()), max=float(v.max()),
                                       clipped_fraction=clipped, scan_size_x=scan.scan_size_x, scan_size_y=scan.scan_size_y))
                    base = dict(channel=channel, direction=direction, material=material, position=position)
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
                    counts = {n: count_regions(result[n]) for n in ("legacy", "refined", "merged")}
                    assert counts["refined"] == result["retained_markers"]
                    marker_rows.append({**base, "legacy_regions": counts["legacy"], "raw_markers": result["raw_markers"],
                                        "retained_markers": result["retained_markers"], "refined_regions": counts["refined"],
                                        "merged_regions": counts["merged"], "accepted_merges": result["accepted_merges"]})
    tables = output / "tables"
    tables.mkdir()
    pd.DataFrame(diag).to_csv(tables / "segmentation_diagnostics.csv", index=False)
    pd.DataFrame(areas).to_csv(tables / "region_areas.csv", index=False)
    pd.DataFrame(marker_rows).to_csv(tables / "marker_refinement_counts.csv", index=False)
    pd.DataFrame(inputs).to_csv(tables / "input_values.csv", index=False)
    manifest = dict(
        purpose="candidate morphological regions; not validated grains",
        input_rule=f"float32 x gain, flipud, linear stretch between percentiles {PERCENTILES} to uint8",
        nm_per_pixel=NM_PER_PIXEL, nm_per_pixel_basis="organizer statement (0.5 um over 256 px), header unit unlabeled",
        config=str(config_path), config_sha256=sha256_file(config_path),
        legacy_refinement=REFERENCE, nominal_refinement=COMBINATION,
        merge=dict(threshold=MERGE_THRESHOLD, min_contacts=MERGE_CONTACTS), edge_band_pixels=EDGE_BAND,
        channels=channels, directions=list(directions), source=source_note,
        inputs=[{k: i[k] for k in ("channel", "direction", "material", "position", "file", "sha256")} for i in inputs],
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True, help="folder with <Material>/Position N/{SDM,PFM}/")
    p.add_argument("--config", type=Path, default=Path("configs/phase3b_baseline_config.yaml"))
    p.add_argument("--output-dir", type=Path, required=True, help="must not exist")
    p.add_argument("--channels", nargs="+", default=list(CHANNELS), choices=list(CHANNELS))
    p.add_argument("--directions", nargs="+", default=list(DIRECTIONS), choices=list(DIRECTIONS))
    p.add_argument("--source-commit", default="")
    a = p.parse_args()
    run(a.data_root, a.config, a.output_dir, a.channels, tuple(a.directions), {"commit": a.source_commit, "data_root": str(a.data_root)})


if __name__ == "__main__":
    main()
