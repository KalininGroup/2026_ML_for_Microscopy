"""For every field with BSD quadrants and AFM: place the AFM map from the stored scan coordinates,
test the placement with slope physics, and compare the saved BSD height with AFM before and after.

Run:  python scripts/register_fields.py data/raw [--out outputs/register_fields.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from corrscope import register

FIELDS = {
    "brass": {"dir": "*/*/data/Brass/SEM_BSD_AFM", "quadrants": "bsd_{q}.tif", "q": ["NE", "NW", "SE", "SW"],
              "afm": ["afm_height_trace_processed.tif", "afm_height_retrace_processed.tif"],
              "saved_height": "height_shape_from_shading_processed.tif"},
    "polymer_fine": {"dir": "*/*/data/Polymer/fine_area/SEM_BSD_AFM", "quadrants": "bsd_{q}.tif", "q": ["ne", "nw", "se", "sw"],
                     "afm": ["afm_topography_trace_processed.tif", "afm_topography_retrace_processed.tif"],
                     "saved_height": "bsd_height_shape_from_shading.tif"},
    "polymer_broad": {"dir": "*/*/data/Polymer/broad_area/SEM_BSD_AFM", "quadrants": "bsd_{q}_broad.tif", "q": ["ne", "nw", "se", "sw"],
                      "afm": ["afm_topography_trace.tif", "afm_topography_retrace.tif"],
                      "saved_height": "bsd_height_broad.tif"},
}


def extent(sidecar: Path) -> dict:
    """The first xStart/xEnd/yStart/yEnd block found anywhere in a sidecar."""
    def walk(o):
        if isinstance(o, dict):
            if all(k in o for k in ("xStart", "xEnd", "yStart", "yEnd")):
                return {k: float(o[k]) for k in ("xStart", "xEnd", "yStart", "yEnd")}
            for v in o.values():
                found = walk(v)
                if found:
                    return found
        return None
    found = walk(json.loads(sidecar.read_text()))
    if not found:
        raise KeyError(f"no scan coordinates in {sidecar}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/register_fields.json"))
    parser.add_argument("--max-shift", type=int, default=60, help="in bins of 4 SEM pixels")
    args = parser.parse_args()
    result: dict = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name, spec in FIELDS.items():
        folder = next(iter(sorted(args.raw.glob(spec["dir"]))), None)
        if folder is None:
            result[name] = {"error": "folder not found"}
            continue
        quad = {q.upper(): tifffile.imread(folder / spec["quadrants"].format(q=q)).astype(float) for q in spec["q"]}
        first = folder / spec["quadrants"].format(q=spec["q"][0])
        sem_extent = extent(first.with_suffix(".json"))
        saved = tifffile.imread(folder / spec["saved_height"]).astype(float)
        sem_shape = next(iter(quad.values())).shape
        rows = {"sem_extent_um": sem_extent, "sem_pixel_um": round((sem_extent["xEnd"] - sem_extent["xStart"]) / sem_shape[1], 5)}
        for afm_file in spec["afm"]:
            afm = tifffile.imread(folder / afm_file).astype(float)
            afm_extent = extent((folder / afm_file).with_suffix(".json"))
            placed = register.place(afm, afm_extent, sem_shape, sem_extent)
            search = register.slope_shift_search(placed, quad, step=4, max_shift=args.max_shift)
            np.save(args.out.with_name(f"r2map_{name}_{Path(afm_file).stem}.npy"), search.pop("r2_map"))
            dy, dx = search["best_shift_dy_dx_px"]
            rows[afm_file] = {
                "afm_extent_um": afm_extent,
                "slope_search": search,
                "saved_height_vs_afm_nominal": register.height_agreement(saved, placed),
                "saved_height_vs_afm_shifted": register.height_agreement(saved, register.shift_map(placed, dy, dx)),
            }
        result[name] = rows
        print(name, json.dumps(rows, indent=1), flush=True)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
