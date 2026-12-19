"""Write the aligned 3D volumes (MRC) and transforms for a set of alignments.

Example:
    python scripts/export_aligned.py --low medium.mrc --high "high/*.mrc" \
        --results results/joint/results.json --out aligned/

Writes into <out>:
  low_in_high_frame/<name>.mrc   low-mag volume on each high-mag grid (open next to the high-mag tomogram)
  high_in_low_frame/<name>.mrc   each high-mag tomogram at low-mag voxel size, cropped, origin set
  mosaic_low_frame.mrc           low-mag volume with all included high-mag tomograms pasted in
  mosaic_labels.mrc              uint8: which tomogram fills each voxel (see transforms.json "label")
  transforms.json                matrices (voxel zyx; Angstrom zyx and xyz), labels, footprint boxes
Tomograms labelled "unreliable" in the results are exported but left out of the mosaic,
unless --mosaic-all is given.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from hackathon_alignment.align import voxel_size_zyx
from hackathon_alignment.export import (
    Mosaic,
    high_in_low_frame,
    low_in_high_frame,
    physical_transform,
    write_mrc,
)
from hackathon_alignment.utils import get_mrc_stack


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--low", required=True)
    p.add_argument("--high", required=True, nargs="+")
    p.add_argument("--results", required=True, help="results.json from run_alignment.py or run_joint_fit.py")
    p.add_argument("--out", required=True)
    p.add_argument("--mosaic-all", action="store_true", help="also paste unreliable tomograms into the mosaic")
    p.add_argument("--no-mosaic", action="store_true")
    args = p.parse_args()

    results = json.loads(Path(args.results).read_text())
    highs = sorted({f for pat in args.high for f in (glob.glob(pat, recursive=True) or [pat])})
    out = Path(args.out)
    (out / "low_in_high_frame").mkdir(parents=True, exist_ok=True)
    (out / "high_in_low_frame").mkdir(parents=True, exist_ok=True)

    low = np.asarray(get_mrc_stack(args.low), np.float32)
    v_low = voxel_size_zyx(args.low)
    mosaic = None if args.no_mosaic else Mosaic(low)
    meta = {"low_path": args.low, "low_shape": list(low.shape), "low_voxel_A_zyx": v_low.tolist(), "tomograms": {}}

    for i, hp in enumerate(highs, start=1):
        name = Path(hp).stem
        if name not in results:
            print(f"skip {name}: not in results")
            continue
        r = results[name]
        M = np.asarray(r["matrix"], float)
        high = np.asarray(get_mrc_stack(hp), np.float32)
        v_high = voxel_size_zyx(hp)

        write_mrc(out / "low_in_high_frame" / f"{name}.mrc", low_in_high_frame(low, high.shape, M), v_high)
        crop, start = high_in_low_frame(high, M, low.shape)
        origin_xyz = (start * v_low)[::-1]
        write_mrc(out / "high_in_low_frame" / f"{name}.mrc",
                  np.nan_to_num(crop, nan=float(np.nanmean(crop))), v_low, origin_xyz)

        reliability = r.get("reliability", "n/a")
        in_mosaic = mosaic is not None and (args.mosaic_all or reliability != "unreliable")
        if in_mosaic:
            mosaic.add(crop, start, i)
        meta["tomograms"][name] = {
            "label": i, "high_path": hp, "high_shape": list(high.shape), "high_voxel_A_zyx": v_high.tolist(),
            "reliability": reliability, "in_mosaic": in_mosaic,
            "voxel_zyx_high_to_low": M.tolist(), "voxel_zyx_low_to_high": np.linalg.inv(M).tolist(),
            **physical_transform(M, v_high, v_low),
            "footprint_start_low_zyx": start.tolist(), "footprint_shape_low_zyx": list(crop.shape),
        }
        print(f"{i:2d} {name}: footprint start {start.tolist()} shape {list(crop.shape)} "
              f"[{reliability}{', in mosaic' if in_mosaic else ''}]", flush=True)

    if mosaic is not None:
        write_mrc(out / "mosaic_low_frame.mrc", mosaic.result(), v_low)
        write_mrc(out / "mosaic_labels.mrc", mosaic.labels, v_low)
    (out / "transforms.json").write_text(json.dumps(meta, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
