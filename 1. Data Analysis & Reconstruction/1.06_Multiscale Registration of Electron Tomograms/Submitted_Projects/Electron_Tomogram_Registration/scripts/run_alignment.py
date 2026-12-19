"""Align every higher-mag tomogram to one lower-mag tomogram.

Example:
    python scripts/run_alignment.py \
        --low  data/medium/.../G04_L15_ts_014_40__00Apx_corrected_iter30.mrc \
        --high "data/high/**/reconstruction/G04_L15_ts_*_11__00Apx.mrc" \
        --out  results/high_to_medium

Writes <out>/results.json (matrices + quality numbers), <out>/summary.csv and one
overlay PNG per high-mag tomogram. CPU only.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

from hackathon_alignment.align import align_volumes, voxel_size_zyx
from hackathon_alignment.compare import check_correlations_3d
from hackathon_alignment.report import plot_alignment
from hackathon_alignment.utils import get_mrc_stack


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--low", required=True, help="lower-mag tomogram (.mrc)")
    p.add_argument("--high", required=True, nargs="+", help="higher-mag tomograms (paths or glob patterns)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--angle-step", type=float, default=2.0, help="in-plane search step, degrees")
    p.add_argument("--try-flips", action="store_true", help="also test z- and y-flipped handedness")
    p.add_argument("--coarse-bin", type=int, default=1)
    p.add_argument("--restarts", type=int, default=6, help="perturbed restarts for the stability estimate")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--no-organiser-score", action="store_true")
    args = p.parse_args()

    highs = sorted({f for pat in args.high for f in (glob.glob(pat, recursive=True) or [pat])})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    flips = [(1, 1, 1)] + ([(-1, 1, 1), (1, -1, 1)] if args.try_flips else [])

    low = np.asarray(get_mrc_stack(args.low), np.float32)
    v_low = voxel_size_zyx(args.low)
    print(f"low: {args.low}  shape {low.shape}  voxel {v_low} A  |  {len(highs)} high-mag volumes")

    results, rows = {}, []
    for hp in highs:
        t0 = time.time()
        name = Path(hp).stem
        print(f"\n=== {name}")
        high = np.asarray(get_mrc_stack(hp), np.float32)
        res = align_volumes(
            low, high, voxel_size_zyx(hp) / v_low,
            angles=np.arange(0, 360, args.angle_step), flips=flips, coarse_bin=args.coarse_bin,
            n_restarts=args.restarts, low_voxel_size_nm=float(v_low[0]) / 10,
        )
        d = res.to_dict()
        d["high_path"], d["low_path"], d["seconds"] = hp, args.low, round(time.time() - t0, 1)
        if not args.no_organiser_score:
            ss, diff = check_correlations_3d(low.copy(), (high.copy(), res.matrix))
            d["organiser_ssim"], d["organiser_diff"] = float(ss), float(diff)
            print(f"  organiser SSIM {ss:.4f}")
        if not args.no_plots:
            plot_alignment(low, high, res.matrix, out / f"{name}.png",
                           title=f"{name}  NCC {res.ncc:.3f}  angle {res.in_plane_angle_deg:.1f}°")
        results[name] = d
        rows.append({k: d.get(k) for k in (
            "ncc", "organiser_ssim", "in_plane_angle_deg", "tilt_y_deg", "tilt_x_deg", "relative_scale",
            "coarse_psr", "coarse_angle_contrast", "stability_median_nm", "stability_max_vox",
            "converged_fraction", "seconds")} | {"name": name})
        (out / "results.json").write_text(json.dumps(results, indent=2))  # save as we go

    import pandas as pd

    df = pd.DataFrame(rows).set_index("name")
    df.to_csv(out / "summary.csv")
    print("\n", df.round(3).to_string())


if __name__ == "__main__":
    main()
