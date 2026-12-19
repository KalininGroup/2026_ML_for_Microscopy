"""Ablation of the 2D evidence: how clearly does each channel single out the right position?

For every high-mag tomogram, runs the FFT position search (angle near the shared value) on each
channel and on fused channels, and measures, against the joint-fit position as reference:
  dist_px    distance of the best peak from the reference (low-mag pixels; 1 px = 4 nm)
  z_true     height of the reference peak in units of the map's spread
  margin_z   reference peak minus the best peak > --exclude px away (in the same units);
             > 0 means the reference position wins, and by how much
For tomograms without a trusted reference (unreliable) it lists the top peaks instead.

Example:
    python scripts/ablation_2d.py --low medium.mrc --high "high/*.mrc" \
        --joint results/joint_isonet/results.json --out results/ablation_2d.csv
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from hackathon_alignment.align import downsample, voxel_size_zyx
from hackathon_alignment.channels import CHANNELS, channel_map, evaluate_map, fuse, project
from hackathon_alignment.utils import get_mrc_stack


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--low", required=True)
    p.add_argument("--high", required=True, nargs="+")
    p.add_argument("--joint", required=True, help="joint-fit results.json (reference positions, reliability)")
    p.add_argument("--out", required=True, help="CSV path")
    p.add_argument("--slab", type=int, nargs=2, default=(0, 50), help="z range of the low-mag slab")
    p.add_argument("--exclude", type=float, default=20.0, help="px; competitors must be this far from the reference")
    p.add_argument("--tol", type=float, default=4.0, help="px; reference peak search radius")
    args = p.parse_args()

    joint = json.loads(Path(args.joint).read_text())
    sp = json.loads((Path(args.joint).parent / "shared_parameters.json").read_text())
    highs = sorted({f for pat in args.high for f in (glob.glob(pat) or [pat])})
    low = get_mrc_stack(args.low)
    v_low = voxel_size_zyx(args.low)

    low2d = {"full": project(low), "slab": project(low, tuple(args.slab))}
    low_ch = {(src, ch): f(img) for src, img in low2d.items() for ch, f in CHANNELS.items()}
    angles = sp["angle"] + np.arange(-1.0, 1.01, 0.5)

    rows = []
    for hp in highs:
        name = Path(hp).stem
        r = joint[name]
        high = np.asarray(get_mrc_stack(hp), np.float32)
        tmpl = downsample(high, voxel_size_zyx(hp) / v_low * sp["rel_scale"])
        t2d = project(tmpl)
        M = np.asarray(r["matrix"])
        ref = (M @ np.r_[(np.asarray(high.shape) - 1) / 2, 1])[1:3]
        trusted = r["reliability"] != "unreliable"

        maps = {}
        for (src, ch), img in low_ch.items():
            cs = channel_map(img, CHANNELS[ch](t2d), angles)
            maps[f"{ch}_{src}"], radius = cs["best_map"], cs["radius"]
        maps["fused_slab"] = fuse([maps["intensity_slab"], maps["membrane_slab"]])
        maps["fused3_slab"] = fuse([maps["intensity_slab"], maps["membrane_slab"], maps["mind_slab"]])
        maps["int_mind_slab"] = fuse([maps["intensity_slab"], maps["mind_slab"]])
        for key, m in maps.items():
            rows.append({"tomogram": name.split("_ts_")[1][:3], "reliability": r["reliability"], "channel": key,
                         **evaluate_map(m, radius, ref if trusted else None, args.exclude, args.tol)})
        print(name, "done", flush=True)

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 220)
    t = df[df.reliability != "unreliable"]
    print("\nmargin_z (reference peak minus best competitor; > 0 = correct, larger = clearer):")
    print(t.pivot(index="tomogram", columns="channel", values="margin_z").round(2).to_string())
    print("\nhits (best peak within 4 px of reference) per channel:")
    print((t.assign(hit=t.dist_px <= args.tol).groupby("channel").hit.sum()).to_string())
    print("\nunreliable tomograms, best peak (y, x) per channel:")
    u = df[df.reliability == "unreliable"]
    print(u.pivot(index="tomogram", columns="channel", values=["best_y", "best_x"]).round(0).to_string())


if __name__ == "__main__":
    main()
