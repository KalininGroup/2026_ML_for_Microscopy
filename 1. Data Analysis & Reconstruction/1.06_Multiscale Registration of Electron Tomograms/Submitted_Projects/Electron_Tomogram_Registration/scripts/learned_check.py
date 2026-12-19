"""Learned channel as a reliability check (placements unchanged).

For every fit in a joint-fit results.json, score the 2D floor plan with the learned model alone
(same angles, flip and slab as the fit) and compare its best peak with the placed box centre.
The fit may stay "reliable" only if the two agree (within --tol medium voxels); a reliable fit
the learned model disagrees with becomes "uncertain". The check can only demote, never move a
placement.

    python scripts/learned_check.py --low medium.mrc --results results/joint_final_isonet/results.json \
        --high "data/high_isonet/*.mrc" --model results/improvements/learned_synthetic/learned_synthetic.pt \
        --out results/learned_check/isonet.json

--assign file.tsv (path<TAB>model per line) gives each high-mag file its own model (benchmark:
the half-image model that never saw the region).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from hackathon_alignment.align import voxel_size_zyx
from hackathon_alignment.channels import project
from hackathon_alignment.learned import AGREE_TOL_VOX, apply_learned_check, learned_check, load_model
from hackathon_alignment.utils import get_mrc_stack

TOL_VOX = AGREE_TOL_VOX  # 4 medium voxels (16 nm); the hit criterion of learned_channel.py


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--low", required=True)
    p.add_argument("--results", required=True, nargs="+", help="joint-fit results.json file(s)")
    p.add_argument("--high", required=True, nargs="+", help="high-mag files or globs (matched by file name)")
    p.add_argument("--model", help="learned model for every file")
    p.add_argument("--assign", help="TSV: high-mag path, model path (overrides --model per file)")
    p.add_argument("--slab", type=int, nargs=2, default=(0, 50))
    p.add_argument("--tol", type=float, default=TOL_VOX)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    results = {}
    for f in args.results:
        results |= json.loads(Path(f).read_text())
    highs = {Path(h).stem: h for pat in args.high for h in (glob.glob(pat) or [pat])}
    assign = {}
    if args.assign:
        for line in Path(args.assign).read_text().splitlines():
            if line.strip():
                h, m = line.split("\t")
                assign[Path(h).stem] = m
    low = np.asarray(get_mrc_stack(args.low), np.float32)
    L = project(low, tuple(args.slab))
    v_low = voxel_size_zyx(args.low)
    models = {}
    out = {}
    for name, d in sorted(results.items()):
        if name not in highs:
            print("skip (no high-mag file):", name)
            continue
        mp = assign.get(name, args.model)
        if mp not in models:
            models[mp] = load_model(mp)
        high = np.asarray(get_mrc_stack(highs[name]), np.float32)
        chk = learned_check(models[mp], L, high, voxel_size_zyx(highs[name]) / v_low, d["extra"]["prior"],
                            d["flip"], d["matrix"], tol=args.tol)
        out[name] = {"label": d["reliability"], "label_checked": apply_learned_check(d["reliability"], chk),
                     **chk, "model": Path(mp).parent.name, "vs_reference_nm": d.get("vs_reference_nm")}
        peak, placed, dist, lmargin = (np.array(chk["learned_peak_yx"]), np.array(chk["placed_yx"]),
                                       chk["dist_vox"], chk["learned_margin_z"])
        print(f"{name}: {d['reliability']:>10} -> {out[name]['label_checked']:<10} learned peak "
              f"{peak.round(0)} vs placed {placed.round(0)}: {dist:.1f} vox, margin {lmargin:.1f} z")
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
