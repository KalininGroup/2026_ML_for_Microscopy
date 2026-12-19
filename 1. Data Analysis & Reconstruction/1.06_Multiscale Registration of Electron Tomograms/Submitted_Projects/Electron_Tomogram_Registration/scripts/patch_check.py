"""Patch-agreement check on joint-fit results (placements unchanged; see patch_check.py).

    python scripts/patch_check.py --low medium.mrc --results results/joint_final_isonet/results.json \
        --high "data/high_isonet/*.mrc" --out results/patch_check/isonet.json

For every fit: per-patch best local shift at the fitted pose, their disagreement (nm) and the
label after the check (reliable -> uncertain if the patches disagree by more than 4 nm).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from hackathon_alignment.align import voxel_size_zyx
from hackathon_alignment.patch_check import AGREE_TOL_NM, agreement, apply_patch_check, patch_shifts
from hackathon_alignment.utils import get_mrc_stack


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--low", required=True)
    p.add_argument("--results", required=True, nargs="+")
    p.add_argument("--high", required=True, nargs="+", help="high-mag files or globs (matched by file name)")
    p.add_argument("--radius", type=int, default=3)
    p.add_argument("--tol-nm", type=float, default=AGREE_TOL_NM)
    p.add_argument("--only", nargs="*", help="tomogram names (substring match)")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    results = {}
    for f in a.results:
        results |= json.loads(Path(f).read_text())
    highs = {Path(h).stem: h for pat in a.high for h in (glob.glob(pat) or [pat])}
    low = np.asarray(get_mrc_stack(a.low), np.float32)
    v_low = voxel_size_zyx(a.low)
    voxel_nm = float(v_low[1]) / 10.0
    out = {}
    for name, d in sorted(results.items()):
        if a.only and not any(s in name for s in a.only):
            continue
        if name not in highs:
            print("skip (no high-mag file):", name)
            continue
        high = np.asarray(get_mrc_stack(highs[name]), np.float32)
        res = patch_shifts(low, high, d["matrix"], voxel_size_zyx(highs[name]) / v_low, radius=a.radius)
        ag = agreement(res, voxel_nm)
        lab = d["reliability"]
        lab2 = apply_patch_check(lab, ag, a.tol_nm)
        out[name] = {"label": lab, "label_checked": lab2, **ag, "vs_reference_nm": d.get("vs_reference_nm"),
                     "learned_agree": d.get("learned_agree"), "patches": res["patches"]}
        ref = d.get("vs_reference_nm")
        print(f"{name}: {lab:>10} -> {lab2:<10} disagreement {ag['disagreement_nm']:.2f} nm "
              f"(z {ag.get('disagreement_z_nm', float('nan')):.2f}), mean shift {ag['mean_shift_nm']}, "
              f"{ag['n_patches']} patches ({ag.get('n_at_edge', 0)} at edge)"
              + (f", true/ref error {ref:.1f} nm" if isinstance(ref, (int, float)) else ""), flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
