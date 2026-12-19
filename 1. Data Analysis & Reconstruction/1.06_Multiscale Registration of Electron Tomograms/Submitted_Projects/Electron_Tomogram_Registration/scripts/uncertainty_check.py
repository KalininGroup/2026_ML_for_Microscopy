"""Curvature (Laplace) error bar for each fit in joint-fit results (placements unchanged; see
src/hackathon_alignment/uncertainty.py).

    python scripts/uncertainty_check.py --low medium.mrc --results results/joint_final_isonet/results.json \
        --high "data/high_isonet/*.mrc" --out results/uncertainty/isonet.json

Writes per fit: the Hessian of the 3D objective (step units), its eigenvalues, and the 90%
worst-corner error bar at temperature T = 1 (it scales as sqrt(T); T is calibrated afterwards on
the standard benchmark by scripts/analyse_uncertainty.py).
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

from hackathon_alignment.align import voxel_size_zyx
from hackathon_alignment.uncertainty import STEPS, corner_error_p90, hessian, setup
from hackathon_alignment.utils import get_mrc_stack


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--low", required=True)
    p.add_argument("--results", required=True, nargs="+")
    p.add_argument("--high", required=True, nargs="+")
    p.add_argument("--only", nargs="*")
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
        e = d["extra"]
        if "objective_calibration" not in e:
            print("skip (no calibration):", name)
            continue
        t0 = time.time()
        high = np.asarray(get_mrc_stack(highs[name]), np.float32)
        S = setup(low, high, d["matrix"], voxel_size_zyx(highs[name]) / v_low)
        H, f0, g = hessian(S, e["objective_calibration"], float(e.get("outside_penalty") or 0.0))
        w = np.linalg.eigvalsh(-H)
        p90 = corner_error_p90(S, H, 1.0, voxel_nm)
        out[name] = {"label": d["reliability"], "p90_T1_nm": p90, "objective_here": f0,
                     "objective_fit": e.get("objective"), "eig_negH": w.tolist(), "H": H.tolist(),
                     "grad": g.tolist(), "steps": STEPS.tolist(), "vs_reference_nm": d.get("vs_reference_nm"),
                     "stability_nm": d.get("stability_median_nm"), "seconds": time.time() - t0}
        ref = d.get("vs_reference_nm")
        print(f"{name}: {d['reliability']:>10}  J {f0:.2f} (fit {e.get('objective', float('nan')):.2f})  "
              f"min eig {w.min():.3f}  p90(T=1) {p90:.2f} nm"
              + (f"  true/ref {ref:.1f} nm" if isinstance(ref, (int, float)) else "")
              + f"  [{time.time() - t0:.0f} s]", flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
