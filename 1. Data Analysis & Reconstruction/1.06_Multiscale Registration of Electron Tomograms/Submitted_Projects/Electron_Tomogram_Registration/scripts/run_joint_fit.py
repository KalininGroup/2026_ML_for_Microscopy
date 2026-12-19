"""Joint fit: re-align every high-mag tomogram with rotation and scale shared across the set.

All high-mag tomograms were taken with the same microscope settings, so their rotation and
scale relative to the lower-mag tomogram should be (nearly) the same. This script
1. estimates those shared parameters from the confident free fits (run_alignment.py),
   leaving each tomogram out of its own estimate (leave-one-out, so no self-confirmation);
2. re-aligns each tomogram with rotation/scale held near the shared values, which turns
   the problem into a position search over several candidate positions (3D score: patch-robust
   NCC + NGF, both z-scored; patches with more structure count more);
3. reports reliability per tomogram: final NCC, margin over the runner-up position,
   restart stability, and the distance between the free and the joint solution;
4. learned check (needs torch; skipped with a warning without it): the learned model scores
   the floor plan on its own, and a reliable fit whose position it does not confirm (best
   learned peak more than 4 medium voxels away) becomes uncertain. Placements never change.

Example:
    python scripts/run_joint_fit.py --low medium.mrc --high "high/*.mrc" \
        --free-results results/free/results.json --out results/joint
"""

from __future__ import annotations

import argparse
import re
import glob
import json
import time
from pathlib import Path

import numpy as np

from hackathon_alignment.align import (
    align_volumes_constrained,
    corner_distance,
    shared_parameters,
    voxel_size_zyx,
)
from hackathon_alignment.channels import project
from hackathon_alignment.compare import check_correlations_3d
from hackathon_alignment.report import plot_alignment
from hackathon_alignment.utils import get_mrc_stack

# Reliability rule (thresholds stated up front, applied identically to every tomogram)
DEFAULT_CHECK_MODEL = Path(__file__).resolve().parents[1] / "results/improvements/learned_synthetic/learned_synthetic.pt"
MIN_NCC = 0.2  # final 3D NCC on the bandpassed low-mag grid
MIN_MARGIN = 0.03  # NCC gap to the runner-up candidate position (evidence "intensity")
MIN_MARGIN_Z = 4.0  # z-score gap to the runner-up position (evidence "fused"); the 12 placed
#                     tomograms of the IsoNet joint fit have 7.4-22.7, ts_008 has 2.1
MAX_STABILITY_VOX = 1.0  # median restart disagreement, low-mag voxels


def same_tomogram(name: str, results: dict) -> str | None:
    """Key in `results` for the same tilt series as `name` (e.g. ts_007), whatever the
    reconstruction (raw / deconv / IsoNet file names differ)."""
    if name in results:
        return name
    m = re.search(r"ts_\d+", name)
    hits = [k for k in results if m and re.search(rf"{m.group(0)}(?!\d)", k)]
    return hits[0] if len(hits) == 1 else None


def label(d: dict) -> str:
    """Three tests (3D NCC, 2D margin, restart stability), then the learned check: a reliable fit
    the learned model disagrees with (d["learned_check"]["agree"] False) becomes uncertain."""
    min_margin = MIN_MARGIN_Z if d["extra"].get("margin_units") == "z" else MIN_MARGIN
    ok = [d["ncc"] >= MIN_NCC, d["candidate_margin"] >= min_margin,
          d["stability_median_vox"] <= MAX_STABILITY_VOX]
    lab = "reliable" if all(ok) else ("uncertain" if sum(ok) >= 2 else "unreliable")
    chk = d.get("learned_check")
    return "uncertain" if lab == "reliable" and chk is not None and not chk["agree"] else lab


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--low", required=True)
    p.add_argument("--high", required=True, nargs="+")
    p.add_argument("--free-results", required=True, help="results.json from run_alignment.py")
    p.add_argument("--out", required=True)
    p.add_argument("--restarts", type=int, default=4)
    p.add_argument("--candidates", type=int, default=6)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--evidence", choices=["intensity", "fused"], default="intensity",
                   help="choose the position by 3D NCC of candidates (intensity) or by fused 2D evidence")
    p.add_argument("--slab", type=int, nargs=2, default=None, help="low-mag z range for the 2D evidence")
    p.add_argument("--occupied-from", help="results.json whose reliable/uncertain tomograms mark occupied areas "
                   "(fused evidence only; each tomogram ignores its own entry)")
    p.add_argument("--channels", nargs="+", default=["intensity", "membrane", "mind"],
                   help="2D evidence channels to fuse (fused evidence only): intensity membrane mind learned slab "
                        "(slab = multi-slab 2.5D evidence, a depth-bottleneck variant)")
    p.add_argument("--learned-model", default=None,
                   help="trained PairModel (.pt) for the \"learned\" channel (needs torch)")
    p.add_argument("--ngf-weight", type=float, default=None,
                   help="weight w of normalised gradient fields in the 3D objective (1-w) z_NCC + w z_NGF; "
                        "default 0.5 with --evidence fused, 0 (plain NCC) otherwise")
    p.add_argument("--wedge-tilt", type=float, default=None,
                   help="compare the volumes only on the Fourier region a +-tilt series about y measures (deg, e.g. 55)")
    p.add_argument("--optimizer", choices=["powell", "multistart"], default="powell",
                   help="multistart: several coarse Powell starts per candidate, and stability restarts that run "
                        "the same coarse-to-fine schedule as the fit")
    p.add_argument("--starts", type=int, default=6, help="starts per candidate with --optimizer multistart")
    p.add_argument("--outside-weight", type=float, default=0.5,
                   help="weight of the part of the box outside the medium volume in the 3D score "
                        "(0 = left out, as before; 1 = full outside penalty; default 0.5)")
    p.add_argument("--outside-penalty", action="store_true", help="same as --outside-weight 1")
    p.add_argument("--learned-check-model", default=str(DEFAULT_CHECK_MODEL),
                   help="learned model for the reliability check: a reliable fit becomes uncertain if the model's "
                        "own best 2D peak is more than 4 medium voxels from it (needs torch)")
    p.add_argument("--no-learned-check", action="store_true", help="label with the three tests only")
    p.add_argument("--patch-ncc", action=argparse.BooleanOptionalAction, default=True,
                   help="patch-robust NCC in the 3D objective (default on; --no-patch-ncc for plain NCC as before)")
    v = p.add_argument_group("depth-bottleneck variants (tested and dropped; off in the final pipeline)")
    v.add_argument("--spectral-match", action="store_true",
                   help="physics forward model: filter the template with the fitted medium transfer (blur, missing wedge)")
    v.add_argument("--mind3d-weight", type=float, default=0.0, help="add w z_MIND3D to the 3D objective")
    v.add_argument("--membrane3d-weight", type=float, default=0.0,
                   help="add w z of the 3D membrane-surface match to the 3D objective (under test)")
    v.add_argument("--specimen", action="store_true",
                   help="template specimen voxels that land on medium non-specimen count as outside")
    v.add_argument("--joint-high-dirs", nargs="*", default=[],
                   help="folders with other reconstructions of the same tomograms (matched by ts_NNN); "
                        "they are scored at the same pose and averaged (joint registration)")
    p.add_argument("--reference", help="results.json of another run (e.g. the IsoNet joint fit) to compare positions with")
    args = p.parse_args()
    if args.ngf_weight is None:
        args.ngf_weight = 0.5 if args.evidence == "fused" else 0.0

    free = json.loads(Path(args.free_results).read_text())
    reference = json.loads(Path(args.reference).read_text()) if args.reference else {}
    occupied_src = json.loads(Path(args.occupied_from).read_text()) if args.occupied_from else {}
    highs = sorted({f for pat in args.high for f in (glob.glob(pat, recursive=True) or [pat])})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    shared_all = shared_parameters(free)
    print("shared parameters (all confident fits):",
          {k: (round(v, 4) if isinstance(v, float) else v) for k, v in shared_all.items()})
    (out / "shared_parameters.json").write_text(json.dumps(shared_all, indent=2))

    low = np.asarray(get_mrc_stack(args.low), np.float32)
    learned_model = None
    if "learned" in args.channels:
        from hackathon_alignment.learned import load_model

        learned_model = load_model(args.learned_model)
    check_model = None
    if not args.no_learned_check:
        try:
            from hackathon_alignment.learned import load_model

            check_model = load_model(args.learned_check_model)
        except ImportError:
            print("WARNING: torch not installed - learned reliability check skipped; labels use the three "
                  "tests only (pip install -e \".[learned]\" or pass --no-learned-check to silence)")
    low2d_check = project(low, tuple(args.slab) if args.slab else None) if check_model is not None else None
    v_low = voxel_size_zyx(args.low)
    nm = float(v_low[0]) / 10
    print(f"low: {args.low}  shape {low.shape}  voxel {v_low} A  |  {len(highs)} high-mag volumes")

    results, rows = {}, []
    for hp in highs:
        t0 = time.time()
        name = Path(hp).stem
        print(f"\n=== {name}")
        prior = shared_parameters(free, exclude=same_tomogram(name, free))  # leave-one-out
        high = np.asarray(get_mrc_stack(hp), np.float32)
        extra_highs = []
        tsm = re.search(r"ts_\d+", name)
        for jd in args.joint_high_dirs:
            hits = [f for f in sorted(glob.glob(f"{jd}/*.mrc")) if tsm and re.search(rf"{tsm.group(0)}(?!\d)", Path(f).name)]
            if len(hits) == 1 and Path(hits[0]).resolve() != Path(hp).resolve():
                eh = np.asarray(get_mrc_stack(hits[0]), np.float32)
                if eh.shape == high.shape:
                    extra_highs.append(eh)
                else:
                    print(f"  joint: skipping {hits[0]} (shape {eh.shape} != {high.shape})")
        if args.joint_high_dirs:
            print(f"  joint registration with {len(extra_highs)} other reconstruction(s)")
        own = same_tomogram(name, occupied_src)
        occupied = [(np.asarray(r["matrix"]) @ np.r_[(np.asarray(high.shape) - 1) / 2, 1])[1:3]
                    for k, r in occupied_src.items() if k != own and r.get("reliability") in ("reliable", "uncertain")]
        res = align_volumes_constrained(low, high, voxel_size_zyx(hp) / v_low, prior,
                                        n_candidates=args.candidates, n_restarts=args.restarts,
                                        low_voxel_size_nm=nm, evidence=args.evidence,
                                        slab=tuple(args.slab) if args.slab else None, occupied_yx=occupied,
                                        channels=args.channels, ngf_weight=args.ngf_weight,
                                        wedge_tilt=args.wedge_tilt,
                                        n_starts=args.starts if args.optimizer == "multistart" else 1,
                                        outside_penalty=1.0 if args.outside_penalty else args.outside_weight,
                                        learned_model=learned_model,
                                        restart_continuation=args.optimizer == "multistart",
                                        spectral_match=args.spectral_match, mind3d_weight=args.mind3d_weight, membrane3d_weight=args.membrane3d_weight,
                                        specimen=args.specimen, patch=args.patch_ncc, extra_highs=extra_highs)
        d = res.to_dict()
        d["candidate_margin"] = d["extra"]["candidate_margin"]
        d["ngf_3d"] = d["extra"].get("ngf_3d")
        d["high_path"], d["low_path"], d["seconds"] = hp, args.low, round(time.time() - t0, 1)
        fk = same_tomogram(name, free)
        if fk:
            Mf = np.asarray(free[fk]["matrix"])
            d["free_vs_joint_nm"] = corner_distance(Mf, res.matrix, high.shape) * nm
            d["free_was_confident"] = fk in shared_all["used"]
        rk = same_tomogram(name, reference)
        if rk:
            d["vs_reference_nm"] = corner_distance(np.asarray(reference[rk]["matrix"]), res.matrix, high.shape) * nm
            d["reference_reliability"] = reference[rk].get("reliability")
        ss, diff = check_correlations_3d(low.copy(), (high.copy(), res.matrix))
        d["organiser_ssim"], d["organiser_diff"] = float(ss), float(diff)
        d["learned_check"] = None
        if check_model is not None:
            from hackathon_alignment.learned import learned_check

            d["learned_check"] = learned_check(check_model, low2d_check, high, voxel_size_zyx(hp) / v_low,
                                               d["extra"]["prior"], d["flip"], d["matrix"])
        d["reliability"] = label(d)
        print(f"  organiser SSIM {ss:.4f} | free vs joint {d.get('free_vs_joint_nm', np.nan):.1f} nm "
              f"| {d['reliability']}")
        if not args.no_plots:
            plot_alignment(low, high, res.matrix, out / f"{name}.png",
                           title=f"{name}  joint fit  NCC {res.ncc:.3f}  margin "
                                 f"{d['candidate_margin']:.3f}  [{d['reliability']}]")
        results[name] = d
        d["learned_agree"] = d["learned_check"]["agree"] if d["learned_check"] else None
        d["learned_dist_vox"] = d["learned_check"]["dist_vox"] if d["learned_check"] else None
        rows.append({"name": name} | {k: d.get(k) for k in (
            "reliability", "ncc", "ngf_3d", "candidate_margin", "stability_median_nm", "converged_fraction",
            "learned_agree", "learned_dist_vox", "organiser_ssim", "free_vs_joint_nm", "free_was_confident", "vs_reference_nm",
            "reference_reliability", "in_plane_angle_deg",
            "tilt_y_deg", "tilt_x_deg", "relative_scale", "seconds")})
        (out / "results.json").write_text(json.dumps(results, indent=2))

    import pandas as pd

    df = pd.DataFrame(rows).set_index("name")
    df.to_csv(out / "summary.csv")
    print("\n", df.round(3).to_string())
    print("\n", df["reliability"].value_counts().to_string())


if __name__ == "__main__":
    main()
