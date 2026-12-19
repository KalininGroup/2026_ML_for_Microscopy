"""Detector recall + thin-tube width calibration from simulator-labelled frames
.

Runs the agent's acquisition on the *training* specimens, matches each
paired-wall detection to the nearest ground-truth tube (via temtwin's Truth
API), and measures:

  * recall of true tubes that fall in high-magnification fields, by diameter bin;
  * the width bias (measured apparent diameter - true outer diameter), by
    diameter bin, including the thin (2-4 nm) tubes the legacy +1.6 nm offset
    never covered.

Writes ``output/results_data/detector_calibration.json`` and a fitted
piecewise width correction to ``solution/results/width_calibration.json``.

Run (needs a built temtwin and the dataset):
    python3 archive_code/detector_calibration.py --cnt-data ~/repositories/cab-ucf/tem_cnt_data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "solution"))

from measure import measure                       # noqa: E402
import agent as A                                  # noqa: E402

NM = 1e9


def run_specimen(path, n, seed, frames):
    """Survey then image targets (like the agent); match detections to view-local truth.

    Returns (pairs, in_field) where ``pairs`` is a list of (measured_d_nm,
    true_outer_nm) and ``in_field`` is a list of true outer diameters (nm) that
    fell inside an imaged high-mag frame (the recall denominator).  Mirrors the
    real workflow: a low-mag survey nominates targets, then the balanced
    high-mag optics image each target.  Ground truth is queried per frame for
    the exact view rectangle (stage + image shift +/- half span), which avoids
    fragile global coordinate reconstruction.
    """
    import temtwin
    from measure import scout_targets
    spec = path.read_text()
    scope, truth = temtwin.open(f"{path.parent.name}-{path.stem}",
                                samples=[spec], n=n, seed=seed)
    positions = A.fields(seed, frames, 1.45e-6)
    targets = []
    pairs, in_field = [], []
    n_fields = 0
    for _ in range(frames):
        if targets:
            offset = targets.pop(0)
            frame = A.acquire(scope, None, A.BALANCED, offset)
            n_fields += 1
            span = frame.data.shape[0] * frame.dx       # metres
            sx = frame.console.get("obs.stage_x", 0.0) + offset[0]
            sy = frame.console.get("obs.stage_y", 0.0) + offset[1]
            h = span / 2
            local = truth.tubes(sx - h, sy - h, sx + h, sy + h)
            true_d = sorted({round(t["outer"] * NM, 3) for t in local})
            in_field.extend(t["outer"] * NM for t in local)
            tubes = measure(frame.data, frame.dx * NM, optics=A.BALANCED)
            # Greedy nearest-diameter match within this frame.
            avail = [t["outer"] * NM for t in local]
            for tb in sorted(tubes, key=lambda t: t.diameter_nm):
                if not avail:
                    break
                j = int(np.argmin([abs(tb.diameter_nm - d) for d in avail]))
                if abs(tb.diameter_nm - avail[j]) < 6.0:   # nm; reject wild mismatches
                    pairs.append((tb.diameter_nm, avail.pop(j)))
        else:
            frame = A.acquire(scope, next(positions), A.SURVEY)
            targets = scout_targets(frame.data, frame.dx * NM)[:2]
    return pairs, in_field, n_fields


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cnt-data", type=Path, required=True)
    ap.add_argument("--pixels", type=int, default=384)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--samples", nargs="+")
    args = ap.parse_args()

    paths = sorted((args.cnt_data / "train").glob("S*.toml"),
                   key=lambda p: int(p.stem[1:]))
    if args.samples:
        paths = [p for p in paths if p.stem in args.samples]

    all_pairs, all_infield = [], []
    per_specimen = []
    for p in paths:
        pairs, infield, n_fields = run_specimen(p, args.pixels, args.seed, args.frames)
        all_pairs += pairs
        all_infield += infield
        per_specimen.append({"specimen": p.stem, "n_fields": n_fields,
                             "true_in_field": len(infield), "matched": len(pairs)})
        print(f"{p.stem}: {len(infield)} true in-field, {len(pairs)} matched "
              f"({n_fields} fields)", flush=True)

    all_detected_truth = len(all_pairs)
    # Recall and width bias by diameter bin.
    bins = [(0, 2), (2, 4), (4, 6), (6, 100)]
    recall, bias = {}, {}
    for lo, hi in bins:
        label = f"{lo}-{hi}nm"
        in_bin = [d for d in all_infield if lo <= d < hi]
        matched_bin = [pr for pr in all_pairs if lo <= pr[1] < hi]
        recall[label] = {
            "true_in_field": len(in_bin),
            "matched": len(matched_bin),
            "recall": round(len(matched_bin) / len(in_bin), 3) if in_bin else None,
        }
        if matched_bin:
            diffs = [m - t for m, t in matched_bin]
            bias[label] = {"n": len(diffs),
                           "mean_bias_nm": round(float(np.mean(diffs)), 3),
                           "median_bias_nm": round(float(np.median(diffs)), 3)}
        else:
            bias[label] = {"n": 0, "mean_bias_nm": None, "median_bias_nm": None}

    # Fit a piecewise-linear width correction: knots at bin centres (measured->add).
    knots = []
    for (lo, hi), label in zip(bins, [f"{a}-{b}nm" for a, b in bins]):
        if bias[label]["n"] >= 3 and bias[label]["median_bias_nm"] is not None:
            centre = (lo + min(hi, 10)) / 2
            knots.append([round(centre, 2), round(-bias[label]["median_bias_nm"], 3)])
    knots.sort()

    data_dir = ROOT / "output" / "results_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "description": "Detector recall and width bias by diameter, from simulator-labelled "
                       "training frames (implementation).",
        "frames_per_specimen": args.frames, "seed": args.seed,
        "total_true_in_field": len(all_infield),
        "total_matched": all_detected_truth,
        "overall_recall": round(all_detected_truth / len(all_infield), 3) if all_infield else None,
        "recall_by_diameter": recall,
        "width_bias_by_diameter": bias,
        "per_specimen": per_specimen,
        "fitted_width_correction_knots": knots,
    }
    (data_dir / "detector_calibration.json").write_text(json.dumps(out, indent=2) + "\n")
    cal = {"description": "Piecewise-linear measured->true width correction (add nm), rec 4.",
           "knots_measured_nm_to_add_nm": knots}
    (ROOT / "solution" / "results" / "width_calibration.json").write_text(
        json.dumps(cal, indent=2) + "\n")
    print("\nOverall recall:", out["overall_recall"])
    print("Recall by diameter:", {k: v["recall"] for k, v in recall.items()})
    print("Width bias (median nm):", {k: v["median_bias_nm"] for k, v in bias.items()})
    print("Fitted correction knots:", knots)


if __name__ == "__main__":
    raise SystemExit(main())
