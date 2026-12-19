"""Phase 4: score the reconstruction on simulated scans, where the truth is known.

    .\\py.cmd scripts\\phase4_reconstruction_eval.py            # 32 scans, about 8 min

The public scans come without the true surface, so the surface estimate can only be
checked on scans we simulate ourselves (organizers' simulator, their tip sampler,
confounders and line rates; 6 analytic scene types plus our 4 look-alike types).
Each scan is streamed through CombinedDetector exactly as in scoring; finalize() gives
the radius per line and the surface, which are scored with the organizers' metrics.py:

    surface RMSE  lines from the true onset to the end, one constant removed
    radius RMSE   classes 1-2 only, lines from the true onset to the end

Compared with: the organizers' default for a detector without reconstruction (mean of
trace and retrace, nominal radius), the organizers' baseline detector (which has its own
reconstruction), levelling only, and our erosion with the TRUE radius (what a perfect
radius estimate would give).
Writes results/phase4_reconstruction.md and .json.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.detectors import CombinedDetector
from tipdet.reconstruct import combine_channels, flatten, reconstruct_surface
from tipdet.scenes import EXTRA_KINDS, extra_surface
from evaluation import harness, metrics
from evaluation.baseline import BaselineDetector
from simulator.surfaces import SURFACE_KINDS, generate_surface
from simulator.tips import CLASSES, radius_per_line, sample_tip_schedule
from simulator.twin import sample_confounders, sample_line_rate_hz, simulate_scan

KINDS = (*SURFACE_KINDS, *EXTRA_KINDS)
SEED = 4242


def one_scan(k):
    rng = np.random.default_rng([SEED, k])
    cls = 1 + k % 4
    pixel = (1.0, 5.0)[(k // 4) % 2]
    kind = KINDS[int(rng.integers(len(KINDS)))]
    seeds = [int(s) for s in rng.integers(0, 2 ** 62, size=4)]
    make = generate_surface if kind in SURFACE_KINDS else extra_surface
    surface = make(kind, seed=seeds[0], shape=(1024, 1024), pixel_size_nm=pixel)
    schedule, meta = sample_tip_schedule(CLASSES[cls], seed=seeds[1], pixel_size_nm=pixel, n_lines=1024)
    onset = int(meta["onset_line"])
    scan = simulate_scan(surface, schedule, pixel, seed=seeds[3], confounders=sample_confounders(seeds[2]),
                         line_rate_hz=sample_line_rate_hz(seeds[3], pixel))
    trace, retrace = scan["height_trace"], scan["height_retrace"]
    info = {"scan_id": f"sim_{k:03d}", "pixel_size_nm": pixel, "n_lines": 1024, "n_columns": 1024,
            "nominal_R0_nm": 2.0, "nominal_alpha_deg": 15.0}
    result = harness.run_scan(CombinedDetector, trace, retrace, info)
    baseline = harness.run_scan(BaselineDetector, trace, retrace, info)["outputs"]
    hits = np.flatnonzero(result["p_deg"] > 0.5)
    true_radius = radius_per_line(schedule).astype(np.float64)
    row = {"k": k, "class": cls, "kind": kind, "pixel": pixel, "onset": onset,
           "alarm": int(hits[0]) if hits.size else -1, "true_final_radius": float(true_radius[-1]),
           "surface_default": metrics.surface_rmse(0.5 * (trace + retrace), surface, onset),
           "surface_baseline": metrics.surface_rmse(baseline["surface"], surface, onset),
           "surface_levelled": metrics.surface_rmse(flatten(combine_channels(trace, retrace)), surface, onset),
           "surface_ours": metrics.surface_rmse(result["outputs"]["surface"], surface, onset),
           "surface_true_radius": metrics.surface_rmse(reconstruct_surface(trace, retrace, true_radius, pixel),
                                                       surface, onset)}
    if cls in metrics.RADIUS_CLASSES:
        row["radius_default"] = metrics.radius_rmse(np.full(1024, 2.0), true_radius, onset)
        row["radius_baseline"] = metrics.radius_rmse(baseline["tip_radius_per_line"], true_radius, onset)
        row["radius_ours"] = metrics.radius_rmse(result["outputs"]["tip_radius_per_line"], true_radius, onset)
        both = np.sqrt(np.asarray(baseline["tip_radius_per_line"], dtype=np.float64)
                       * np.asarray(result["outputs"]["tip_radius_per_line"], dtype=np.float64))
        row["radius_geometric_mean"] = metrics.radius_rmse(both, true_radius, onset)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one_scan, range(args.n)))
    (paths.RESULTS / "phase4_reconstruction.json").write_text(json.dumps(rows, indent=1) + "\n")

    def summary(key, select=lambda r: True):
        values = [r[key] for r in rows if key in r and select(r)]
        return f"{np.mean(values):.2f} / {np.median(values):.2f}" if values else "n/a"

    names = {1: "gradual blunting", 2: "abrupt fracture", 3: "double tip", 4: "debris pickup"}
    text = ["# Phase 4 - reconstruction on simulated scans (truth known)", "",
            f"{args.n} simulated scans, streamed through CombinedDetector. Values are mean / median "
            "RMSE in nm over scans, official formulas. Lower is better.", "",
            "## Surface (all damaged classes)", "",
            "| Scans | No reconstruction (organizers' default) | Organizers' baseline detector | Levelled only | "
            "Ours | Ours with the true radius |",
            "| --- | --- | --- | --- | --- | --- |"]
    for label, select in [("all", lambda r: True)] + [(names[c], lambda r, c=c: r["class"] == c) for c in names]:
        text.append(f"| {label} | {summary('surface_default', select)} | {summary('surface_baseline', select)} | "
                    f"{summary('surface_levelled', select)} | "
                    f"{summary('surface_ours', select)} | {summary('surface_true_radius', select)} |")
    text += ["", "## Tip radius (classes 1-2)", "",
             "| Scans | Nominal 2 nm (organizers' default) | Organizers' baseline detector | Ours | "
             "Geometric mean of the two (not used) |", "| --- | --- | --- | --- | --- |"]
    for label, select in [("classes 1-2", lambda r: True), (names[1], lambda r: r["class"] == 1),
                          (names[2], lambda r: r["class"] == 2)]:
        text.append(f"| {label} | {summary('radius_default', select)} | {summary('radius_baseline', select)} | "
                    f"{summary('radius_ours', select)} | {summary('radius_geometric_mean', select)} |")
    caught = sum(r["alarm"] >= r["onset"] for r in rows)
    text += ["", f"Alarms on these scans: {caught} of {args.n} after the onset, "
             f"{sum(0 <= r['alarm'] < r['onset'] for r in rows)} premature, "
             f"{sum(r['alarm'] < 0 for r in rows)} missed.", ""]
    (paths.RESULTS / "phase4_reconstruction.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
