"""Compare the sealed blind table with the twist angles measured by the authors (post-seal only).

Refuses to run if real_predictions.csv does not match the sealed hash. Angles come from the original dataset
meta.json (`twist_angle_deg`) when present, otherwise from results/real/released_angles.json (the values returned by
the sealing tool). Controls: the grid-centre guess and a uniform guess over the six theta nodes; an angle outside the
grid (1.00-1.10) can at best be approached to the nearest edge.

    python scripts/real_compare_measured.py      # -> results/real/measured_comparison.json
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cascade_hunters.io import data_dir

rel = json.loads(Path("results/real/released_angles.json").read_text())
sha = hashlib.sha256(Path("real_predictions.csv").read_bytes()).hexdigest()
assert sha == rel["receipt"]["sha256"], "real_predictions.csv differs from the sealed table"
grid = np.round(np.arange(1.00, 1.1001, 0.02), 2)
fit = json.loads(Path("results/real/blind_fit.json").read_text())["panels"]
rows = []
for r in csv.DictReader(open("real_predictions.csv")):
    key = f"{r['dataset']}/{r['panel']}"
    meta = json.loads((data_dir() / "experiment" / r["dataset"] / "meta.json").read_text())
    angle = meta.get("panels", {}).get(r["panel"], {}).get("twist_angle_deg", meta.get("twist_angle_deg"))
    angle = float(rel["twist_angle_deg"][key] if angle is None else angle)
    th, sg = float(r["theta"]), float(r["theta_sigma"])
    best = fit[key]["primary"]["best"][0]
    rows.append(dict(panel=key, measured=angle, blind_theta=th, sigma=sg, error=th - angle, z=(th - angle) / sg,
                     within_2sigma=bool(abs(th - angle) <= 2 * sg), best_grid_theta=best, best_grid_error=best - angle,
                     measured_inside_grid=bool(grid[0] <= angle <= grid[-1]),
                     smallest_error_reachable_on_grid=float(np.min(np.abs(grid - angle))),
                     centre_guess_error=1.05 - angle, uniform_guess_mean_abs_error=float(np.mean(np.abs(grid - angle))),
                     fixed_calibration_theta=fit[key]["fixed_calibration"]["mean"][0],
                     baseline_theta=fit[key].get("baseline_nominal", {}).get("theta")))
mae = lambda k: float(np.mean([abs(r[k]) for r in rows]))
by_dev = {}
for r in rows:
    by_dev.setdefault(r["panel"].split("/")[0], []).append(r)
summary = dict(
    n_panels=len(rows), n_devices=len(by_dev), sealed_sha256=sha, locked_at=rel["receipt"]["locked_at"],
    mean_abs_error=dict(blind_fit=mae("error"), best_grid_cascade=mae("best_grid_error"), centre_guess_1p05=mae("centre_guess_error"),
                        uniform_grid_guess=float(np.mean([r["uniform_guess_mean_abs_error"] for r in rows])),
                        fixed_calibration=float(np.mean([abs(r["fixed_calibration_theta"] - r["measured"]) for r in rows])),
                        official_baseline_nominal=float(np.mean([abs(r["baseline_theta"] - r["measured"]) for r in rows]))),
    coverage_2sigma=float(np.mean([r["within_2sigma"] for r in rows])),
    device_means={d: dict(measured=v[0]["measured"], blind_mean=float(np.mean([x["blind_theta"] for x in v])),
                          scan_difference=float(v[0]["blind_theta"] - v[1]["blind_theta"]),
                          scan_difference_in_combined_sigma=float(abs(v[0]["blind_theta"] - v[1]["blind_theta"])
                                                                  / np.hypot(v[0]["sigma"], v[1]["sigma"]))) for d, v in by_dev.items()},
    ordering_of_devices_correct=bool((np.mean([x["blind_theta"] for x in by_dev["oh2021"]]) >
                                      np.mean([x["blind_theta"] for x in by_dev["wong2020"]])) ==
                                     (by_dev["oh2021"][0]["measured"] > by_dev["wong2020"][0]["measured"])),
    caveat="Two devices only; scans of one device are not independent. The Oh angle (1.13) lies outside the theory grid.")
Path("results/real/measured_comparison.json").write_text(json.dumps(dict(rows=rows, summary=summary), indent=1))
for r in rows:
    print(f"{r['panel']:26s} measured {r['measured']:.2f}  blind {r['blind_theta']:.4f} +- {r['sigma']:.4f}  error {r['error']:+.4f} "
          f"(z {r['z']:+.2f})  best-grid {r['best_grid_theta']:.2f}  fixed-cal {r['fixed_calibration_theta']:.3f}  baseline {r['baseline_theta']}")
print(json.dumps(summary, indent=1))
