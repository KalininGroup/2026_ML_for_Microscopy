"""Build and execute notebooks/FusionScope_pit_and_mechanics.ipynb.

    python scripts/build_notebook.py            # reruns the three analyses inside the notebook (~4 min)
    python scripts/build_notebook.py --no-rerun # only re-checks the saved results

The notebook (i) reruns run_brass_pit.py, run_polymer_mech.py and run_recommendations.py, (ii) recomputes key numbers
independently from the raw files with code that does not call the pipeline functions, and (iii) asserts that the
numbers quoted in REPORT.md match the JSON outputs.
"""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parents[1]
NB = HERE / "notebooks" / "FusionScope_pit_and_mechanics.ipynb"
RERUN = "--no-rerun" not in sys.argv

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# Challenge 1.22 — brass pit chemistry and polymer nanomechanics (reproducible notebook)

This notebook reruns the two investigations and the recommendation script, then checks their headline numbers
**independently** from the raw files. Every value printed here is labelled as one of:
**measured** (computed from the data), **inferred** (a model fitted to the data), **simulated**, **assumed** or
**literature**.

Data: `$FS122_DATA` (default `data/` in the repository); native HDF5 files in `$FS122_DATA/native/`. All three scripts use the fixed random seed 20261217.""")
code(f"""import os, sys, json, hashlib, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd, h5py
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FS122_DATA", str(ROOT / "data"))
os.environ["MPLBACKEND"] = "Agg"
RERUN = {RERUN}
import numpy, scipy, skimage, matplotlib, sklearn, tifffile, xraylib
print(sys.version.split()[0], {{m.__name__: m.__version__ for m in (numpy, scipy, skimage, matplotlib, sklearn, tifffile, h5py)}}, "xraylib", xraylib.__version__)""")
md("## 1. Rerun the analyses\n`run_brass_pit.py` needs `results/brass/cache_core.npz` and `cache_t2.npz` from `run_brass.py` (the baseline pipeline).")
code("""if RERUN:
    for s in ("run_brass_pit.py", "run_polymer_mech.py", "run_recommendations.py"):
        t = time.time()
        r = subprocess.run([sys.executable, str(ROOT / s)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                           env={**os.environ, "PYTHONUTF8": "1"})
        print(f"{s}: exit {r.returncode}, {time.time() - t:.0f} s")
        assert r.returncode == 0, r.stderr[-2000:]
B = json.loads((ROOT / "results/brass_pit/pit_chemistry.json").read_text(encoding="utf-8"))
M = json.loads((ROOT / "results/polymer_mech/mech_summary.json").read_text(encoding="utf-8"))
R = json.loads((ROOT / "results/recommendations/recommendations.json").read_text(encoding="utf-8"))""")

md("## 2. Brass pit — masks were frozen before any chemistry\nThe SHA-256 of the AFM-only masks is recomputed from the saved arrays and compared with the manifest written before the EDS stage.")
code("""fm = np.load(ROOT / "results/brass_pit/frozen_masks.npz")
keys = ["buffer", "floor", "near", "pit", "pit_T_high", "pit_T_low", "pit_bsd", "pit_retrace", "rim", "ring_conv", "wall"]
h = hashlib.sha256()
for k in keys:
    h.update(np.ascontiguousarray(fm[k]).tobytes())
man = json.loads((ROOT / "results/brass_pit/frozen_masks_manifest.json").read_text())
print("recomputed", h.hexdigest()[:12], "manifest", man["sha256_of_masks"][:12])
g = B["pit_geometry_AFM"]
print(f"MEASURED pit: area {g['area_um2']:.1f} µm², {g['length_um']:.2f} x {g['width_um']:.2f} µm, depth p99 {g['depth_p99_nm']:.0f} nm, threshold {g['threshold_nm']:.0f} nm")""")

md("## 3. Brass EDS acquisition — independent check from the raw cube\nCounts must be integers (Poisson model valid); live time and dead time come from the per-pixel metadata.")
code("""from fsw import io
d = io.load_brass()
cube = np.asarray(d["eds_cube"], float)
print("cube", cube.shape, "integer counts:", bool(np.all(cube == np.round(cube))))
print("MEASURED acquisition:", {k: v for k, v in B["eds_acquisition"].items() if not isinstance(v, (list, dict))})
# Poisson dispersion of a flat band: compare variance of 3x3-block differences with the mean
E = np.arange(cube.shape[-1]) * 0.009998
band = cube[..., (E > 10.2) & (E < 14)].sum(-1)
dd = band[1:, :] - band[:-1, :]
print(f"MEASURED dispersion index 10.2-14 keV (neighbour differences, independent estimator): {dd.var() / (2 * band.mean()):.3f}"
      f"  (pipeline: {B['poisson_check_dispersion_index (1 = Poisson)']['cont 10.2-14 keV']:.3f})")""")

md("## 4. Brass pit — decision tables")
code("""pd.set_option("display.max_colwidth", 140)
pt = pd.read_csv(ROOT / "results/brass_pit/placebo_tests.csv")
pt""")
code("""pd.read_csv(ROOT / "results/brass_pit/hypothesis_evidence.csv")[["id", "hypothesis", "verdict"]]""")
code("""mc = pd.DataFrame(B["model_comparison"]["models"]).T
mc[[c for c in mc.columns if c.startswith(("chi2", "dAIC", "akaike"))]]""")
code("""es = pd.read_csv(ROOT / "results/brass_pit/element_screen.csv")
es[["line", "pit_detected", "control_detected", "excess_fraction_of_pit_window", "z", "p_holm (minor lines)", "assessable"]]""")
md("![B04](../results/brass_pit/B04_composition_maps_and_controls.png)\n![B06](../results/brass_pit/B06_cu_zn_and_placebo_nulls.png)\n![B08](../results/brass_pit/B08_absorption_sensitivity_models.png)\n![B09](../results/brass_pit/B09_registration_perturbations.png)")

md("## 5. Polymer — sensitivity bound recomputed from the raw force curves\nIndependent code: a plain `np.polyfit` on the upper 30–90 % of each approach contact branch. Physical bound: d(deflection)/dZ ≤ 1, so S ≤ 1000 / slope (nm/mV).")
code("""f = h5py.File(Path(os.environ["FS122_DATA"]) / "native" / "Hackathon 7.0.fsexp", "r")
A = f["SpectralData/AFM"]
sl = []
for k in sorted(A, key=lambda s: int(s.split("_")[0])):
    r = A[k]["RawPairs_FD"][0]
    x, y = np.asarray(r["x"], float), np.asarray(r["y1"], float)
    ok = np.isfinite(y); x, y = x[ok], y[ok]
    i0 = int(np.argmax(y > y[: len(y) // 2].mean() + 0.3 * (y.max() - y[: len(y) // 2].mean())))
    hi = y.max(); sel = (y > y[i0] ) & (y < y[i0] + 0.9 * (hi - y[i0])) & (np.arange(len(y)) > i0)
    sl.append(abs(np.polyfit(x[sel], y[sel], 1)[0]) if sel.sum() > 5 else np.nan)
sl = np.array(sl)
print("independent approach slopes (mV/µm):", np.round(sl, 1))
print(f"MEASURED bound S <= {1000 / np.nanmax(sl):.2f} nm/mV (pipeline {M['force_curves']['S_upper_bound_nm_per_mV (approach, steepest curve)']:.2f}); "
      f"stored S {M['force_curves']['stored_S_nm_per_mV']:.2f}")""")
code("""pd.read_csv(ROOT / "results/polymer_mech/calibration_availability.csv")""")
code("""dm = pd.read_csv(ROOT / "results/polymer_mech/domains.csv")
print(f"MEASURED {len(dm)} domains; median stiffness ratio {M['domains']['stiffness_ratio_trace_median']:.3f} "
      f"(95% CI {M['domains']['ci95_bootstrap_domains'][0]:.3f}-{M['domains']['ci95_bootstrap_domains'][1]:.3f}); "
      f"topography-controlled {M['topographic_control_domain_level']['controlled_ratio']:.3f}; matched {M['topographic_control_matched_pixels']['matched_ratio_median']:.3f}")
dm.describe().T.head(20)""")
md("![P02](../results/polymer_mech/P02_force_curves_and_S_bound.png)\n![P04](../results/polymer_mech/P04_topography_controls.png)\n![P06](../results/polymer_mech/P06_calibration_uncertainty.png)")

md("## 6. Recommendations and retrospective checks")
code("""pd.DataFrame(R["recommendations"])[["feature", "instrument", "cost", "decision_criteria"]]""")
code("""print(json.dumps(R["curve_vs_fire"], indent=1))
pd.DataFrame(R["eds_resolution_simulation"]["rows"])""")
md("![R01](../results/recommendations/R01_eds_resolution_simulation.png)\n![R02](../results/recommendations/R02_curve_vs_fire_crosscheck.png)")

md("## 7. Numbers quoted in REPORT.md match the JSON\nEach assertion pairs a value as written in the report with its JSON source.")
code("""rp = B["real_pit"]; pl = B["placebo_tests"]; cd = B["cu_decision_primary"]
checks = {
 "pit Cu 64.3 wt%": (rp["measured_wt"], 64.3, 0.05),
 "inpainted expectation 59.9 wt%": (rp["expected_inpaint_wt"], 59.9, 0.05),
 "placebo-corrected +4.2 wt%": (cd["estimate_wt"], 4.2, 0.05),
 "CuKa/ZnKa +0.244": (pl["log_ratio:CuKa/ZnKa"]["real"], 0.244, 0.0005),
 "O excess z 4.5": (pl["log_ratio:O Ka peak/local continuum"]["z"], 4.5, 0.05),
 "S bound 11.79": (M["force_curves"]["S_upper_bound_nm_per_mV (approach, steepest curve)"], 11.79, 0.005),
 "domain ratio 0.267": (M["domains"]["stiffness_ratio_trace_median"], 0.267, 0.0005),
 "controlled ratio 0.295": (M["topographic_control_domain_level"]["controlled_ratio"], 0.295, 0.0005),
 "relief +30.3 nm": (M["domains"]["relief_dH_nm_median"], 30.3, 0.05),
 "adhesion ratio 0.60": (M["domains"]["adhesion_ratio_median"], 0.60, 0.005),
 "Cu CI low 0.8": (cd["ci95_wt"][0], 0.8, 0.05), "Cu CI high 7.7": (cd["ci95_wt"][1], 7.7, 0.05),
 "TOST p 0.94": (cd["tost_p_equivalence_within_margin"], 0.94, 0.005),
 "vs alpha -0.25": (B["cu_decision_vs_alpha_phase"]["difference_wt"], -0.25, 0.005),
 "L/K z -11.9": (pl["log_ratio:L/K"]["z"], -11.9, 0.05),
 "soft/hard z -6.0": (pl["log_ratio:cont soft/hard"]["z"], -6.0, 0.05),
 "placebos 946": (B["placebo_design"]["n_placebo_positions"], 946, 0),
 "M7 weight 0.71": (B["model_comparison"]["models"]["M7 alpha-phase footprint + geometry + O-bearing surface film (H4+H3)"]["akaike_weight_diag"], 0.71, 0.005),
 "M6 full weight 0.95": (B["model_comparison"]["models"]["M6 free Cu/Zn shift + geometry + O-bearing surface film (H5 incl. H3)"]["akaike_weight_full"], 0.95, 0.005),
 "alpha-beta contrast 0.291": (B["model_comparison"]["alpha_minus_beta_log_CuZn_ratio"], 0.291, 0.0005),
 "inpaint range low -1.3": (B["perturbations"]["range_delta_inpaint_wt"][0], -1.3, 0.05),
 "inpaint range high 4.7": (B["perturbations"]["range_delta_inpaint_wt"][1], 4.7, 0.05),
 "S retract 11.48": (M["force_curves"]["S_upper_bound_nm_per_mV (retract, steepest curve)"], 11.48, 0.005),
 "k spread 1.74": (M["spring_constant_estimates_hypothetical"]["spread_factor"], 1.74, 0.005),
 "DMT span 3.1 orders": (M["force_curves"]["hypothetical_E_dmt_span_orders_of_magnitude stiff (matrix-like) curves"], 3.1, 0.05),
 "binomial p 0.0004": (M["curve_map_agreement"]["p_chance_at_least_that_many_on_soft (binomial)"], 0.0004, 0.00005),
 "edge width 0.24": (M["edges"]["transition_10_90_um"], 0.24, 0.005),
 "matched ratio 0.320": (M["topographic_control_matched_pixels"]["matched_ratio_median"], 0.320, 0.0005),
 "matrix topography R2 0.16": (M["matrix_pixel_topography_R2"], 0.16, 0.005),
 "sensitivity low 0.254": (M["sensitivity_range_median_ratio"][0], 0.254, 0.0005),
 "sensitivity high 0.291": (M["sensitivity_range_median_ratio"][1], 0.291, 0.0005),
 "registration 0.033": (M["registration"]["FIRE_topography_to_BSD_height"]["quadratic"]["median_um"], 0.033, 0.0005),
 "R01 now 0.76": ([r for r in R["eds_resolution_simulation"]["rows"] if r["kV"] == 15 and r["pixel_um"] == 0.444][0]["accuracy_within_0.5um_of_boundary"], 0.76, 0.005),
 "R01 0.1um 0.60": ([r for r in R["eds_resolution_simulation"]["rows"] if r["kV"] == 15 and r["pixel_um"] == 0.1][0]["accuracy_within_0.5um_of_boundary"], 0.60, 0.005),
 "R02 curve ratio 0.29": (R["curve_vs_fire"]["curve_slope_ratio_soft_over_stiff"], 0.29, 0.005),
 "R02 FIRE ratio 0.24": (R["curve_vs_fire"]["fire_ratio_at_same_sites"], 0.24, 0.005),
}
for k, (v, q, tol) in checks.items():
    assert abs(v - q) <= tol, (k, v)
    print(f"ok  {k:34s} json {v:.4f}")""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NB.parent.mkdir(exist_ok=True)
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(NB.parent)}}).execute()
nbf.write(nb, NB)
print("executed and written", NB)
