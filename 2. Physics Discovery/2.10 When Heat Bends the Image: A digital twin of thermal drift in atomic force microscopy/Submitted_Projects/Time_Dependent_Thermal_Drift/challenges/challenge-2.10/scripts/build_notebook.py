"""Create notebooks/walkthrough.ipynb (executed separately with nbclient).

Run from the project root:
    python scripts/build_notebook.py
The notebook is intentionally lightweight: it simulates scan-free nominal and
held-out runs, reads saved sweep/validation tables, and displays previews of
the nine exported figures.  Run ``python run.py --all`` first.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "walkthrough.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    cells = []
    cells.append(md("""
# Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy

**Challenge 2.10** — “When Heat Bends the Image: A Digital Twin of Thermal Drift in Atomic Force Microscopy” (Denis Alikin, University of Aveiro)  
**Team:** MTC · **Walkthrough notebook (executed)**

This notebook is a lightweight, executed walkthrough of the synthetic thermal-drift digital twin. It:

1. loads the frozen illustrative model and nominal programme and runs the scientific engine (`simulate`);
2. checks plateau continuation and compares the nominal and separate held-out programmes;
3. shows the heating-rate / hold-duration sweep metrics and validation results from saved actual runs;
4. lists config separation and displays previews of the nine exported figures.

**Integrity:** all data are synthetic; model parameters are illustrative assumptions, **not calibrated**. No experimental AFM data were used. Run `python run.py --all` from the project root before executing this notebook (it reads pre-generated sweep/validation tables and previews). The previews are downscaled copies of the actual 600-dpi PNG exports in `figures/`.
"""))
    cells.append(md("## 1. Setup and imports"))
    cells.append(code("""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown

ROOT = Path.cwd().resolve()
if not (ROOT / "configs").exists():
    ROOT = ROOT.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thermal_drift import simulate, Programme
from thermal_drift.io_utils import load_json

model_cfg = load_json(ROOT / "configs" / "model.json")
nominal_cfg = load_json(ROOT / "configs" / "programmes" / "nominal.json")
heldout_cfg = load_json(ROOT / "configs" / "programmes" / "heldout.json")
print("Project root:", ROOT)
print("Status:", model_cfg["metadata"]["parameter_status"])
print("Calibration:", model_cfg["metadata"]["calibration"])
print("Model:", model_cfg["name"])
"""))
    cells.append(md("""
## 2. Run the engine on the nominal programme (scan-free for speed)

`simulate(model_config, programme, scan_config=None)` returns the internal thermal states, virtual sensor readings, displacement components, analytic rates and summary metrics. The full pipeline also generates the 256×256 distorted scans from `configs/scan.json`.
"""))
    cells.append(code("""
res_nom = simulate(model_cfg, nominal_cfg, scan_config=None, time_step_s=1.0, label="nominal_notebook")
d, th = res_nom.summary["drift"], res_nom.summary["thermal"]
print(f"Thermal time constants (s): {[round(x, 3) for x in th['time_constants_s']]}")
print(f"Nominal peak |dx| = {d['dx_peak_abs_um']:.4f} um at {d['dx_time_of_peak_abs_s']:.1f} s")
print(f"Nominal peak |dy| = {d['dy_peak_abs_um']:.4f} um at {d['dy_time_of_peak_abs_s']:.1f} s")
print(f"Nominal peak |dz| = {d['dz_peak_abs_nm']:.2f} nm at {d['dz_time_of_peak_abs_s']:.1f} s")
print()
print("Plateau continuation (programme flat at 37 C from 240 to 540 s):")
print(f"  stage node at hold+20 s = {th['T_stage_hold_plus_20s_C']:.2f} C "
      f"({100*th['stage_fraction_of_step_at_hold_plus_20s']:.1f}% of the 25->37 C step)")
print(f"  dz/dt at hold+20 s      = {d['dz_rate_hold_start_plus_20s_nm_per_s']:.3f} nm/s")
print(f"  dx/dt at hold+20 s      = {d['dx_rate_hold_start_plus_20s_um_per_s']*1000:.3f} nm/s")
print(f"  hold dz change          = {d['dz_change_during_hold_nm']:+.2f} nm "
      f"({d['dz_hold_start_nm']:.2f} -> {d['dz_hold_end_nm']:.2f} nm)")
print(f"  hold dx / dy changes    = {d['dx_change_during_hold_um']*1000:+.1f} nm / {d['dy_change_during_hold_um']*1000:+.1f} nm")
print(f"  holder completion of remaining rise = {100*th['holder_thermal_completion_at_hold_end']:.1f}%")
"""))
    cells.append(md("""
## 3. Nominal vs separate held-out programme

The held-out programme file (`configs/programmes/heldout.json`) differs in heating rate, hold temperature, hold duration and cooling rate. It was never used to fit or select parameters; the same frozen `model_cfg` is passed to `simulate`.
"""))
    cells.append(code("""
res_ho = simulate(model_cfg, heldout_cfg, scan_config=None, time_step_s=1.0, label="heldout_notebook")

def key_row(label, res):
    d = res.summary["drift"]; th = res.summary["thermal"]
    return {
        "run": label,
        "programme": res.programme.name,
        "hold start/end (s)": f"{res.programme.hold_start_s:.0f}-{res.programme.hold_end_s:.0f}",
        "peak |dx| (um)": round(d["dx_peak_abs_um"], 4),
        "peak |dy| (um)": round(d["dy_peak_abs_um"], 4),
        "peak |dz| (nm)": round(d["dz_peak_abs_nm"], 2),
        "hold dz change (nm)": round(d["dz_change_during_hold_nm"], 2),
        "dz/dt at hold+20 s (nm/s)": round(d["dz_rate_hold_start_plus_20s_nm_per_s"], 3),
        "holder completion (%)": round(100 * th["holder_thermal_completion_at_hold_end"], 1),
    }

cmp = pd.DataFrame([key_row("Nominal", res_nom), key_row("Held-out", res_ho)])
display(cmp)

# Compare with the saved full-scan summary tables produced by `python run.py --all`
saved_nom = load_json(ROOT / "results" / "nominal_summary.json")
saved_ho = load_json(ROOT / "results" / "heldout_summary.json")
print("Saved nominal scan: RMSE = %.2f nm, mean bias = %+.2f nm, recovered shift = (%+.2f, %+.2f) px" % (
    saved_nom["scan"]["image_rmse_nm"], saved_nom["scan"]["image_mean_bias_nm"],
    saved_nom["scan"]["recovered_dx_px"], saved_nom["scan"]["recovered_dy_px"]))
print("Saved held-out scan: RMSE = %.2f nm, mean bias = %+.2f nm, recovered shift = (%+.2f, %+.2f) px" % (
    saved_ho["scan"]["image_rmse_nm"], saved_ho["scan"]["image_mean_bias_nm"],
    saved_ho["scan"]["recovered_dx_px"], saved_ho["scan"]["recovered_dy_px"]))
"""))
    cells.append(md("""
## 4. Sweep results (actual saved runs)

`python run.py --all` executes the 7 sweep conditions and writes these tables. See `figures/fig06_parameter_sweeps.*` for the plotted evidence.
"""))
    cells.append(code("""
rate_df = pd.read_csv(ROOT / "results" / "sweep_heating_rate_metrics.csv", comment="#")
hold_df = pd.read_csv(ROOT / "results" / "sweep_hold_duration_metrics.csv", comment="#")
cols = ["condition_label", "dz_peak_abs_nm", "dz_change_during_hold_nm",
        "dz_rate_hold_start_plus_10s_nm_per_s", "image_rmse_nm", "recovered_dx_px", "recovered_dy_px"]
print("Heating-rate sweep (25->37 C, 300 s hold, scan starts hold+5 s):")
display(rate_df[cols].round(3).rename(columns={"condition_label": "heating rate"}))
print("Hold-duration sweep (3 C/min, common scan window 330-462.1 s):")
display(hold_df[cols].round(3).rename(columns={"condition_label": "hold duration"}))
print("Note: 300 s and 600 s holds are both in the identical early-hold state during 330-462 s, so their scanned images coincide.")
"""))
    cells.append(md("""
## 5. Validation summary (actual saved checks)

The full validation record is in `results/validation_summary.json`; the figure `fig09_model_validation_and_limitations` plots the solver-error series, injection recovery and residual/tolerance checks.
"""))
    cells.append(code("""
val = load_json(ROOT / "results" / "validation_summary.json")
ode, tsi, inj, lim = val["solver_consistency"], val["time_step_invariance"], val["synthetic_injection"], val["limit_cases"]
checks = [
    ("expm vs DOP853: max |dT| (C)", ode["max_abs_temperature_error_C"], 1e-6),
    ("expm vs DOP853: max |dz| (nm)", ode["max_abs_dz_error_nm"], 1e-3),
    ("Output-step invariance: max |dz| (nm)", tsi["max_abs_dz_diff_nm"], 1e-6),
    ("Zero excitation: max |displacement|", lim["zero_excitation"]["max_abs_displacement"], 1e-12),
    ("Long-time equilibrium residual (C)", lim["long_time_equilibrium"]["max_abs_temperature_residual_C"], 1e-5),
    ("Injection |dx| error (px)", inj["error_dx_px"], 0.35),
    ("Injection |dy| error (px)", inj["error_dy_px"], 0.35),
    ("Injection offset error (nm)", inj["error_offset_nm"], 0.05),
]
val_df = pd.DataFrame([{"check": n, "measured": f"{v:.3e}", "tolerance": f"{t:.0e}", "pass": v <= t} for n, v, t in checks])
display(val_df)
print("All checks pass:", val["all_pass"])
"""))
    cells.append(md("""
## 6. Config separation and API reusability

Programme files contain only excitation waypoints/phases/provenance; model parameters live in `configs/model.json`. The engine functions are independent of plotting, so later workstreams can import `simulate` / `build_scan` directly.
"""))
    cells.append(code("""
print("Model config keys:", sorted(model_cfg.keys()))
print("Programme config keys:", sorted(nominal_cfg.keys()))
forbidden = {"nodes", "conductances_W_per_K", "thermomechanical_coefficients_um_per_K", "sensors", "weights", "noise_sigma_C", "noise_ar1_rho"}

def all_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from all_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from all_keys(item)

for name in ["nominal", "heldout", "sweep_rate_6p0", "sweep_hold_600"]:
    cfg = load_json(ROOT / "configs" / "programmes" / f"{name}.json")
    overlap = sorted(set(all_keys(cfg)) & forbidden)
    print(f"{name:14s}: holds {cfg['phases'][1]['end_s'] - cfg['phases'][1]['start_s']:.0f} s; forbidden model keys present = {overlap}")
"""))
    cells.append(md("""
## 7. Figure previews (from actual exported 600-dpi PNGs)

These previews are downscaled (max 1600 px) from `figures/*.png`; the deliverables are the full 600-dpi PNG/TIFF and vector-text PDF/SVG files listed in `figures/FIGURE-MANIFEST.csv`. Captions with actual numbers are in `figures/FIGURE_CAPTIONS.md`.
"""))
    figs = [
        ("fig01_methodology_diagram", "Figure 1 — Methodology diagram (matplotlib schematic, not data)."),
        ("fig02_temperature_programme_internal_states", "Figure 2 — Nominal programme and internal thermal states (flat plateau, rising internal nodes)."),
        ("fig03_virtual_sensor_readings", "Figure 3 — Four virtual sample-holder sensors with additive AR(1) readout noise."),
        ("fig04_xyz_displacement", "Figure 4 — Time-dependent x, y (µm) and z (nm) displacement."),
        ("fig05_reference_vs_distorted_maps", "Figure 5 — Reference vs distorted nominal maps, difference, zoom and contour overlay."),
        ("fig06_parameter_sweeps", "Figure 6 — Heating-rate and hold-duration sweeps: drift and image response."),
        ("fig07_heldout_programme_evaluation", "Figure 7 — Independent held-out programme evaluation."),
        ("fig08_plateau_continued_drift", "Figure 8 — Continued drift during the constant-temperature hold."),
        ("fig09_model_validation_and_limitations", "Figure 9 — Validation evidence and explicit limitations."),
    ]
    for fid, cap in figs:
        cells.append(md(f"**{cap}**"))
        cells.append(code(f"""
preview = ROOT / "results" / "figure_previews" / "{fid}_preview.png"
full_png = ROOT / "figures" / "{fid}.png"
img_path = preview if preview.exists() else full_png
display(Image(filename=str(img_path), width=1000))
print("Shown:", img_path.relative_to(ROOT))
"""))
    cells.append(md("""
## 8. Takeaways and limitations

- **Central finding:** the programmed stage temperature is flat during the hold, but internal thermal states are not in equilibrium. In the nominal run, vertical drift grows by **+56.81 nm** during the hold and remains **+0.455 nm/s** 20 s after hold onset even though the stage node is already at **92.2%** of its programme step. Lateral drift rates cross zero during the hold.
- **Image distortion:** the nominal 132 s scan has image RMSE **74.68 nm**, mean bias **+70.89 nm** and an effective phase-correlation shift of **(+4.90, +3.23) px**; held-out scan RMSE is **138.67 nm**. Time-varying drift shears/bends features, so the effective phase shift differs from the pixel-time mean applied drift.
- **Sweeps:** faster heating increases hold-phase drift rates (0.284 → 0.771 nm/s) and hold Δdz (31.60 → 85.33 nm) while reducing early-plateau RMSE at the fixed scan start because of larger thermal lag. With a common scan at 330 s, 300 s and 600 s holds give identical early-hold images, though later peak drift differs.
- **Validation:** 27 pytest tests pass; DOP853 difference 1.84e-9 °C; zero-excitation drift 0; injection recovered (+3.709, −2.039) px and +18.000 nm; all figure exports pass 600-dpi/vector checks.
- **Limitations:** four-node linear RC model with illustrative uncalibrated parameters; synthetic surface; additive AR(1) readout-only noise; trace-only raster; no PI loop, scanner dynamics, tip–sample physics, experimental calibration or deep learning. Not a full AFM instrument twin.

### Reproduce everything

```powershell
cd G:\\michack-afm\\challenge-2.10
& 'G:\\michack-afm\\.venv\\Scripts\\python.exe' run.py --all
& 'G:\\michack-afm\\.venv\\Scripts\\python.exe' -m pytest
```

See `README.md`, `docs/`, `figures/FIGURE_CAPTIONS.md`, `figures/FIGURE-VALIDATION-REPORT.md`, and `submission/` for the full documentation, captions, manifest, validation report and human-only submission steps.
"""))
    nb["cells"] = cells
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(OUT))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
