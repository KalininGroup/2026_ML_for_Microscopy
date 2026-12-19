"""Editable source for the ISO A0 poster: AFM Force-Curve Reconstruction (Challenge 1.14).

Run:  G:\\michack-afm\\.venv\\Scripts\\python.exe poster.py
Outputs: AFM-Force-Curve-1.14-A0.pdf, AFM-Force-Curve-1.14-A0_preview.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
from poster_lib import (Poster, BODY_TOP, FOOTER_Y, COL_W, col_x, NAVY, TEAL, TEAL_LIGHT, BLUE, GOLD,
                        RED, INK, MUTED, CARD, CARD_BLUE, WHITE, RULE)

ASSETS = HERE / "assets"
BODY = 19.2
LEAD = 1.36
CAP = 15.6

p = Poster(
    title="Evaluating Measurement Preservation in Undersampled AFM Force-Curve Reconstruction",
    kicker="AFM TRIAD  ·  Module 03  ·  Challenge 1.14  ·  Microscopy Hackathon 3",
    tagline="Force Curve Reconstruction (Nanosurf) — offline subsampling on all 9 official WaveMode NMA files",
    team_line="dFRYX LAB  ·  AFM TRIAD mission  ·  MTC / OpenBot autonomous workstream  ·  17 December 2026",
    footer_left="AFM TRIAD  ·  Challenge 1.14  ·  Evaluating Measurement Preservation in Undersampled AFM Force-Curve Reconstruction",
    footer_right="dFRYX LAB  ·  Microscopy Hackathon 3  ·  Internal research poster (A0, portrait)",
    badge="CHALLENGE\n1.14\nRECONSTRUCT",
    title_size=56.0,
)
y = {0: BODY_TOP, 1: BODY_TOP, 2: BODY_TOP}


def add(c, h):
    y[c] -= h
    if y[c] < FOOTER_Y + 8:
        print(f"WARNING column {c+1} overflows to y={y[c]:.1f} mm")


# ============================== COLUMN 1 ==============================
x = col_x(0)
add(0, p.section(x, y[0], COL_W, "01", "Background & research question"))
add(0, p.paragraph(x, y[0], COL_W, "High-speed **WaveMode** force spectroscopy records a full force curve at every pixel of a force map. The 9 official files contain up to 262,144 curves per scan direction, each sampled at 166, 300 or 612 points per wave period. Retaining fewer samples could cut data volume substantially, but only if reconstruction preserves both the curve shape and the physical quantities derived from it.", size=BODY, leading=LEAD))
add(0, p.bullets(x, y[0], COL_W, [
    "**Research question:** how much of each force curve can be removed while keeping curve reconstruction accurate and preserving a scientifically meaningful curve-derived measurement?",
    "**ML hypothesis:** a low-rank PCA prior fitted on training curves can reconstruct an unseen curve from very few samples, especially when retained points are chosen by training-derived importance.",
    "**Scope:** offline reconstruction accuracy and estimated payload reduction only; no instrument acquisition-speed claim.",
], size=BODY, leading=LEAD, after=2.8))
add(0, p.table(x, y[0], COL_W, ["Study element", "Value / scope"], [
    ["Official dataset", "9 NHF files · 4,947,850,798 bytes (4.948 GB)"],
    ["Held-out evaluation", "73,728 curves per method × mask × fraction"],
    ["Retained samples", "50%, 25%, 10%, 5% (plus 100% identity reference)"],
    ["Scientific measurements", "Peak repulsive force + adhesion magnitude (calibrated nN)"],
    ["Model overhead", "≤ 43 kB per PCA fold model; saved payload reduction 90–95%"],
], col_fracs=[0.36, 0.64], size=12.4, header_size=12.4, padding=1.7, align="left", after=2.6))

add(0, p.section(x, y[0], COL_W, "02", "Data, calibration & NHF reader verification"))
add(0, p.paragraph(x, y[0], COL_W, "Actual files are HDF5-container Nanosurf NHF 2.6 with two scan directions (**Forward**, **Backward**), 12 channels per segment and a lazy per-pixel fast channel. Two independent readers opened the real data: **NSFopen 2.5.1** (pipeline) and the official **nanosurf 2.0.7** reader (structural cross-check).", size=BODY, leading=LEAD))
add(0, p.bullets(x, y[0], COL_W, [
    "**Calibrated force:** F(t) = interaction(t) × sensitivity (m/V) × spring constant k (N/m), from stored file calibration; reported in nN. No constants were invented.",
    "**Curve structure:** one wave period per pixel; approach and retract are split at the closest-approach sample (turn = 84, 151 or 306 samples).",
    "**Physical measurements:** peak repulsive force = max force on approach through closest approach; adhesion magnitude = −min force on retract. Same definitions for original and reconstruction.",
], size=BODY, leading=LEAD, after=2.6))
add(0, p.table(x, y[0], COL_W, ["Curve grid", "Map", "Files", "Raw curve bytes*"], [
    ["166 samples · 18 kHz", "256 × 256", "1 (F01)", "43.5 MB"],
    ["300 samples · 10 kHz", "256 × 256", "1 (F02)", "78.6 MB"],
    ["612 samples · 4.9 kHz", "512 × 512", "7 (F03–F09)", "641.7 MB"],
], col_fracs=[0.36, 0.20, 0.21, 0.23], size=13.6, header_size=13.6, padding=2.0, after=1.4))
add(0, p.paragraph(x, y[0], COL_W, "*Raw int16 curve payload for both scan directions, before NHF overhead. F01–F02 use WM0.8PTD (k = 0.94–0.99 N/m); F03–F09 use SelfAdjust-Air (k = 0.29–0.34 N/m), with 5 or 20 µm scan sizes.", size=12.0, leading=1.26, color=MUTED, after=3.4))

add(0, p.section(x, y[0], COL_W, "03", "Grouped, leakage-free experimental design"))
h = p.image(ASSETS / "p_methods.png", x, y[0], COL_W); add(0, h + 2.0)
add(0, p.paragraph(x, y[0], COL_W, "**Figure 1.** Protocol schematic. Each force map is split into four contiguous row bands; one band is held out entirely. Models, masks and validation use only the other three bands. **No related band is shared between training and test, and no test-curve value selects any retained sample.**", size=CAP, leading=1.28, color=MUTED, after=3.4))
add(0, p.bullets(x, y[0], COL_W, [
    "**Masks:** uniform grid (endpoints included) versus a training-derived D-optimal pivoted-QR mask built from the training PCA basis with anchored endpoints; it depends only on (training basis, k).",
    "**Methods:** linear interpolation, PCHIP, natural cubic spline and low-rank ridge-PCA (rank 4–16, ridge grid) with rank/ridge chosen on 1,024 internal training-validation curves only.",
    "**Statistics:** pooled means over 72 strata (9 files × 2 directions × 4 folds) with stratum SEM; paired win rates on identical held-out curves; worst-case errors reported separately.",
], size=BODY, leading=LEAD, after=2.4))

add(0, p.section(x, y[0], COL_W, "04", "Baseline comparison at 5% retained samples", accent=GOLD))
h = p.image(ASSETS / "p_baselines.png", x, y[0], COL_W); add(0, h + 2.0)
add(0, p.paragraph(x, y[0], COL_W, "**Figure 2.** Matched 5% retained-sample baseline comparison (pooled means, n = 73,728 per bar; log scale). Filled bars: uniform sampling; hatched: training-derived importance. PCA is the only method that stays accurate with the clustered importance mask; local interpolation degrades badly.", size=CAP, leading=1.28, color=MUTED, after=3.4))

add(0, p.section(x, y[0], COL_W, "05", "Evaluation metrics, data accounting & reproducibility"))
add(0, p.bullets(x, y[0], COL_W, [
    "**Curve error:** RMSE, MAE, nRMSE (% of original curve range), R² and maximum absolute error per curve; pooled across 73,728 held-out curves per condition.",
    "**Measurement error:** MAE, RMSE, bias, mean absolute percentage error, 95th-percentile absolute error and Pearson correlation for peak force and adhesion magnitude.",
    "**Data size:** raw int16 payload = n_curves × k × 2 bytes × scans; PCA model bytes = (S·rank + S + k) × 4 bytes (float32 mean/basis, int32 mask). Payload reduction = 1 − retained/raw.",
    "**Reproducibility:** deterministic evenly spaced chunks; no random state affects results; config hash, file SHA-256, library versions and per-condition results saved; 45 automated tests passed; figures verified at 600 dpi PNG/TIFF + vector PDF/SVG.",
], size=18.0, leading=1.33, after=1.8))

# ============================== COLUMN 2 ==============================
x = col_x(1)
add(1, p.section(x, y[1], COL_W, "06", "Curve reconstruction: PCA vs interpolation", accent=GOLD))
add(1, p.callout(x, y[1], COL_W, "Headline finding", "At **5% retained samples**, low-rank PCA cuts curve RMSE to **0.37 nN** (uniform) or **0.25 nN** (training-derived importance) versus **0.91–0.95 nN** for interpolation baselines, winning **92%** of curves against uniform PCHIP. At **10% or more**, cubic spline is at least as good and often better.", title_size=17.2, body_size=15.6, after=3.0))
h = p.image(ASSETS / "p_curves.png", x, y[1], COL_W); add(1, h + 2.0)
add(1, p.paragraph(x, y[1], COL_W, "**Figure 3.** Representative held-out curve (F01 Forward fold 0, curve 955). At 5% uniform sampling PCHIP and cubic spline miss the repulsive peak; PCA uses the training-only basis to recover it. At 5% importance, PCHIP/cubic degrade in unsampled gaps while PCA stays accurate. RMSE values (nN) are for this curve.", size=CAP, leading=1.28, color=MUTED, after=3.6))
h = p.image(ASSETS / "p_error.png", x, y[1], COL_W); add(1, h + 2.0)
add(1, p.paragraph(x, y[1], COL_W, "**Figure 4.** Pooled held-out curve RMSE (nN, log scale; mean ± stratum SEM; 73,728 curves per point) versus retained samples (%) for uniform (top) and training-derived importance sampling (bottom). At 100% retained the reconstruction is an exact identity (RMSE = 0).", size=CAP, leading=1.28, color=MUTED, after=3.6))
add(1, p.table(x, y[1], COL_W, ["Retained / mask", "Method", "RMSE (nN)", "Peak MAE", "Adh. MAE"], [
    ["50% uniform", "Cubic spline", "0.0235", "0.0150", "0.0106"],
    ["50% uniform", "Low-rank PCA", "0.1609", "0.1062", "0.1260"],
    ["25% uniform", "Cubic spline", "0.0757", "0.0497", "0.0244"],
    ["25% uniform", "Low-rank PCA", "0.1616", "0.1067", "0.1262"],
    ["10% uniform", "Cubic spline", "0.1883", "0.0926", "0.0562"],
    ["10% uniform", "Low-rank PCA", "0.1820", "0.1112", "0.1404"],
    ["5% uniform", "PCHIP", "0.9121", "0.4358", "0.4245"],
    ["5% uniform", "Cubic spline", "0.9501", "0.3423", "0.3954"],
    ["5% uniform", "Low-rank PCA", "0.3689", "0.1426", "0.4133"],
    ["5% importance", "Low-rank PCA", "0.2470", "0.1609", "0.1765"],
], col_fracs=[0.245, 0.205, 0.17, 0.18, 0.20], size=13.2, header_size=13.2, padding=1.75, highlight_last=True, after=1.5))
add(1, p.paragraph(x, y[1], COL_W, "**Table 1.** Pooled held-out means (n = 73,728 curves per row; units nN). Full 32-condition table in results/summary_method.csv.", size=12.2, leading=1.25, color=MUTED, after=2.8))
add(1, p.bullets(x, y[1], COL_W, [
    "**High retention (25–50%):** uniform cubic spline is best for curves and both measurements; rank-16 PCA has a residual floor (~0.16–0.23 nN RMSE) from ~1.4% unexplained training variance (median cumulative variance 99.4%).",
    "**10% retained:** PCA wins slightly on curve RMSE (0.182 vs 0.188 nN) and nRMSE (1.24% vs 1.73%), but cubic spline wins on physical measurements (peak 0.093 vs 0.111 nN; adhesion 0.056 vs 0.140 nN) and on 60.4% of curves.",
    "**5% retained:** PCA wins 92.2% of curves vs uniform PCHIP; uniform PCA does not improve adhesion (0.413 nN vs 0.395–0.425 nN baselines).",
], size=18.4, leading=1.34, after=1.8))

# ============================== COLUMN 3 ==============================
x = col_x(2)
add(2, p.section(x, y[2], COL_W, "07", "Data reduction versus physical-measurement accuracy", accent=GOLD))
h = p.image(ASSETS / "p_measurement.png", x, y[2], COL_W); add(2, h + 2.0)
add(2, p.paragraph(x, y[2], COL_W, "**Figure 5.** Peak-force and adhesion MAE (nN, log scale; mean ± stratum SEM) versus retained samples (%) under uniform (top) and importance (bottom) sampling. Uniform cubic spline is better at 10–50%; PCA+importance gives the lowest 5% adhesion error (0.177 nN) and curve RMSE (0.247 nN).", size=CAP, leading=1.28, color=MUTED, after=3.4))

add(2, p.section(x, y[2], COL_W, "08", "Failure cases: global error hides missed measurements"))
h = p.image(ASSETS / "p_failures.png", x, y[2], COL_W); add(2, h + 2.0)
add(2, p.paragraph(x, y[2], COL_W, "**Figure 6.** Four distinct worst held-out curves at 5% uniform retention. (a) PCA fails on a large-amplitude ~10 nN trough (RMSE 7.03 nN). (b) PCHIP over-smooths an oscillatory F08 curve (RMSE 2.95 nN). (c) PCHIP misses the F02 adhesion dip by 2.95 nN although RMSE is only 1.04 nN. (d) Cubic spline misses a sharp 3.25 nN peak entirely (predicts 0.49 nN). An extreme F07 pixel gave a 34.93 nN adhesion error for uniform PCA; worst-case rows are in results/failure_cases.csv.", size=CAP, leading=1.28, color=MUTED, after=3.0))

add(2, p.section(x, y[2], COL_W, "09", "Data reduction, discussion, limitations & conclusions"))
add(2, p.table(x, y[2], COL_W, ["Trade-off", "Actual value"], [
    ["Payload reduction incl. model (5%, 612-sample grid)", "94.93% (641.7 MB → 32.5 MB retained curve payload)"],
    ["PCA+importance beats PCA+uniform on held-out curves", "80.3% at 5%; 21.3% at 10%; 0.19% at 25%"],
    ["PCA inference time per curve (batch CPU)", "~0.012–0.026 ms (faster than PCHIP/cubic at high retention)"],
], col_fracs=[0.56, 0.44], size=11.6, header_size=11.6, padding=1.5, align="left", after=2.2))
add(2, p.bullets(x, y[2], COL_W, [
    "**Data size:** 50/25/10/5% retained reduces raw int16 payload by 50/75/90/95%; PCA model overhead is ~4–43 kB per fold model (<0.1%). At 5%, retained curves are 3.82% / 4.37% / 4.74% of the original 54.9 / 90.0 / 686.1 MB NHF files. These are estimated payloads, not measured instrument speed-ups.",
    "**Discussion:** importance sampling is a low-fraction lever, not a universal replacement. Pivoted-QR masks beyond the PCA rank leave unsampled gaps that break local interpolation, while PCA's learned prior tolerates them. At 10% uniform, cubic spline is the safer default for physical measurements; at 5%, PCA+importance is attractive for peak and adhesion preservation.",
    "**Limitations:** offline subsampling only; force is calibrated WaveMode NMA interaction force, not independent quasi-static spectroscopy; PCA fitted per file/direction because probes, grids, frequencies and scan sizes differ; rank cap 16; 8,192 training and 1,024 test curves per fold; worst-case outliers reported; raw redistribution rights unestablished; no official submission or video recorded.",
    "**Conclusion:** low-rank PCA with training-derived importance sampling preserves force curves, peak force and adhesion at ~95% payload reduction, while cubic spline remains the stronger, simpler choice at ≥10% retention. Downstream measurement tolerance should decide the operating point.",
], size=16.4, leading=1.33, after=2.0))
add(2, p.callout(x, y[2], COL_W, "Take-home message", "For **≥10% retained samples** choose uniform cubic spline; for **5%** choose PCA + training-derived importance when peak-force and adhesion accuracy matter. The ~95% payload reduction is an offline estimate, not yet an instrument-speed demonstration.", title_size=16.8, body_size=15.2, after=2.2))
add(2, p.paragraph(x, y[2], COL_W, "**References & reproducibility:** Official Challenge 1.14 README, KalininGroup/2026_ML_for_Microscopy (MIT repository); dataset Drive folder 1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs (9 NHF files, accessed 17 Dec 2026); NSFopen 2.5.1; Nanosurf Python 2.0.7; Fritsch & Carlson (1980) PCHIP; Jolliffe (2002) PCA; Golub & Van Loan (2013) pivoted QR. Code/entry: challenge-1.14/run.py; configs/experiment.json; figures + source CSVs; poster assets regenerated by make_assets.py from verified figure source data.", size=10.6, leading=1.24, color=MUTED, after=0))

for i in range(3):
    print(f"column {i+1}: bottom y = {y[i]:.1f} mm (footer starts {FOOTER_Y:.0f} mm), used {BODY_TOP - y[i]:.1f} mm")
out = p.save(HERE, "AFM-Force-Curve-1.14-A0")
print(json.dumps(out, indent=1))
