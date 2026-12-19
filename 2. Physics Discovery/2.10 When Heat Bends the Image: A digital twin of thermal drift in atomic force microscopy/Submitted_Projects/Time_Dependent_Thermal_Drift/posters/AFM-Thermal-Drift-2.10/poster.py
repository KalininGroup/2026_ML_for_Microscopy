"""Editable source for the ISO A0 poster: AFM Thermal Drift Modeling (Challenge 2.10).

Run:  G:\\michack-afm\\.venv\\Scripts\\python.exe poster.py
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
BODY = 18.8
LEAD = 1.36
CAP = 14.0

p = Poster(
    title="Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy",
    kicker="AFM TRIAD  ·  Module 01 SIMULATE  ·  Challenge 2.10  ·  Microscopy Hackathon 3",
    tagline="When Heat Bends the Image: A Digital Twin of Thermal Drift in AFM (Denis Alikin, University of Aveiro) — synthetic digital twin",
    team_line="dFRYX LAB  ·  AFM TRIAD mission  ·  MTC / OpenBot autonomous workstream  ·  17 December 2026",
    footer_left="AFM TRIAD  ·  Challenge 2.10  ·  Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy",
    footer_right="dFRYX LAB  ·  Microscopy Hackathon 3  ·  Internal research poster (A0, portrait)  ·  synthetic data, illustrative parameters",
    badge=None,
    title_size=52.0,
)
y = {0: BODY_TOP, 1: BODY_TOP, 2: BODY_TOP}


def add(c, h):
    y[c] -= h
    if y[c] < FOOTER_Y + 8:
        print(f"WARNING column {c+1} overflows to y={y[c]:.1f} mm")


# ============================== COLUMN 1 ==============================
x = col_x(0)
add(0, p.section(x, y[0], COL_W, "01", "Background, objective & headline results"))
add(0, p.paragraph(x, y[0], COL_W, "A surface feature can appear to move during an AFM scan even when the surface is stable. During heating and cooling the sample, holder, scanner and support structure respond at different rates, so tip–sample displacement changes while the image is being acquired. **Drift can continue after the programmed stage temperature has plateaued.**", size=BODY, leading=LEAD))
add(0, p.bullets(x, y[0], COL_W, [
    "**Objective:** build a runnable digital twin linking a prescribed stage-temperature programme to time-dependent relative X/Y/Z tip–sample displacement, virtual readings of up to four holder sensors and the resulting distortion of a single raster scan.",
    "**Approach:** lightweight physically interpretable coupled thermal RC network with linear effective thermomechanics; no deep learning, no full instrument twin, no claimed experimental calibration.",
], size=BODY, leading=LEAD, after=2.6))
add(0, p.table(x, y[0], COL_W, ["Study element", "Actual value / scope"], [
    ["Thermal network", "4 coupled RC nodes; time constants 7.73, 13.11, 108.23, 495.05 s"],
    ["Virtual sensors", "4 sample-holder channels with AR(1) additive readout noise"],
    ["Peak drift (nominal)", "|dx| = 0.214 µm; |dy| = 0.164 µm; |dz| = 166.99 nm"],
    ["Hold-phase drift (300 s)", "Δx +0.0674 µm; Δy +0.0543 µm; Δz +56.81 nm"],
    ["Peak drift (held-out)", "|dx| = 0.2695 µm; |dy| = 0.2069 µm; |dz| = 210.20 nm"],
    ["Validation", "27 automated tests passed; numerical consistency checks passed"],
], col_fracs=[0.34, 0.66], size=12.2, header_size=12.2, padding=1.55, align="left", after=2.4))

add(0, p.section(x, y[0], COL_W, "02", "Physical model, synthetic inputs & raster timing"))
add(0, p.paragraph(x, y[0], COL_W, "Four nodal excess temperatures evolve as a linear state-space RC network (matrix-exponential propagation, exact for piecewise-linear programmes). Heat capacities C = [18, 30, 2, 80] J/K, conductances 0.02–2.0 W/K and thermomechanical coefficients are **illustrative assumptions** (e.g. holder x read-out 0.095 µm/K, scanner −0.125 µm/K). Nodal temperatures drive relative displacement **d(t) = Σ αᵢ ΔTᵢ(t)** in X, Y and Z.", size=BODY, leading=LEAD))
add(0, p.bullets(x, y[0], COL_W, [
    "**Synthetic reference surface:** 4×4 µm² deterministic topography with curved terrace step, hexagonal lattice patch, Gaussian particles, narrow ridge, ripples and seeded roughness (not external data).",
    "**Timed raster:** 256×256 trace-only pixels, 2 ms dwell, 4 ms flyback, pixel-centre timestamps; per-pixel height z_dist(x,y) = z_ref(x − dx(t), y − dy(t)) + dz(t); nominal scan window 110–242.1 s.",
    "**Programme separation:** model JSON, schedule JSON and scan JSON are separate inputs; the held-out programme is never used for fitting, tuning or parameter selection.",
], size=BODY, leading=LEAD, after=2.4))
h = p.image(ASSETS / "fig01.png", x, y[0], COL_W); add(0, h + 1.6)
add(0, p.paragraph(x, y[0], COL_W, "**Figure 1.** Twin methodology: separate temperature programme → coupled RC states → virtual sensors and X/Y/Z drift → timed raster scan and image distortion metrics. Schematic generated with matplotlib (not data).", size=CAP, leading=1.27, color=MUTED, after=2.8))

add(0, p.section(x, y[0], COL_W, "03", "Programmes, held-out evaluation & validation"))
add(0, p.table(x, y[0], COL_W, ["Programme", "Conditions", "Peak |dx|", "Hold Δz", "Image RMSE"], [
    ["Nominal", "25→37 °C, 3 °C/min, hold 300 s", "0.214 µm", "+56.8 nm", "74.7 nm"],
    ["Held-out", "25→40 °C, 5 °C/min, hold 360 s", "0.270 µm", "+88.6 nm", "138.7 nm"],
], col_fracs=[0.14, 0.33, 0.17, 0.17, 0.19], size=11.8, header_size=11.8, padding=1.6, after=2.4))
add(0, p.table(x, y[0], COL_W, ["Validation check", "Actual result"], [
    ["Matrix exponential vs independent DOP853 ODE", "max |ΔT| 1.84e-9 °C; max |Δz| 1.63e-8 nm"],
    ["Output-step invariance (2 → 0.25 s)", "max |Δz| 3.57e-12 nm"],
    ["Zero thermal excitation", "max displacement 0.0"],
    ["Long-time equilibrium (t = 7425.8 s)", "temperature residual 2.22e-6 °C"],
    ["Known injection (+3.50, −2.00 px; +18.00 nm)", "recovered (+3.709, −2.039) px; +18.000 nm; within tolerance"],
    ["Automated test suite", "27 tests passed; zero-excitation, zero-drift, plateau, held-out checks"],
], col_fracs=[0.47, 0.53], size=11.1, header_size=11.4, padding=1.45, align="left", after=2.0))
add(0, p.paragraph(x, y[0], COL_W, "Table 1–2. Nominal and held-out runs use the same frozen illustrative parameters. Image RMSE is distorted vs reference height map; the held-out programme produces larger drift and image error, as expected from its higher heating rate, higher plateau and longer hold.", size=11.6, leading=1.24, color=MUTED, after=1.5))

x = col_x(0)
add(0, p.section(x, y[0], COL_W, "04", "Virtual sample-holder temperature sensor readings", accent=GOLD))
h = p.image(ASSETS / "fig03.png", x, y[0], COL_W); add(0, h + 1.6)
add(0, p.paragraph(x, y[0], COL_W, "**Figure 2.** Virtual readings of four sample-holder sensors with stationary AR(1) readout noise (σ = 0.018–0.030 °C, ρ = 0.88–0.95), each a different weighted convex combination of the four nodes; thick lines are noise-free expectations. Noise enters only the readings, not the thermal states or drift; the twin simulates up to four holder sensors with limited observability of internal states.", size=CAP, leading=1.27, color=MUTED, after=1.5))

# ============================== COLUMN 2 ==============================
x = col_x(1)
add(1, p.section(x, y[1], COL_W, "05", "Thermal response & time-dependent XYZ displacement", accent=GOLD))
add(1, p.callout(x, y[1], COL_W, "Key physical result", "The programmed stage temperature is flat from 240 to 540 s, yet all internal nodes keep rising: the sample holder gains **+4.33 °C** and the vertical drift increases by **+56.81 nm** during the 300 s hold. At hold + 20 s, rates are still **dx/dt = +0.753 nm/s, dy/dt = +0.589 nm/s, dz/dt = +0.455 nm/s**.", title_size=17.0, body_size=15.4, after=2.8))
h = p.image(ASSETS / "fig02.png", x, y[1], COL_W); add(1, h + 1.6)
add(1, p.paragraph(x, y[1], COL_W, "**Figure 3.** Nominal programme (25→37 °C at 3 °C/min, hold 300 s, cool 3 °C/min) and four internal RC nodes. (b) Hold-phase zoom: programmed temperature is flat while internal states keep evolving towards equilibrium; the holder completes 80.6% of its remaining rise to equilibrium during the hold.", size=CAP, leading=1.27, color=MUTED, after=2.8))
h = p.image(ASSETS / "fig04.png", x, y[1], COL_W); add(1, h + 1.6)
add(1, p.paragraph(x, y[1], COL_W, "**Figure 4.** Nominal relative tip–sample drift: peak |dx| = 0.2140 µm at 444 s, |dy| = 0.1644 µm at 451.5 s, |dz| = 166.99 nm at 541.5 s. Hold changes: dx +0.0674 µm, dy +0.0543 µm, dz +56.81 nm. Lateral drift rates change sign by hold end while vertical drift remains positive. Definition: d = u_surface − u_tip.", size=CAP, leading=1.27, color=MUTED, after=2.8))
h = p.image(ASSETS / "fig08.png", x, y[1], COL_W); add(1, h + 1.6)
add(1, p.paragraph(x, y[1], COL_W, "**Figure 5.** Why drift continues on a flat plateau: nodes continue toward equilibrium after the programmed 37 °C is reached. Holder temperature rises 30.52→34.84 °C over the hold; stage, scanner and ambient lag behind, sustaining +56.8 nm z drift.", size=CAP, leading=1.27, color=MUTED, after=1.5))

# ============================== COLUMN 3 ==============================
x = col_x(2)
add(2, p.section(x, y[2], COL_W, "06", "Single-scan distortion", accent=GOLD))
h = p.image(ASSETS / "fig05.png", x, y[2], COL_W); add(2, h + 1.6)
add(2, p.paragraph(x, y[2], COL_W, "**Figure 6.** Nominal 256×256 scan distortion. (a) Reference map; (b) distorted map with features shifted and apparent height raised; (c) difference map (RMSE 74.7 nm, mean bias +70.9 nm; phase-correlation shift (+4.90, +3.23) px for mean applied (+5.57, +4.19) px); (d–f) zoom and reference contours on the distorted map showing feature displacement and bending.", size=CAP, leading=1.27, color=MUTED, after=2.8))

add(2, p.section(x, y[2], COL_W, "07", "Heating rate, hold duration & held-out programme"))
h = p.image(ASSETS / "fig06.png", x, y[2], COL_W); add(2, h + 1.6)
add(2, p.paragraph(x, y[2], COL_W, "**Figure 7.** Faster heating (1.5→6 °C/min) raises hold Δz from 31.6 to 85.3 nm and dz/dt at hold+10 s from 0.284 to 0.771 nm/s, but lowers early-plateau image RMSE (151.4→121.3 nm) because internal states lag further behind at the fixed scan start. Longer hold (60→600 s) raises hold Δz 25.8→60.6 nm and peak |dz| 139.6→170.7 nm; with the common 330–462 s scan window the 300 s and 600 s images coincide while later drift differs.", size=CAP, leading=1.27, color=MUTED, after=2.8))
h = p.image(ASSETS / "fig07.png", x, y[2], COL_W); add(2, h + 1.6)
add(2, p.paragraph(x, y[2], COL_W, "**Figure 8.** Held-out programme (25→40 °C at 5 °C/min, hold 360 s) under identical frozen parameters: peak |dx| = 0.2695 µm, |dy| = 0.2069 µm, |dz| = 210.20 nm; hold Δz = +88.55 nm; image RMSE 138.67 nm. Never used for fitting, tuning or parameter selection.", size=CAP, leading=1.27, color=MUTED, after=2.6))

add(2, p.section(x, y[2], COL_W, "08", "Discussion, limitations & conclusions"))
add(2, p.bullets(x, y[2], COL_W, [
    "**Interpretation:** the twin reproduces the physical chain from prescribed heating to continuing, multi-time-constant internal thermal states and spatially varying image distortion. Continued drift during a plateau is an emergent consequence of finite thermal resistance/capacitance, not an imposed rule.",
    "**Limitations:** synthetic digital twin with illustrative, uncalibrated parameters; linear RC network and linear read-out; additive stationary AR(1) sensor noise only; deterministic synthetic surface; trace-only raster without feedback-loop or scanner-dynamics simulation; not a full instrument model. Fast-scan image RMSE is not a universal ranking of heating rates.",
    "**Conclusion:** a compact four-node RC twin is sufficient to explain why a flat temperature programme still bends and drifts an AFM image, to quantify X/Y/Z drift and virtual sensor readings, and to show how heating rate, hold duration and a separate held-out programme change the resulting distortion.",
], size=14.7, leading=1.32, after=1.8))
add(2, p.paragraph(x, y[2], COL_W, "**References & reproducibility:** Official Challenge 2.10 README + ThermalDrift.pdf (Denis Alikin, University of Aveiro), KalininGroup/2026_ML_for_Microscopy (MIT repository). Code: challenge-2.10/run.py; src/thermal_drift; configs/model.json, programmes/*.json, scan*.json; results/validation_summary.json; 9 figures × PNG/TIFF 600 dpi + PDF/SVG; 27 pytest passed; executed notebook. All values synthetic, illustrative assumed parameters, no experimental calibration.", size=10.4, leading=1.22, color=MUTED, after=0))

for i in range(3):
    print(f"column {i+1}: bottom y = {y[i]:.1f} mm (footer starts {FOOTER_Y:.0f} mm), used {BODY_TOP - y[i]:.1f} mm")
out = p.save(HERE, "AFM-Thermal-Drift-2.10-A0")
print(json.dumps(out, indent=1))
