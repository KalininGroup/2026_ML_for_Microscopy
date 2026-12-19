"""Editable source for the ISO A0 poster: AFM Image Quality Assessment (Challenge 1.12).

Run:  G:\\michack-afm\\.venv\\Scripts\\python.exe poster.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
from poster_lib import Poster, BODY_TOP, FOOTER_Y, COL_W, col_x, MUTED

ASSETS = HERE / "assets"
BODY = 17.6
LEAD = 1.34
CAP = 13.2

p = Poster(
    title="Distinguishing Genuine Surface Features from Noise and Artifacts in Atomic Force Microscopy",
    kicker="AFM TRIAD  ·  Module 02 ASSESS  ·  Challenge 1.12  ·  Microscopy Hackathon 3",
    tagline="Data Quality (Nanosurf: Héctor Corte-León, Hans Gunstheimer) — interpretable image-quality assessment on 40 real silicon AFM scans",
    team_line="dFRYX LAB  ·  AFM TRIAD mission  ·  MTC / OpenBot autonomous workstream  ·  17 December 2026",
    footer_left="AFM TRIAD  ·  Challenge 1.12  ·  Distinguishing Genuine Surface Features from Noise and Artifacts in Atomic Force Microscopy",
    footer_right="dFRYX LAB  ·  Microscopy Hackathon 3  ·  Internal research poster (A0, portrait)  ·  no verified quality labels",
    badge=None,
    title_size=54.0,
)
y = {0: BODY_TOP, 1: BODY_TOP, 2: BODY_TOP}


def add(c, h):
    y[c] -= h
    if y[c] < FOOTER_Y + 8:
        print(f"WARNING column {c+1} overflows to y={y[c]:.1f} mm")


# ============================== COLUMN 1 ==============================
x = col_x(0)
add(0, p.section(x, y[0], COL_W, "01", "Background, objective & study at a glance"))
add(0, p.paragraph(x, y[0], COL_W, "When imaging silicon with an atomic force microscope, noise can be difficult to distinguish from real surface structure. The official challenge asks for an image-quality score that separates genuine surface detail from noise and imaging artifacts and can potentially serve as an optimization reward or a tip-degradation criterion. **The challenge is not merely to reward smooth images.**", size=BODY, leading=LEAD))
add(0, p.bullets(x, y[0], COL_W, [
    "**Objective:** develop an interpretable multicomponent quality score Q (0–100) for 500×500 Forward/Backward silicon AFM scans and demonstrate that it distinguishes reproducible surface detail from noise, scan-line artifacts, spikes and excessive smoothing.",
    "**Data:** all 40 official NHF scans (902,502,480 bytes; 1 µm × 1 µm; one probe model/UUID, four calibration sessions). Filename prefixes Albert/Bob/Clara/Diana and suffix letters A/B/C are **not** treated as quality labels.",
    "**Validity boundary:** no verified real quality labels exist; cohort medians are used only for calibration; the score is cohort-relative and is not a verified tip-degradation detector.",
], size=BODY, leading=LEAD, after=2.4))
add(0, p.table(x, y[0], COL_W, ["Study element", "Actual scope"], [
    ["Experimental scans", "40 real NHF files, 40/40 same Forward/Backward orientation best for NCC"],
    ["Controlled corruptions", "1,480 assessments: six families across all 40 scans"],
    ["Real cohort Q (0–100)", "median 75.53; mean 73.19 ± 5.01; range 64.09–79.25"],
    ["Calibration", "Cohort-median anchor only (target subscore 75); no quality labels; no synthetic fitting"],
    ["Validation", "48 automated tests; 8 figures; 33/33 numerical figure checks; 1,480 corruption runs pooled with IQR and per-session medians"],
], col_fracs=[0.32, 0.68], size=11.7, header_size=11.7, padding=1.55, align="left", after=2.4))

add(0, p.section(x, y[0], COL_W, "02", "Data audit and preprocessing"))
add(0, p.paragraph(x, y[0], COL_W, "All 40 files are Nanosurf NHF 2.6 image measurements (wavemode mode, WM0.3PTD probe) with Forward and Backward Topography (metres) plus Deflection, position, controller and baseline channels. One probe UUID is shared across all files, but four distinct calibration parameter sets and acquisition dates define four sessions. No repeat or independent ground-truth quality reference is provided in the dataset.", size=BODY, leading=LEAD))
add(0, p.bullets(x, y[0], COL_W, [
    "**Orientation audit:** same Forward/Backward orientation gives median mid-band NCC 0.743 versus 0.0008 (row flip), 0.186 (column flip) and 0.0002 (both) → 40/40 scans favour the same orientation.",
    "**Preprocessing:** raw Topography converted m→nm; ordinary least-squares plane removed per direction with **no smoothing or line flattening**; T = (F+B)/2, H = (F−B)/2; 12 px border trimmed.",
], size=BODY, leading=LEAD, after=2.2))

add(0, p.section(x, y[0], COL_W, "03", "Quality-score architecture"))
h = p.image(ASSETS / "fig02.png", x, y[0], COL_W); add(0, h + 1.4)
add(0, p.paragraph(x, y[0], COL_W, "**Figure 1.** Assessment workflow: paired Forward/Backward real topography → orientation-safe preprocessing → complementary detail, noise, line/artifact and consistency features → calibrated 0–100 quality score Q and explicit warnings.", size=CAP, leading=1.26, color=MUTED, after=2.4))
add(0, p.table(x, y[0], COL_W, ["Component (weight)", "Measured quantity and mapping"], [
    ["Detail 0.40", "Coherent cross-direction RMS in DoG mid (σ 1–4 px) and coarse (4–12 px) bands; D_k = 100[1−0.25^(coh_k/c50_k)]; D = 100(D_mid/100)^0.8 (D_coarse/100)^0.2"],
    ["Noise 0.20", "σ_n = 1.4826·MAD(H after row/col-median removal); N = 100·n_ref²/(n_ref²+σ_n²), n_ref = √3·n50"],
    ["Line/artifact 0.15", "Direction-specific row/col offset excess plus fraction |H_hp| > 6σ_n; L = 100/[1+(1/3)·odds]"],
    ["Consistency 0.25", "Mid-band Forward–Backward NCC; C = 100·clip(NCC)^0.967"],
    ["Overall Q", "Weighted geometric mean: Q = 100·(D/100)^0.40·(N/100)^0.20·(L/100)^0.15·(C/100)^0.65 → final exponent on consistency 0.25"],
], col_fracs=[0.24, 0.76], size=10.8, header_size=11.2, padding=1.4, align="left", after=1.6))
add(0, p.paragraph(x, y[0], COL_W, "Cohort-median calibration: c50_mid = 0.1103 nm, c50_coarse = 0.0956 nm, n50 = 0.0895 nm, row50 = 0.0138 nm, col50 = 0.0082 nm, NCC50 = 0.743. Geometric combination penalises any weak dimension while rewarding complementary evidence.", size=11.6, leading=1.24, color=MUTED, after=1.4))

add(0, p.section(x, y[0], COL_W, "04", "Real cohort distribution and reliability"))
h = p.image(ASSETS / "fig04.png", x, y[0], COL_W); add(0, h + 1.4)
add(0, p.paragraph(x, y[0], COL_W, "**Figure 2.** Quality score Q and subscores across the 40 real experimental scans by acquisition session, detail vs noise, subscore correlations and orientation audit. Cohort median Q = 75.53 (mean 73.19 ± 5.01, range 64.09–79.25); Bob_C_26 highest at 79.2, Bob_C_4 lowest at 64.1. Strong Q–Consistency correlation (0.99) and Q–Detail correlation (0.80) reflect the score architecture; Detail–Line correlation is −0.73. Sessions are treated as acquisition groups, not quality classes.", size=CAP, leading=1.26, color=MUTED, after=1.4))

# ============================== COLUMN 2 ==============================
x = col_x(1)
add(1, p.section(x, y[1], COL_W, "05", "Genuine surface detail versus noise and artifacts"))
add(1, p.paragraph(x, y[1], COL_W, "Genuine topography should appear consistently in independent forward and backward traces and across length scales, whereas random noise, line glitches and single-pixel spikes are direction-inconsistent or locally abnormal. Excessive smoothing makes traces agree but erases reproducible fine detail, so Detail is an explicit reward component rather than assuming that smoother is better.", size=BODY, leading=LEAD))
h = p.image(ASSETS / "fig01.png", x, y[1], COL_W); add(1, h + 1.4)
add(1, p.paragraph(x, y[1], COL_W, "**Figure 3.** Four representative real experimental scans (detrended Forward, Backward, half-difference H and Q sub-scores). Bob_C_26 Q = 79.2 (rank 1 of 40), Diana_B_4 Q = 78.2, Albert_A_1 Q = 69.5, Bob_C_4 Q = 64.1. Session medians: Albert 69.9, Bob 71.5, Clara 75.5, Diana 77.9. These are actual measurements, not labels.", size=CAP, leading=1.26, color=MUTED, after=2.6))
h = p.image(ASSETS / "fig03.png", x, y[1], COL_W); add(1, h + 1.4)
add(1, p.paragraph(x, y[1], COL_W, "**Figure 4.** One real scan (Bob_A_19, Q = 77.5) with seven controlled corruptions. Noise and scan-line artifacts lower Q through Noise/Line/Consistency while Detail stays ~86–87; heavy blur lowers Detail to 39.0 and Q to 67.0; mild blur σ = 0.75 px raises Q to 80.6 (disclosed limitation). Shared stripe γ = 0.4 lowers Q to 53.8; a shared stripe identical in both directions remains a documented blind spot at mild severity.", size=CAP, leading=1.26, color=MUTED, after=2.6))

add(1, p.section(x, y[1], COL_W, "06", "Controlled corruption experiments"))
h = p.image(ASSETS / "fig05.png", x, y[1], COL_W); add(1, h + 1.4)
add(1, p.paragraph(x, y[1], COL_W, "**Figure 5.** Pooled median Q with interquartile range and session medians across six corruption families on all 40 real scans. Lowest→highest level: Gaussian noise 70.5→17.3 (−76.1%; 40/40 clean>corrupted); row offsets 73.3→40.3 (−45.4%); row gain 74.0→49.0 (−31.8%); spike density 72.9→22.1 (−70.1%); spike amplitude 75.2→44.8 (−39.5%, weak 1–2·Rq undetected); blur peaks near 1 px (every scan rises for σ≤1.5 px) then falls to 46.6 at σ = 8 px (−37.1%; 40/40 worse at 6–8 px). At maximum severity all six families are clean>corrupted for 100% of scans within each of the four sessions.", size=CAP, leading=1.26, color=MUTED, after=1.4))

# ============================== COLUMN 3 ==============================
x = col_x(2)
add(2, p.section(x, y[2], COL_W, "07", "Baseline comparisons and over-smoothing"))
h = p.image(ASSETS / "fig06.png", x, y[2], COL_W); add(2, h + 1.4)
add(2, p.paragraph(x, y[2], COL_W, "**Figure 6.** Spearman correlation of each metric with severity across the 40 scans, and fraction of scans with clean>corrupted at maximum severity. Proposed Q is the only metric with clean>corrupted = 1.00 for all six families; roughness/SNR reward blur (SNR ×11.9 at σ = 8 px) and sharpness metrics reward noise/spikes (Laplacian variance ×40.7 median at noise α = 1, up to ×253). Q is non-monotonic under blur (ρ = −0.65) because mild smoothing can suppress noise.", size=CAP, leading=1.26, color=MUTED, after=2.4))
h = p.image(ASSETS / "fig07.png", x, y[2], COL_W); add(2, h + 1.4)
add(2, p.paragraph(x, y[2], COL_W, "**Figure 7.** Over-smoothing trade-off: with Gaussian blur σ = 0→8 px, median Detail falls 74.9→69.9→57.5→45.0→35.0→22.8→15.4 while Noise rises 74.8→99.9 and Consistency 75.0→98.6. Independent mid-band SSIM at σ = 8 px is 0.011 and mid-band RMS ratio 0.082; Rq keeps falling 0.387→0.255 nm and would alone reward destructive smoothing. Spearman ρ(Q, mid-band RMS ratio) = 0.62.", size=CAP, leading=1.26, color=MUTED, after=2.2))

add(2, p.section(x, y[2], COL_W, "08", "Representative success and failure cases"))
h = p.image(ASSETS / "fig08.png", x, y[2], COL_W); add(2, h + 1.4)
add(2, p.paragraph(x, y[2], COL_W, "**Figure 8.** (a) Flat clean Bob_B_2 Q = 65.2 is penalised for low reproducible texture; (b) Bob_A_19 Q = 77.5 with row-offset excess 0.0246 nm; (c) shared stripe γ = 0.2 is not penalised (median 76.3 vs 75.5, only 5/40 decrease; caught at γ = 0.4, Q = 46.1); (d) noise α = 1 on Clara_A_1 drops Q 75.1→25.1 while Laplacian variance rises 0.041→10.34 nm²; (e) mild blur σ = 1 on Bob_B_25 raises Q 77.9→83.5; (f) 1·Rq spikes on Albert_A_2 leave Q 68.2→68.2.", size=CAP, leading=1.26, color=MUTED, after=2.2))

add(2, p.section(x, y[2], COL_W, "09", "Discussion, limitations & conclusions"))
add(2, p.bullets(x, y[2], COL_W, [
    "**Interpretation:** a geometric combination of complementary, physically motivated measurements separates reproducible surface structure from direction-inconsistent noise, line artifacts and destructive smoothing better than roughness, SNR or sharpness alone.",
    "**Limitations:** no verified real quality labels; cohort-relative score (not absolute grade); shared artifacts identical in F/B are undetected at mild severity; flat clean scans score lower for lacking Detail; mild blur σ≤1.5 px raises Q on all scans; spike threshold ≈12σ_n (~1.1 nm); results on one probe model/UUID do not establish tip-degradation detection or external-instrument generalisation.",
    "**Conclusion:** Q provides a transparent 0–100 quality score with traceable subscores and a practical ability to flag noise, line/spike artifacts and over-smoothing, while explicitly reporting where it is blind or non-monotonic.",
], size=14.3, leading=1.32, after=1.4))
add(2, p.paragraph(x, y[2], COL_W, "**References & reproducibility:** Official Challenge 1.12 README (Héctor Corte-León, Hans Gunstheimer, Nanosurf), KalininGroup/2026_ML_for_Microscopy (MIT repository); dataset Drive folder 1ALy8IA1uBxepjo69RjkSTxgJgrN24MXO (40 NHF files, 902,502,480 bytes, accessed 17 Dec 2026); NSFopen 2.5.1; Nanosurf Python 2.0.7 as independent reader; scikit-image/scipy filters. Code: challenge-1.12/run.py, src/afm_quality; results/real_scores.csv, corruption_summary.csv, detail_preservation.csv; 8 figures × PNG/TIFF 600 dpi + PDF/SVG. Raw data not redistributed; no official submission or video recorded.", size=9.9, leading=1.21, color=MUTED, after=0))

for i in range(3):
    print(f"column {i+1}: bottom y = {y[i]:.1f} mm (footer starts {FOOTER_Y:.0f} mm), used {BODY_TOP - y[i]:.1f} mm")
out = p.save(HERE, "AFM-Image-Quality-1.12-A0")
print(json.dumps(out, indent=1))
