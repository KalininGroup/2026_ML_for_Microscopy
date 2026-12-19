# PROJECT SUMMARY
## Distinguishing Genuine Surface Features from Noise and Artifacts in Atomic Force Microscopy
**Challenge 1.12 — Data Quality** · Microscopy Hackathon 3 · team **MTC**

---

### Background
AFM images of silicon mix real surface topography with noise, scan-line glitches and tip/feedback artefacts. A single "smoothness" or
"sharpness" number cannot tell them apart: smoothing removes noise but also erases genuine detail; sharpness metrics reward noise and
spikes. An optimization reward or tip-monitoring criterion needs a score that rewards **reproducible surface detail** while penalising
**noise, line artefacts, spikes and over-smoothing**.

### Question & objective
Can a lightweight, interpretable, label-free score separate genuine reproducible topography from noise/artefacts and from
over-smoothing, using only the instrument's paired Forward/Backward scan directions and 40 unlabelled experimental scans?

**Deliverable:** a 0–100 quality score `Q` + four sub-scores with per-scan breakdown, validated on all 40 real Nanosurf NHF scans and
on 1,480 controlled corruptions of those scans, plus an honest failure map.

### Data & materials
- **40 real NHF 2.6 files** (Nanosurf WaveMode, 500 × 500 px, 1 µm × 1 µm → 2 nm/px; 40 × 22,562,562 bytes = 0.903 GB), read-only via
  shared `afm_nhf_io`. Same probe model & UUID in all files; four acquisition sessions: Albert (8, 2025-11-07), Bob (16, 11-10/11),
  Clara (8, 11-14), Diana (8, 11-12). No quality labels exist; session prefixes/suffix letters are metadata only, never labels.
- **Orientation verified empirically before use:** plane-detrended Forward/Backward mid-band NCC is highest in the *same* orientation for
  **40/40** scans (median 0.743 vs 0.001 row-flip, 0.186 column-flip, 0.0002 both); raw correlations (0.953–0.9999) are inflated by tilt.
- **Tools:** existing Python 3.11.9 venv (numpy 2.4.6, scipy 1.17.1, pandas 3.1.2, matplotlib 3.11.2, scikit-image 0.26.0,
  pytest 9.2.0); no network, no new installs.

### Methodology (Figure 2)
**Preprocessing (no smoothing):** raw Topography (m → nm); OLS plane removed per direction; `T = (F+B)/2`, `H = (F−B)/2`;
12 px border trimmed. **Four complementary sub-scores (0–100, higher = better), anchored at 75 for the cohort median:**

| Pillar (weight) | Feature | Sub-score (a = 0.75) |
|---|---|---|
| **Detail / Information (0.40)** | coherent cross-direction RMS in DoG bands: mid σ 1–4 px (≈2–8 nm) and coarse σ 4–12 px (≈8–24 nm); `coh_k = √max(mean(F_k′B_k′),0)` cancels independent noise | `D_k = 100[1−(1−a)^(coh_k/c50_k)]`, `D = 100(D_mid/100)^0.8(D_coarse/100)^0.2` |
| **Noise (0.20)** | robust half-difference noise after row/column-median removal: `σ_n = 1.4826·MAD(H_hp)` | `N = 100 n_ref²/(n_ref²+σ_n²)`, `n_ref = n50·√3` |
| **Line / Artifact (0.15)** | direction-specific row/column offset excess beyond white-noise sampling + fraction of `|H_hp| > 6σ_n` (spikes) | `L = 100/[1+(1/3)·odds]`, `odds = 0.5(σ_row/row50)² + 0.5(σ_col/col50)² + (f_spike/10⁻⁴)²` |
| **Consistency (0.25)** | mid-band zero-mean NCC of Forward vs Backward | `C = 100·clip(NCC)^p`, `p = ln 0.75/ln NCC50 = 0.967` |

**Total:** `Q = 100·(D/100)^0.40·(N/100)^0.20·(L/100)^0.15·(C/100)^0.25` — weighted **geometric mean**, so every pillar is
necessary: over-smoothed scans cannot compensate lost detail with low noise/high agreement.

**Calibration (no labels, no synthetic fitting):** cohort medians of the 40 clean scans — `c50_mid = 0.1103 nm`, `c50_coarse = 0.0956 nm`,
`n50 = 0.0895 nm`, `row50 = 0.0138 nm`, `col50 = 0.0082 nm`, `NCC50 = 0.7426`. **Weights fixed a priori.**

**Baselines on identical arrays:** roughness Rq (smoothness, oriented −Rq), SNR = Rq/σ_n, Laplacian variance, Brenner gradient.

### Experimental design
- All 40 real scans scored (cohort characterisation, orientation audit, feature tables).
- **Controlled corruptions of every scan** (37 levels, deterministic seeds `20261117 + 100003·file + 1009·kind + 7·level`; severity
  relative to each scan's clean Rq): additive Gaussian noise α = 0.25–4 (5 levels, independent F/B); row offsets β = 0.05–0.8 (5);
  row-gain stripes γ = 0.05–0.4 (4); spikes density 10⁻⁴–10⁻² at 8·Rq (5); spikes amplitude 1–16·Rq at density 10⁻³ (5);
  isotropic Gaussian blur σ = 0.5–8 px (9); shared-stripe diagnostic γ = 0.1–0.8 (4). **1,480 corrupted + 40 clean = 1,520 assessments.**
- **Independent retention metrics** vs clean T: SSIM (full & mid band), mid-band RMS ratio/correlation, RMSE, correlation.
- **Statistics:** medians, IQR/p05–p95, paired relative change, fraction clean > corrupted, per-session breakdown (Albert/Bob/Clara/Diana),
  per-scan Spearman ρ(severity, oriented metric).

### Results (actual executed numbers)

**1. Real cohort (Figure 4).** Q median **75.5**, mean 73.2 ± 5.0, range **64.1–79.3** (best Bob_C_26 79.2; worst Bob_C_4 64.1).
Session medians: Albert **69.9**, Bob **71.5**, Clara **75.5**, Diana **77.9**; sessions differ mainly in noise (σ_n 0.080–0.099 nm) and
consistency (median 61.2–78.5). Only 4/40 scans contain 1–2 pixels above 6σ_n; all scans show nonzero direction-specific row-offset
excess (0.0092–0.0336 nm) — real line jitter keeps Line/Artifact at 46.7–83.8. Detail and Line anti-correlate across real scans
(r = −0.73) because Bob's texture-rich scans also carry the largest row jitter.

**2. Corruption response (Figure 5; n = 40 per level; median Q, clean > corrupted fraction):**

| Family | Lowest level | Highest level | Median Δ at highest | clean > corrupted at highest |
|---|---|---|---|---|
| Additive noise α = 0.25 → 4 | 70.5 | 17.3 | −76.1% | 40/40 |
| Row offsets β = 0.05 → 0.8 | 73.3 | 40.3 | −45.4% | 40/40 |
| Row-gain stripes γ = 0.05 → 0.4 | 74.0 | 49.0 | −31.8% | 40/40 (39/40 at γ=0.05) |
| Spike density 10⁻⁴ → 10⁻² | 72.9 | 22.1 | −70.1% | 40/40 |
| Spike amplitude 1 → 16 Rq (density 10⁻³) | 75.2 | 44.8 | −39.5% | 40/40; undetected at 1–2 Rq (median −0.0% / −0.5%) |
| Gaussian blur σ = 0.5 → 8 px | 76.6 | 46.6 | −37.1% | 0/40 for σ ≤ 1.5; 16/40 at 2 px; 24/40 at 3; 38/40 at 4; 40/40 at 6–8 |

At highest severity every family reaches **clean > corrupted in 100% of scans within each of the four sessions**. Noise leaves Detail
unchanged (Δ ≈ 0) while lowering Noise and Consistency; row offsets act through Line/Artifact; spikes are caught through the 6σ_n
outlier channel (L→near floor, saturating above 4·Rq).

**3. Detail preservation vs over-smoothing (Figure 7).** With blur σ = 0, 1, 2, 3, 4, 6, 8 px, median **Detail falls
74.9 → 69.9 → 57.5 → 45.0 → 35.0 → 22.8 → 15.4**, while **Noise rises 74.8 → 87.5 → 95.5 → 98.2 → 99.2 → 99.7 → 99.9** and
**Consistency 75.0 → 79.9 → 86.6 → 91.3 → 94.3 → 97.4 → 98.6**. Median Q peaks at σ = 1 px (77.6, +3.5%; mild blur raises Q for all
40 scans), returns to clean at 2 px (75.5), then drops: 70.0 (3 px), 64.1 (4 px, −11.2%), 54.3 (6 px, −25.9%), **46.6 (8 px, −37.1%,
100% of scans below clean)**. Independent metrics at σ = 8 px: mid-band SSIM **0.011**, mid-band RMS ratio **0.082**, full-band SSIM
0.143 — while Rq keeps falling 0.387 → 0.255 nm, so a smoothness baseline rewards the destruction. Across 400 blur cases,
Spearman ρ(Q, mid-band RMS ratio) = 0.62 (0.70 for σ > 0).

**4. Baselines (Figure 6; median Spearman ρ of severity vs oriented metric; negative = correct; n = 40):**

| Metric (oriented higher = better) | Noise | Row offsets | Row gain | Spikes density | Spikes amplitude | Blur |
|---|---|---|---|---|---|---|
| **Proposed Q** | **−1.00** | **−1.00** | **−1.00** | **−1.00** | **−1.00** | **−0.65** (non-monotonic; 40/40 clean > blurred at σ ≥ 6 px) |
| Rq smoothness (−Rq) | −1.00 | −0.94 | −1.00 | −1.00 | −1.00 | **+1.00 (wrong)** |
| SNR (Rq/σ_n) | −1.00 | **+0.94** | 0.00 | **+1.00** | **+0.83** | **+1.00 (wrong)** |
| Laplacian variance | **+1.00** | **+1.00** | **+1.00** | **+1.00** | **+1.00** | −1.00 |
| Brenner gradient | **+1.00** | n/a | **+1.00** | **+1.00** | **+1.00** | −1.00 |

Only the proposed Q penalises all non-blur families monotonically; roughness/SNR reward blur, sharpness metrics reward noise and spikes
(median Laplacian variance ×40.7 at noise α = 1, up to ×253). Laplacian/Brenner are more strictly monotonic on blur than Q (−1.00 vs
−0.65) because Q intentionally allows mild denoising gains.

**5. Failure, trade-off and limit cases (Figure 8; `results/cases.json`).**
- **Shared artefact (failure):** a stripe reproduced identically in both directions at γ = 0.2 is indistinguishable from real
  corrugation — median Q 76.3 vs clean 75.5; only 5/40 scans lower. At γ = 0.4 it is caught (Q 46.1) via heteroscedastic outliers and
  consistency loss. At γ = 0.8 → 20.6.
- **Flat clean scan penalised:** Bob_B_2 Q 65.2 (Detail 63.9, Noise 75.1, NCC_mid 0.53, raw fwd–bwd corr 0.953) — low reproducible
  texture, not noise, lowers Q.
- **Line penalty on a high-detail scan:** Bob_A_19 Q 77.5 (Detail 86.4, Line 58.4, row excess 0.0246 nm, 5th highest of 40).
- **Baseline surprise:** noise α = 1 on Clara_A_1: Q 75.1 → 25.1 (−66.5%) while Laplacian variance 0.041 → 10.34 nm² (×253).
- **Mild-blur trade-off:** Bob_B_25 at σ = 1 px: Q 77.9 → 83.5 (+7.2%), SSIM_mid 0.92, mid-band RMS ratio 0.85, Detail 90.2 → 86.9.
- **Spike detection limit:** 1·Rq spikes at density 10⁻³ on Albert_A_2: Q 68.2 → 68.2, 0 flagged pixels (29/40 scans zero flags, 8/40
  1–5 px, 3 rough scans penalised: Bob_A_1 −1.7%, Bob_A_19 −5.1%, Clara_A_1 −28.2%).

### Discussion
The forward/backward pair provides a label-free reference that separates reproducible topography from direction-specific noise, line
jitter and spikes: features estimated from cross-direction products (Detail) are unaffected by independent noise, whereas noise,
line-artefact and consistency sub-scores respond to their respective corruptions. The geometric combination resolves the
smoothness–detail trade-off: without the Detail pillar, blur σ = 8 px would look "better" (Noise 99.9, Line 94.3, Consistency 98.6);
with it Q falls 37.1%. Mild smoothing genuinely improves noisy scans (σ ≤ 1.5 px), which is why Q is non-monotonic in blur and should
be read together with its Detail sub-score when fine-detail fidelity is the objective.

### Limitations (honest)
- **No quality labels**; cohort-relative calibration (75 = cohort median), no absolute grades; single probe model/UUID → **no verified
  tip-degradation detection claimed**. Corruptions are controlled perturbations, not independent experimental quality standards.
- Shared artefacts (present identically in both directions), flat low-detail scans, mild smoothing (σ ≤ 1.5 px) and sub-threshold spikes
  (≤ ~2·Rq; threshold ≈ 12σ_n ≈ 1.1 nm) are not (or only partly) penalised; real scans show persistent direction-specific line jitter.
- Validation is limited to this Nanosurf NHF dataset, 500 × 500 px, 1 µm scans; other instruments/modes/scan sizes untested.

### Conclusion
A lightweight, deterministic, label-free **four-pillar AFM quality score** (cohort-calibrated, anchor 75, geometric weights
0.40/0.20/0.15/0.25) distinguishes genuine reproducible surface detail from noise, scan-line artefacts and over-smoothing across 40
real scans and 1,480 controlled corruptions, and is suitable as an optimization reward. It does not replace external quality labels or
verified tip-degradation data.

### Reproducibility & references
- Code/configs: `src/afm_quality/`, `configs/`, `run.py` (`--all`, `--image`, `--figures-only`, `--validate-figures`).
- Results: `results/` (13 CSV/JSON tables). Figures: `figures/` (8 figures × PNG/TIFF 600 DPI + PDF/SVG, captions, data, manifest,
  validation report **PASS**: 8/8 export checks, 33/33 numerical checks, visual inspection passed).
- Tests: `python -m pytest tests -q` → **48 passed** (includes real-data smoke + end-to-end 1-scan pipeline; skip cleanly if data absent).
- Docs: `docs/METHODOLOGY.md`, `DATA_AUDIT.md`, `EVALUATION_REPORT.md`, `LIMITATIONS.md`, `REPRODUCIBILITY.md`;
  executed notebook `notebooks/walkthrough.ipynb`.
- References: Challenge 1.12 README (`execution-tracking/official/1.12_README.md`); dataset NHF files (`datasets/1.12/`, not
  redistributed); shared reader `afm_nhf_io` (NSFopen 2.5.1); scikit-image SSIM; NumPy/SciPy/Matplotlib.
