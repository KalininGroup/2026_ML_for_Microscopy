<!-- triad-nav -->
[🏠 AFM TRIAD home](../../README.md) · [All projects](../README.md) · [2.10 SIMULATE](../challenge-2.10/README.md) · **1.12 ASSESS** · [1.14 RECONSTRUCT](../challenge-1.14/README.md)

# Challenge 1.12 — Data Quality: Genuine Surface Features versus Noise and Artifacts

**Official challenge 1.12:** *Data Quality* (Héctor Corte-León and Hans Gunstheimer, Nanosurf) · Microscopy Hackathon 3.
**Project:** Distinguishing Genuine Surface Features from Noise and Artifacts in Atomic Force Microscopy (module **ASSESS** in AFM TRIAD).
**Status:** implemented, tested (48 tests) and evaluated on all 40 real experimental scans plus controlled corruptions; cohort-relative score, no verified quality labels.

> **Project materials:** [Poster PDF](../../poster/TRIAD-Challenge-1.12-A0.pdf) · [Poster PNG](../../poster/TRIAD-Challenge-1.12-A0.png) · [2-page summary](../../docs/project-summaries/AFM-TRIAD-Challenge-1.12-Project-Summary.pdf) · [Figures](figures/) · [Notebook](notebooks/walkthrough.ipynb) · [Code](src/) · [Docs](docs/)

![Challenge 1.12 results showcase](../../presentation/figures/showcase_1_12_image_quality.png)

## 1. Scientific problem

A real AFM image mixes genuine nanoscale surface texture with measurement noise and artifacts: additive noise, scan-line offsets, row-gain striping, spikes, over-smoothing and shared stripes. The challenge asks how confidently genuine surface features can be distinguished from such artifacts when no verified quality labels or tip-condition ground truth are available.

**Objective.** Build an interpretable quality assessment that scores every scan on a 0–100 scale, responds monotonically to controlled artifacts, exposes its component reasoning, and states exactly where it fails.

## Project materials (Challenge 1.12)

| Deliverable | Link |
|---|---|
| A0 poster | [PDF](../../poster/TRIAD-Challenge-1.12-A0.pdf) · [PNG](../../poster/TRIAD-Challenge-1.12-A0.png) |
| 2-page project summary | [PDF](../../docs/project-summaries/AFM-TRIAD-Challenge-1.12-Project-Summary.pdf) · [source](submission/PROJECT_SUMMARY.md) |
| Scientific contribution | [docs/SCIENTIFIC-CONTRIBUTION.md](docs/SCIENTIFIC-CONTRIBUTION.md) |
| Figure gallery | [figures/](figures/) |

## 2. Proposed solution

A transparent four-component score computed from multi-scale features of the trace–retrace average and difference:

**Q = 100 · (D/100)^0.40 · (N/100)^0.20 · (L/100)^0.15 · (C/100)^0.65**

- **D — Detail:** band-limited mid- and coarse-scale coherent surface detail, with orientation handling.
- **N — Noise:** high-frequency random noise estimated from the trace–retrace difference and scan statistics.
- **L — Line/artifact:** row offsets, row-gain striping and spike penalties.
- **C — Consistency:** trace–retrace agreement and coherence across orientations.

Calibration uses **cohort medians only** (no corruption data and no labels); weights are `configs/scoring.json`, calibration is `configs/quality/calibration.json`. The corruption suite is used strictly for evaluation. The project also computes roughness-based baselines, SNR, Laplacian variance and Brenner gradient for comparison.

![Challenge 1.12 methodology](../../presentation/figures/methodology_1_12.png)

## 3. Representative actual results

- **Real cohort (40 scans):** Q median **75.53**, range **64.09–79.25** (mean 73.19, SD 5.01). Lower scores occur for flat, low-detail clean scans.
- **Example real scan Bob_A_19.nhf** (500×500 px, 1×1 µm): clean **Q = 77.5** (Detail 86.4, Noise 75.1, Line 58.4, Consistency 79.2). Additive Gaussian noise α = 1.0 lowers Q to **33.6**; heavy Gaussian blur σ = 6 px lowers Q to **67.0** and Detail to **39.0**.
- **Whole-cohort response:** all six corruption families reduce median Q at their maximum severity for **40/40 scans**. Noise α = 4.0 gives median Q 17.30; row offsets β = 0.8 gives 40.26; heavy blur σ = 8 px gives 46.65 (median Detail falls from 74.9 to 15.4); shared stripe γ = 0.8 gives 20.63.
- **Disclosed failure modes:** mild blur (σ = 0.75 px) raises Q to **80.6**, above the same scan's clean 77.5, because smoothing suppresses the noise term more than it lowers detail; mild shared stripes (γ = 0.1–0.2) are under-penalised (median Q 76.1–76.3 vs clean 75.53); flat clean scans can score below the cohort median.

![Challenge 1.12 real-scan examples and artifacts](../../presentation/figures/showcase_1_12_image_quality.png)

*Figure: (a) clean real scan; (b) additive noise α = 1.0; (c) heavy blur σ = 6 px; shared grayscale range. (d) Cohort distribution of Q. (e) Median Q vs corruption level for six families on a log axis (family-specific units). (f) Mild-blur failure case.*

## 4. Additional scientific results

All eight scientific figures (PNG/TIFF 600 dpi, PDF, SVG) are in [`figures/`](figures/) with source CSVs in [`figures/data/`](figures/data/) and complete tables in [`results/`](results/): real AFM examples ([fig01](figures/fig01_real_afm_examples.png)), genuine vs artifacts ([fig03](figures/fig03_genuine_vs_artifacts.png)), cohort distribution ([fig04](figures/fig04_cohort_distribution.png)), corruption response ([fig05](figures/fig05_corruption_response.png)), baseline comparison ([fig06](figures/fig06_baseline_comparison.png)), detail preservation ([fig07](figures/fig07_detail_preservation.png)) and success/failure cases ([fig08](figures/fig08_success_failure_cases.png)).

| Finding | Actual value | Source |
|---|---|---|
| Noise sensitivity | median Q 75.53 → 51.13 (α = 1.0) → 17.30 (α = 4.0) | `results/corruption_summary.csv` |
| Heavy blur effect | median Q 46.65 at σ = 8 px; median Detail 15.35 | `results/corruption_summary.csv` |
| Shared stripe at weak level | median Q 76.12 at γ = 0.1; 46.14 at γ = 0.4 | `results/corruption_summary.csv` |
| Corruption matrix size | 1,480 controlled corruptions (37 corruption–level conditions across scans) | `results/corruption_runs.csv` |

## 5. Validation

- **48 automated tests passed** (`python -m pytest tests -q`; final log 48 passed in 24.84 s).
- **Real data:** all 40 official silicon NHF scans read through the project reader and audited; raw files are read in place and never copied or redistributed (`results/real_scores.csv`).
- **Controlled corruptions:** all 1,480 corruptions regenerated from stored seeds; `results/corruption_runs.csv` and `results/corruption_metric_summary.csv` record Q and baseline metrics at every level.
- **Orientation audit and baselines:** `results/orientation_audit.csv`, `results/feature_summary.csv`; failure cases recorded explicitly in `results/cases.json`.
- **Poster/presentation labels:** real scans and synthetic corruptions are identified separately in every figure.

## 6. Reproduction

```powershell
cd challenges\challenge-1.12
..\..\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Place the 40 official NHF files in the project data directory documented in docs/REPRODUCIBILITY.md
..\..\.venv\Scripts\python.exe -m pytest tests -q
..\..\.venv\Scripts\python.exe run.py --help
```

Final assets: [`run.py`](run.py), [`src/afm_quality/`](src/afm_quality/), [`configs/`](configs/), [`results/`](results/), [`figures/`](figures/). Raw NHF files are not included; download them from the official challenge folder linked in [NOTICE.md](../../NOTICE.md).

## 7. Limitations and scientific integrity

- **No verified real quality labels exist.** Q is a relative, cohort-calibrated screening score, not an absolute grade.
- **Not a tip-degradation detector.** No scan was labelled by tip condition; the score does not diagnose tip wear.
- **Documented failure modes:** mild blur (σ ≤ 1.5 px) can raise Q; mild shared stripes are under-penalised; flat clean scans can score low; calibration is tied to this silicon cohort and reader preprocessing.
- **Synthetic corruptions are controlled models, not measurements** of instrument failure; they test sensitivity, not real-world prevalence.
- No physical AFM experiment or instrument modification was performed.

## 8. Poster, presentation and technical documents

- **A1 landscape poster:** [`AFM-Image-Quality-1.12-A1.pdf`](../../presentation/posters/AFM-Image-Quality-1.12-A1.pdf) · [PNG preview](../../presentation/posters/AFM-Image-Quality-1.12-A1_preview.png)
- **Integrated poster and presentation:** [`presentation/PRESENTATION-INDEX.md`](../../presentation/PRESENTATION-INDEX.md) · [PPTX](../../presentation/AFM-TRIAD-Presentation.pptx) · [PDF](../../presentation/AFM-TRIAD-Presentation.pdf)
- **Technical docs:** [`docs/DATA_AUDIT.md`](docs/DATA_AUDIT.md) · [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) · [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md) · [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) · [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)
- **Executed notebook:** [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb)
- **Reproducible figure source:** [`presentation/source/make_figures.py`](../../presentation/source/make_figures.py); derived example maps cached in `presentation/figures/source_data/showcase_1_12_maps.npz`.

## 9. References and acknowledgments

Héctor Corte-León and Hans Gunstheimer (Nanosurf), *Challenge 1.12: Data Quality*, Microscopy Hackathon 3 (2026). Official challenge repository: KalininGroup/2026_ML_for_Microscopy (MIT repository). Readers: NSFopen 2.5.1 and Nanosurf Python library. With thanks to the hackathon organisers, challenge proposers and open-source contributors.

---
[🏠 AFM TRIAD home](../../README.md) · [All projects](../README.md) · [2.10 SIMULATE](../challenge-2.10/README.md) · **1.12 ASSESS** · [1.14 RECONSTRUCT](../challenge-1.14/README.md)
