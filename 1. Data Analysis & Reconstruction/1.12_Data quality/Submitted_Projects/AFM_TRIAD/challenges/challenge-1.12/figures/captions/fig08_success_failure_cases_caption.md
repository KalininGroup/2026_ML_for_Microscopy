# Figure 8 — Representative success, trade-off and failure cases

**What is shown.** Six real-data panels (1 µm × 1 µm scans, 200 nm scale bar in (a), colours in nm; corruptions regenerated
from recorded seeds): (a) a flat, low-detail clean scan (Bob_B_2) that scores below the cohort median despite typical noise
because reproducible fine detail is weak; (b) a high-detail scan (Bob_A_19) whose elevated direction-specific row offsets
lower the line/artefact sub-score; (c) failure case — a row stripe shared identically by Forward and Backward at mild
severity (γ=0.2) is not penalised because it mimics reproducible corrugation (it is only caught at γ=0.4 through
heteroscedastic outliers and reduced consistency); (d) baseline surprise — additive noise raises the Laplacian variance
("sharper") while Q drops; (e) trade-off — mild blur σ=1 px can slightly raise Q by removing noise even though fine detail
decreases (SSIM_mid annotated); (f) detection limit — sparse single-pixel spikes with amplitude 1·Rq at density 10⁻³ stay
below the 6σ_n half-difference threshold on the low-roughness scan shown and are not penalised (median relative score change
across all 40 scans at this level is -0.0%;
roughness-rich scans can partially flag them). Values: (a) Bob_B_2 [clean 0]: Q=65.2; (b) Bob_A_19 [clean 0]: Q=77.5; (c) Bob_A_19 [shared_stripe 0.2]: Q=78.0; (d) Clara_A_1 [noise 1]: Q=25.1; (e) Bob_B_25 [blur 1]: Q=83.5; (f) Albert_A_2 [spikes_amplitude 1]: Q=68.2;

**Source data.** `figures/data/fig08_source.csv`, `results/cases.json`, `results/corruption_runs.csv`.
**Provenance.** Real NHF scans listed in the manifest; exact numbers from executed result tables.

---
*Rendering:* Times New Roman Bold (see `figures/font_verification.json`), white background, 600 DPI PNG/TIFF plus PDF/SVG; AFM panels use `interpolation='nearest'` with 200 nm scale bars (1 µm / 500 px = 2 nm per pixel, from NHF scan metadata). All numeric values in this caption were written by the figure script from executed result tables.
