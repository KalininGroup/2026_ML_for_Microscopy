# Methodology — multicomponent, cohort-calibrated AFM image-quality score

Project: **Distinguishing Genuine Surface Features from Noise and Artifacts in Atomic Force Microscopy**
(Challenge 1.12 "Data Quality", Microscopy Hackathon 3, team MTC).

This document specifies every preprocessing step, feature, constant, weight and edge case in the final implementation
(`src/afm_quality/`). All numeric constants below were read from `configs/scoring.json` and `configs/calibration.json`
and can be regenerated with `python run.py --calibrate`.

---

## 1. Guiding principles

1. **Independent scan directions are the only available reference.** Every image is acquired twice per line
   (Forward and Backward). Genuine topography is shared by both directions; random noise, direction-specific line jitter and
   single-pixel spikes are not. The forward–backward pair is therefore used as an internal, label-free reference.
2. **No quality labels are invented.** Filename prefixes (Albert/Bob/Clara/Diana) and suffix letters (A/B/C) are not used as
   labels. Calibration references are simply the **medians of the 40 clean experimental scans** (cohort calibration);
   corruption experiments are never used to fit constants.
3. **Smoothing is not quality.** Four sub-scores separate (i) genuine reproducible detail, (ii) noise, (iii) direction-specific
   line artefacts and spikes, (iv) trace–retrace consistency. They are combined with a **weighted geometric mean** so that a
   near-zero score in any pillar (e.g. destroyed detail after over-smoothing) cannot be compensated by the others.
4. **Smallest defensible feature set.** Four primary features (coherent detail, robust half-difference noise, direction-specific
   offset/spike statistics, mid-band trace–retrace NCC) plus conventional baselines computed on the same arrays. No learned model,
   no black-box regressor.
5. **Explicit, auditable preprocessing.** Only OLS plane removal is applied; no line flattening, no smoothing, no median filtering.
   Border pixels are excluded from statistics so reflection boundary effects of band-pass filters cannot leak in.

---

## 2. Input and preprocessing (`preprocessing.py`, `features.py`)

**Input.** Nanosurf NHF 2.6 file → shared `afm_nhf_io.load_image()` → `forward["Topography"]`, `backward["Topography"]`.
Units: raw values are in **metres** (`img.units["Topography"] == "m"`, verified for all 40 files); multiplied by `1e9` → **nanometres**.
Arrays are `(500, 500)` float64: rows = slow-scan lines (y), columns = fast-scan samples (x); 1 µm × 1 µm scan range →
**2 nm per pixel**. Arrays passed directly to `assess_pair(F, B)` must be in nm.

**Validation.** Both arrays must be 2-D, equal shape, and larger than `2·margin + 8 = 32 px` per axis. Non-finite pixels are replaced
by the finite global median and reported in `warnings` (`nonfinite_pixels_replaced=<n>`); none occur in the 40 real files.

**Plane detrending (per direction, no smoothing).** For each direction separately, subtract the ordinary least-squares plane
`a + b·x + c·y` fitted over all pixels (closed-form centred normal equations, identical to `lstsq` to < 1e-13). Separate fits remove
different forward/backward tilts/scanner slopes. *Why:* raw topography is dominated by a ~13–47 nm linear tilt over the 1 µm scan;
without removal, roughness and correlation metrics mostly measure tilt. No line-wise flattening is applied because it would erase the
direction-specific row offsets that the Line/Artifact pillar is meant to detect. Residual slow bow/shading is left untouched; it is
confined to scales below the band-pass frequencies and is penalised by consistency only if it differs between directions.

Define, for plane-detrended fields `F_d`, `B_d` (nm):

```
T = (F_d + B_d) / 2        trace–retrace average (shared topography + common artefacts)
H = (F_d - B_d) / 2        half-difference (direction-specific noise, offsets, spikes)
```

All statistics below are computed on the interior region after trimming `M = 12 px` on every side
(trimmed size 476 × 476 = 226,576 px).

**Band-pass scale separation.** Difference-of-Gaussians (DoG) with reflection boundary handling and `truncate = 4.0`:

| Band | `σ_low` – `σ_high` (px) | Approx. lateral pass-band | Purpose |
|---|---|---|---|
| `mid` | 1.0 – 4.0 | ≈ 2–8 px ≈ 4–16 nm (half-wavelength scale) | fine surface texture where pixel noise competes with genuine detail and which over-smoothing destroys first |
| `coarse` | 4.0 – 12.0 | ≈ 8–24 px ≈ 16–48 nm | reproducible larger corrugation / banding |

(For a DoG band the dominant wavelength is ≈ 2–4× the smaller σ; the approximate ranges quoted in figures are the nominal
filter scale ranges and are intentionally qualitative.) Each unique Gaussian σ (1, 4, 12 px) is evaluated once per direction.

---

## 3. Primary features

### 3.1 Genuine reproducible detail (coherent cross-direction RMS)

For band `k ∈ {mid, coarse}` let `F_k`, `B_k` be the trimmed band-passed forward/backward fields and
`F_k' = F_k − mean(F_k)`, `B_k' = B_k − mean(B_k)`. Define

```
coh_k = sqrt( max( mean(F_k' · B_k'), 0 ) )     [nm]
```

If `F_k = s_k + n_F` and `B_k = s_k + n_B` with independent direction-specific noise (`E[n_F n_B] = 0`), then
`E[mean(F_k' B_k')] = Var(s_k)`, so `coh_k` is an **unbiased estimator of the reproducible (shared) RMS amplitude** in band `k`,
whereas noise contributes only variance to the estimator, not bias. It is zero for pure independent noise and remains stable when
additive noise is injected (verified in unit tests and in the noise experiment, where the Detail sub-score changes by ≤ 0.1 points
across all noise levels).

The combined detail amplitude used for diagnostics is `genuine_detail_nm = sqrt(coh_mid² + coh_coarse²)`; the sub-score keeps the
two scales separate (below).

### 3.2 Noise σ from the half-difference

Row and column medians of `H` capture direction-specific line/column offsets. They are estimated and removed pixel-wise:

```
rowmed_i = median_j H_ij ,  colmed_j = median_i H_ij ,  g = median(H)
H_hp = H − rowmed[:,None] − colmed[None,:] + g
σ_n = 1.4826 · median( |H_hp[interior] − median(H_hp[interior])| )     [nm]
```

The MAD scale is robust to sparse spikes (up to ~25 % outliers). `σ_n` is the standard deviation of direction-specific noise in
`H = (F−B)/2`; if forward and backward carry independent noise of std `s`, then `σ_n ≈ s/√2`. Removing row/column medians removes
constant per-line offsets that belong to the Line/Artifact pillar rather than to pixel noise.

### 3.3 Direction-specific scan-line and column offsets (line artefacts)

Row offsets of `H`: `r_i = rowmed_i − g`, `σ_row,total = 1.4826·MAD(r)`.
Under pure white noise of std `σ_n`, a row median (500 samples) has std `≈ σ_n/√N_cols`; the same holds for columns. Excess offsets:

```
σ_row,ex = sqrt( max( σ_row,total² − σ_n² / N_cols , 0 ) )     [nm]
σ_col,ex = sqrt( max( σ_col,total² − σ_n² / N_rows , 0 ) )     [nm]
```

A genuine topographic step or terrace is present in both `F` and `B` and cancels from `H`; only offsets that appear in one scan
direction contribute. `σ_row,ex` and `σ_col,ex` are robust RMS amplitudes of these direction-specific line/column offsets.

### 3.4 Sparse spikes (direction-specific outliers)

```
f_spike = count( |H_hp[interior]| > 6 · σ_n ) / N_interior
```

A single-pixel spike written to one direction with amplitude `A` produces `|H| = A/2`; it is detected when `A/2 > 6σ_n`, i.e. for
`A > 12σ_n` (≈ 1.1 nm at the cohort-median `σ_n = 0.0895 nm`). The 6σ threshold is deliberately conservative: in Gaussian noise the
two-sided tail probability is 2×10⁻⁹, and in the 40 real scans only four scans show 1–2 pixels above 6σ_n (negligible `f_spike`,
≤ 9×10⁻⁶). Smaller spikes are indistinguishable from noise in a single pair and are an explicit detection limit.

### 3.5 Trace–retrace consistency (mid-band NCC)

```
NCC_mid = Σ F_mid' · B_mid' / sqrt( Σ F_mid'² · Σ B_mid'² )
```

The zero-mean normalised cross-correlation of the mid-band fields measures the fraction of band-limited variance that is linearly
reproducible across scan directions. Under independent additive noise of variance `σ²` on a shared signal of variance `s²`,
`NCC ≈ s²/(s²+σ²)`. `NCC_coarse` and full-band detrended NCC are recorded as diagnostics.

---

## 4. Sub-scores and total score (`scoring.py`)

### 4.1 Cohort calibration (40 clean real scans, no labels)

| Constant | Definition | Value (`configs/calibration.json`) |
|---|---|---|
| `d50_mid_nm` | median of `coh_mid` | **0.110317 nm** |
| `d50_coarse_nm` | median of `coh_coarse` | **0.095644 nm** |
| `noise50_nm` | median of `σ_n` | **0.089543 nm** |
| `row50_nm` | median of `σ_row,ex` | **0.013848 nm** |
| `col50_nm` | median of `σ_col,ex` | **0.008185 nm** |
| `ncc50` | median of `NCC_mid` | **0.742605** |
| `a` (anchor) | `cohort_median_subscore / 100` | **0.75** (75 at the cohort median) |
| `p_ncc` | `ln(a) / ln(ncc50)` | **0.966703** |
| spike reference `f_ref` | fixed a priori (`spike_reference_fraction`) | **10⁻⁴** of pixels (≈ 23 px in the interior) |

No synthetic data, corruption experiments or quality labels enter these constants. By construction a scan having all cohort-median
features receives 75.0 in each sub-score.

### 4.2 Sub-scores (0–100, higher = better)

Let `a = 0.75`, `1−a = 0.25`.

**Detail / Information (weight 0.40).** Scale-specific saturating scores:

```
D_mid    = 100 · [ 1 − (1−a)^(coh_mid    / d50_mid) ]
D_coarse = 100 · [ 1 − (1−a)^(coh_coarse / d50_coarse) ]
D        = 100 · (D_mid/100)^0.8 · (D_coarse/100)^0.2
```

*Why saturating?* Detail is a physical amplitude: 0 nm gives 0, the cohort median gives 75, and the score approaches 100 smoothly
(`1 − 2^(−d)` has no arbitrary hard threshold). *Why a geometric 0.8/0.2 combination?* Coarse corrugation survives moderate
blurring, so a pure fine band alone would ignore reproducible coarse topography; an arithmetic or coarse-dominated combination
would fail to penalise blur because coarse structure persists. Weighting the mid band 0.8 and the coarse band 0.2 keeps the score
sensitive to loss of fine reproducible texture while retaining both scales. Both bands must be non-zero for a high D
(a geometric combination); floors are applied per factor (`subscore_floor = 1e-3`).

**Noise (weight 0.20).**

```
n_ref = noise50_nm · sqrt(a/(1−a)) = 1.7321 · 0.089543 = 0.155092 nm
N     = 100 · n_ref² / (n_ref² + σ_n²)
```

At the cohort median σ_n = n50 → N = 75; N = 100 at σ_n = 0 and N = 50 at σ_n = n_ref = √3·n50 ≈ 0.1551 nm. The inverse-variance form is equivalent to comparing noise variance to a reference variance and avoids a hard
threshold. Absolute noise is used here; relative noise-vs-signal is captured by Consistency.

**Line / Artifact (weight 0.15).**

```
odds = 0.5 · (σ_row,ex / row50)²  +  0.5 · (σ_col,ex / col50)²  +  (f_spike / f_ref)²
L    = 100 / [ 1 + ((1−a)/a) · odds ]
```

At the cohort medians of row and column excess and zero spikes, `odds = 1` → `L = 100/(1+1/3) = 75`. Equal weights (0.5/0.5) are
given to the two line-offset channels; the spike term uses the fixed a-priori reference `f_ref = 10⁻⁴` (spike term = 1 at
0.01 % of pixels, giving L = 100/(1+(1/3)(1+1)) = 60 when row/col terms are at their cohort medians; at 10⁻³ spikes L ≈ 3).
Row/column offsets affect L quadratically (10× cohort-median offset → L < 1) and also lower Consistency through NCC.

**Trace–retrace consistency (weight 0.25).**

```
C = 100 · clip(NCC_mid, 0, 1)^p_ncc
```

At NCC = ncc50 → C = 75; NCC = 1 → 100; NCC ≤ 0 → floor. The power law is a monotone calibration of a bounded correlation with no
extra free parameter beyond the cohort median.

### 4.3 Total score

```
Q = 100 · (D/100)^0.40 · (N/100)^0.20 · (L/100)^0.15 · (C/100)^0.25
```

**Weight rationale (fixed a priori, not optimised on corruptions or labels).**
- Detail 0.40 — largest weight because the scientific objective is to reward reproducible genuine surface detail; detail is also
  the only pillar that resists over-smoothing compensation.
- Consistency 0.25 — direct, noise-normalised evidence that observed contrast is reproducible across independent scan directions.
- Noise 0.20 — absolute noise level relative to the cohort-typical noise floor.
- Line/Artifact 0.15 — targeted penalty for direction-specific row/column offsets and spikes; these artefacts already reduce
  Consistency, so their direct weight is kept moderate to avoid double-counting.

All sub-scores are floored at `1e-3` before taking logarithms. Because the total is a **geometric mean**:
- perfect sub-scores give Q = 100;
- destroying Detail (D → floor) caps Q near 6.3 even if N = L = C = 100 (`100·(1e-3)^0.40·...` = `100·(0.001)^0.4 ≈ 6.3`);
- for cohort-median features all D = N = L = C = 75 → Q = 75.

**No absolute grade bands (A/B/C) are defined**; a cohort-calibrated score of 75 means "median of these 40 real scans", not a
certified metrological quality level.

---

## 5. Baselines

Computed on the identical plane-detrended arrays and trimmed region (`baselines.py`):

| Baseline | Formula | Assumed quality direction |
|---|---|---|
| Roughness Rq (smoothness) | `Rq_T = std(T[interior])` [nm] | lower is better → oriented metric `−Rq_T` ("smoother = better") |
| SNR | `snr_Rq = Rq_T / σ_n` | higher is better |
| Laplacian variance | `var(∇² T[interior])` [nm²] | higher = sharper = better |
| Brenner gradient | `mean((T[:, j+2] − T[:, j])²)` [nm²] | higher = sharper = better |

For severity correlations every metric is oriented "higher = presumed better" (verified in `baselines.py`: `oriented_Rq_smoothness = −Rq_T`).

---

## 6. Controlled corruptions (`corruptions.py`, `configs/corruptions.json`)

Corruptions are applied to the **plane-detrended** Forward/Backward pair `(F_d, B_d)` in nm and scored with the standard engine.
Severity is relative to each scan's clean roughness `Rq = Rq_T` [nm]. Deterministic seeds:

```
seed = base_seed + 100003·file_index + 1009·kind_code + 7·level_index      (base_seed = 20261117)
```

`file_index` = alphabetical index 0…39 of the 40 NHF files; kind codes: noise 0, row_offsets 1, row_gain 2, spikes_density 3,
spikes_amplitude 4, blur 5, shared_stripe 6. Each seed is stored in `results/corruption_runs.csv`.

| Family | Levels | Definition |
|---|---|---|
| `noise` | α = 0.25, 0.5, 1, 2, 4 | independent Gaussian noise `N(0, (α·Rq)²)` added to F and to B |
| `row_offsets` | β = 0.05, 0.1, 0.2, 0.4, 0.8 | per-row constant `N(0, (β·Rq)²)` drawn independently for F and B and added to every pixel of the row |
| `row_gain` | γ = 0.05, 0.1, 0.2, 0.4 | per-row log-normal gain `exp(γ·ε_i)`, `ε_i ~ N(0,1)` drawn independently for F and B; row multiplied |
| `spikes_density` | 10⁻⁴, 3×10⁻⁴, 10⁻³, 3×10⁻³, 10⁻² | `round(density·N_pix)` distinct pixels chosen without replacement; each spike assigned to F or B (p = 1/2), random sign, amplitude 8·Rq |
| `spikes_amplitude` | 1, 2, 4, 8, 16 × Rq | same spike process at fixed density 10⁻³, amplitude = level·Rq |
| `blur` | σ = 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8 px | Gaussian low-pass applied identically to F and B (`truncate=4`, reflect); 1 px = 2 nm nominal |
| `shared_stripe` (diagnostic, adversarial) | γ = 0.1, 0.2, 0.4, 0.8 | per-row log-normal gain applied identically to F and B; mimics a shared artefact that trace–retrace logic cannot detect at mild severity |

Direction-specific line artefacts (independent F/B jitter/gain) reflect the physical origin of scan-line noise in feedback/scan
dynamics; the shared-stripe variant is included to expose the boundary of the method, not as a success case.

**Independent reference-based distortion metrics** (`evaluation.py`) for every corrupted trace–retrace average `T_c` vs clean `T`
(trimmed): `rmse_T_nm`, `corr_T`, `ssim_full` (SSIM on trimmed T, data range = p99.5−p0.5 of clean T), `ssim_mid` (SSIM on the
mid-band DoG(1,4) fields, the scored detail band), `midband_rms_ratio = std(mid(T_c))/std(mid(T))`, `midband_corr`. Full SSIM is
computed for blur and shared-stripe (plus clean) and NaN otherwise to limit runtime. These metrics are independent of the
proposed score (SSIM uses local means/variances/covariance, not coherent cross-direction products).

---

## 7. Engine API and warnings (`engine.py`)

```python
from afm_quality import assess_image, assess_pair, corrupt_image, explain_score
res = assess_image(r"G:\michack-afm\datasets\1.12\Albert_A_1.nhf", config=None, calibration=None)
res["score"], res["subscores"], res["features"], res["baselines"], res["warnings"], res["meta"]
print(explain_score(res))
Fc, Bc, info = corrupt_image(F_nm, B_nm, "row_offsets", 0.2, rq_ref=0.4, seed=1)
```

`assess_image` accepts a `.nhf` path (loaded via `afm_nhf_io`, m→nm), an `ImageData`-like object, a
`{"forward": F_nm, "backward": B_nm}` mapping, or a `(F_nm, B_nm)` tuple. `config` overrides entries of
`configs/scoring.json`; `calibration` overrides `configs/calibration.json`. Results contain score, sub-scores, features
(with units in key names), raw/oriented baselines, weights, calibration constants used, warnings and metadata (file, session prefix,
shape, raw unit, probe/scan metadata when loaded from NHF).

Warnings raised when: non-finite pixels were replaced; `NCC_mid ≤ 0`; `f_spike > 1 %`; `coh_mid < 0.25·d50_mid`;
`genuine_detail < 0.25·cohort median`; `σ_n > 4·n50`; any sub-score at its floor.

---

## 8. Orientation verification (empirical, before any metric was trusted)

`evaluation.orientation_audit` removes planes, then compares Forward against Backward under five geometric transforms
(`same`, `flip_rows`, `flip_cols`, `flip_both`, `transpose`) using (i) full detrended correlation and (ii) mid-band NCC.
**Result on all 40 real files:** the `same` orientation wins 40/40 by both criteria; median mid-band NCC 0.743 (same) vs 0.001
(flip rows), 0.186 (flip cols), 0.0002 (flip both). Flipping columns is less destructive than flipping rows because the
surface corrugation is dominated by horizontal bands invariant under column reversal, which is why the band-limited NCC and
row/column-resolved statistics are used rather than relying on a single global correlation. Raw (non-detrended) forward–backward
correlations in the metadata audit are inflated by the shared tilt (e.g. Bob_B_2: 0.953 raw vs 0.924 after plane removal and 0.532
mid-band NCC), so all scoring uses detrended, band-limited quantities.

---

## 9. Reproducibility and determinism

- Single-threaded NumPy/SciPy; no randomness in scoring; corruptions use `numpy.random.default_rng(seed)` with stored seeds.
- `results/calibration.json` regenerated with `python run.py --calibrate`; tests verify equality with cohort medians to 1e-12.
- `python run.py --all` regenerates `results/` and `figures/` from the read-only NHF data; all figures are exported at 600 DPI
  (PNG, TIFF-LZW, PDF, SVG) and programmatically re-verified (`figures/FIGURE-VALIDATION-REPORT.md`).
