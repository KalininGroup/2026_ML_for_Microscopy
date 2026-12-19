# E13 (simulated dwell time; exploratory, post hoc): choices fixed before any E13 number

Written 2026-12-15 15:20 EST. No E13 number has been computed: no noise statistic of any image, no fitted noise parameter, no simulated image, no fraction of a simulated image. `results/e13_dwell` does not exist.

File name: Neal's brief asked for `logs/e13_choices_before_run.md`. A file of that name was created at 15:10 EST today by another session for a different analysis (error against coverage with training-only thresholds, `results/e13_training_thresholds`). It is not touched; this experiment's note is this file, and its results go to `results/e13_dwell`. The two analyses share the label E13 until Neal renumbers one.

## Question

How much dwell does a fast BSE scan need before the carbide fraction can be trusted? On the real data every unstable fast scan is a Nital field at 0.3 µs; Vilella fields are at 0.5 µs; slow scans are 10 µs. Dwell and etchant are confounded (and so is working distance: the Nital images were taken at 8.0 mm, the Vilella images at 6.0 mm, same beam current 1.375 nA, from the metadata sheet). Simulating dwell from the slow scans separates dwell from etchant, as far as the noise model is right.

## Status

Exploratory and post hoc. Conclusions apply "on these fields" only: 12 fields of three specimens, simulated noise, one microscope. Nothing here changes a preregistered analysis or a rule. No decision rule is fitted or chosen from these results.

## What had been seen

- All earlier results through E12: per-field, per-seed errors and seed ranges of the fast and slow scans on the 12 held-out fields and on the 24 inner cross-fit rows, E12's τ sweep and its per-field table (`results/e12_seed_agreement_rule/summary.md`).
- `04_Reference/Research_StopRule_Fixes_2026-12-15.md` (ideas D and G; short-dwell BSE noise is Gamma-like and signal dependent; risk that pixel-independent noise misses line smear and drift).
- The acquisition metadata (dwell, working distance, beam current) of the 24 BSE images.
- One timing check before this note: the real fast scan of AsCast_Detail_Nital through the outer_AsCast seed 0 model with `src/ours/predict.py` functions reproduced the cached fraction exactly (0.2 s per image). No other image statistic was computed.

## Data and models

- `data/processed`: 1024 x 1024 uint8 crops; fast = `bse_low` (0.3 µs Nital, 0.5 µs Vilella), slow = `bse_high` (10 µs). Reference = mean of the binary label of the crop.
- Segmenter unchanged: the functions of `src/ours/predict.py` (`load_model`, `tta_member_probs`), z-score over the crop, 8 test-time transforms, mean sigmoid, cast to float16 as the cache, fraction = mean(p > 0.5). No probability map is written to disk; only fractions are kept.
- Pipeline check, run first: the code must reproduce the cached `fraction_p50` of every real fast scan it uses (inner models for validation, outer models for the main run). A mismatch stops the run.

## Noise model (one per outer fold, fitted on the 8 fields of its two training specimens only)

For each training field (real fast/slow pair):
1. Register the fast image onto the slow image: integer shift at the NCC peak (`ours.fuse.estimate_shift`, ±32 px, peak ≥ 0.3) on the grey images. A pair that fails is left out of the fit and of the noise statistics (reported).
2. Mask: the overlap minus a 4 px border; drop pixels where the gradient magnitude of the Gaussian-smoothed (σ = 2 px) slow image is above its 70th percentile (edges, where residual registration and blur dominate); drop pixels where fast or slow is 0 or 255.
3. Intensity map: fast ≈ a + b·slow by least squares on the mask. Residual in slow-scan grey units: r = (fast − a)/b − slow. Linearity is reported (R², and the largest deviation of the binned mean of fast from the line).
4. Bins of slow grey level, width 8; a bin is kept if it has ≥ 2000 mask pixels in that field. Per bin: mean slow level S, variance and skewness of r.
5. Treat the slow scan as approximately clean, with the same noise law: Var(r) = V1(S)·(1/t_fast + 1/t_slow), t in µs. So g = Var(r) / (1/t_fast + 1/10) per bin.

Pooled over the 8 fields of the fold (each field weighted equally, bins weighted by pixel count within a field):
- Variance law: V1(S) = c0 + c1·S by weighted least squares on g (the affine Poisson-Gaussian form), floored at 10 % of the median g. Variance at dwell t: V1(S)/t.
- Skewness law (for the Gamma candidate): skewness scales as dwell^(−1/2) (compound Poisson), so κ = skew·sqrt(t_fast) per bin, and κ(S) = k0 + k1·S by the same weighted fit. Skewness at dwell t: κ(S)/sqrt(t), clipped to [0, 3]; below 0.05 the pixel's noise is Gaussian.
- The fitted parameters of a model fitted on Nital fields only and on Vilella fields only are reported as a description (not used).

Simulation of dwell t (< 10 µs) from a slow image S: x = clip(round(S + η), 0, 255) as uint8, with η of mean 0 and variance V1(S)·(1/t − 1/10) (the slow scan already carries V1(S)/10).
- Candidate PG: η Gaussian.
- Candidate Gamma: η = centred Gamma with that variance and skewness κ(S)/sqrt(t) (shape 4/skew², scale sd·skew/2); the slow scan's own small skewness is ignored.
- Choice of family, per fold, before validation: simulate each of the 8 training fields at its own fast dwell with both families (one realization, its own random stream), compute the two-sample Kolmogorov–Smirnov statistic between the real residual r and the simulated residual (sim − slow) on the same mask; the family with the lower mean over the 8 fields is used for everything in that fold (tie: PG).

Line (scan) structure, measured on the real residuals r on the mask of each training field:
- ρx, ρy: lag-1 correlation of r between horizontal neighbours (along an image row) and vertical neighbours.
- Row and column offsets: E_row = variance of the row means of r (rows with ≥ 256 mask pixels) divided by the mean over rows of var(r in row)/n(row), divided by (1 + ρx)/(1 − ρx) so that along-row correlation alone gives about 1; E_col likewise with ρy.
- "Clear" along-line correlation: median over the fold's 8 fields of |ρx − ρy| > 0.1. Then it is modelled: the unit-variance noise field is filtered along that axis by a first-order recursive filter (AR(1), rescaled to unit variance) with coefficient exp(−t/τ), where τ (µs) is the median over fields of −t_fast / ln(ρ) on that axis (a fixed time constant, so shorter dwell gives longer correlation in pixels). Only the noise is filtered; any smear of the signal itself is not modelled and is reported as a limit.
- "Clear" line offsets: median E_row > 3 and median E_row > 2 × median E_col (or the same with rows and columns swapped). Then modelled: each line gets an extra Gaussian offset with variance σ1²·(1/t − 1/10), σ1² = median over fields of the excess offset variance times (1/t_fast + 1/10)^(−1). The 1/dwell scaling of offsets is an assumption.
- Not clear: not modelled; the numbers are reported.

Random streams: numpy `default_rng` seeded from a fixed base and a CRC32 of (fold, field, dwell, realization, purpose). The same simulated image is given to all three seed models.

## Validation (training specimens only; done before any held-out image is read by E13 code)

Rows: the 24 inner cross-fit rows (each fold's 8 training fields, each predicted by the inner model trained on the other training specimen, so the model never saw that specimen's labels), inner seeds 0, 1, 2, the fold's noise model. Each field's own real fast dwell (0.3 or 0.5 µs) is simulated from its slow scan, 3 realizations.

(a) Noise statistics, real fast vs simulated, per field: residual variance ratio (simulated / real, on the mask); variance against signal level per bin; KS statistic of the residuals; KS statistic of the grey-level histograms (real fast mapped to slow units vs simulated, on the overlap); ρx, ρy, E_row, E_col.

(b) Segmenter: f_real,s = inner seed s on the real fast scan; f_sim,s,k = seed s on realization k. Per row: d = mean over s of |mean over k of f_sim,s,k − f_real,s| (pp); seed range R = max_s f_real,s − min_s f_real,s (pp). Also reported: signed mean difference, the simulated seed range, and the rank correlation of simulated and real seed ranges over rows.

Pass, all of:
1. median of d over the 24 rows ≤ T, where T = median of R over the 24 rows;
2. median over the 24 rows of the residual variance ratio within [0.8, 1.25].

Per etchant (12 Nital rows, 12 Vilella rows) criterion 1 is also evaluated against the same T. An etchant group that fails gets no dwell curve. If the overall test fails, E13 is written up as a failed validation: no dwell curve, no held-out field simulated, stop.

## Main run (only if validation passes)

- Each of the 12 held-out fields, the noise model of its outer fold, the outer models of that fold (seeds 0, 1, 2).
- Dwell grid 0.1, 0.2, 0.3, 0.5, 1, 2, 5 µs; 3 noise realizations per dwell (252 simulated images, 756 model runs).
- Per (field, dwell, realization): the three fractions, estimate = their mean, seed range (pp), signed and absolute error of the estimate against the reference (pp), per-seed errors, and E12's fast step at τ = 2.5 pp: accept the fast scan if range ≤ 2.5 pp, otherwise the rule asks for the slow scan. Wrong accept: accepted with error > 5 pp.
- Also written as rows: the real fast scan (its own dwell) and the real slow scan (10 µs, no added noise), per-seed fractions from the cache metadata of the same outer models.

## Outputs, `results/e13_dwell/`

- `runs.csv` (one row per field × dwell × realization, plus the real rows); `validation_rows.csv`, `validation_noise.csv`, `noise_models.json`.
- `summary.md`: the validation result; a table of error and seed range against dwell, split by Nital and Vilella (mean absolute error over fields and realizations, median and largest seed range, share of runs that E12 accepts at the fast step, wrong accepts, runs outside 5 pp); the dwell at which the E12 rule stops needing slow scans, defined as the shortest grid dwell at which, and at every longer grid dwell, all fields × realizations of the group are accepted at the fast step; the same per field.
- `dwell_curve.png`: error and seed range against dwell, Nital vs Vilella, with the real 0.3 and 0.5 µs points (and the real 10 µs slow scan) marked.
- A separate short pandas script recomputes the main table from `runs.csv`; both must match.

The Nital vs Vilella answer is descriptive (6 fields per group, no test). The noise model is pooled over both etchants within a fold, so at equal simulated dwell the two groups receive the same noise per grey level; differences then come from the slow image (etchant, field, detector settings), not from the dwell.

## After the run (added 2026-12-15 15:25 EST)

- Timing: the header above says 15:20; the note was in fact written and committed at 15:13:45 EST (commit 48e3184), before any E13 number. Nothing in it was changed afterwards; this section is the only addition.
- Validate stage run once, 15:18-15:20 EST (`scripts/e13_dwell.py --stage validate`, 118 s). Pipeline check passed: all 72 real fast-scan fractions of the inner models reproduced the cache exactly. All 12 pairs registered (NCC peak 0.46-0.93).
- Family: Gaussian (PG) in all three folds (mean KS 0.054-0.073 against 0.055-0.075 for Gamma). Along-line correlation was "clear" (median ρx 0.69-0.75 against ρy 0.50-0.54) and modelled along rows (τ 1.15-1.30 µs). Line offsets were not clear (median E_row 1.6-1.7).
- **Validation failed.** Criterion 1: median d 1.50 pp > T 1.46 pp (fail). Criterion 2: median variance ratio 0.82 (pass). Nital rows: median d 3.95 pp (fail); Vilella rows: 0.51 pp (pass against T). As fixed above: no dwell curve, the main stage was not run, no held-out field was simulated and no label was read by E13 code.
- Main reasons, from the noise statistics: the real fast-scan noise is correlated across rows too (ρy 0.45-0.65), which the model did not include; variance against grey level differs strongly between fields (slopes −2.2 to +2.1), so one pooled law per fold misses fields by a factor 0.5-2.2 in variance; per unit dwell the Vilella session is noisier than the Nital session, so 1/dwell scaling does not carry between sessions.
- One thing in the note did not anticipate: for a perfect model the variance ratio of criterion 2 is 0.94 (0.3 µs) or 0.90 (0.5 µs), not 1, because the simulated residual (simulated − slow) lacks the slow scan's own noise. The criterion was applied as written.
- `scripts/e13_dwell_verify.py` recomputed the validation table from `validation_rows.csv` with plain pandas: all values match. Results: `results/e13_dwell/summary.md`.
