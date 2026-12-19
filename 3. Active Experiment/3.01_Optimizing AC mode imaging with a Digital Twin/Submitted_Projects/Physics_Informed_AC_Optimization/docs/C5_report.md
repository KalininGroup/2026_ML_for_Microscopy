# Challenge 5: sample-independent tip estimation (final report)

[Submission overview](../README.md) · [Data access and reproduction](DATA.md) · [Walkthrough](../notebooks/C5_tip_estimation.ipynb)

**Recommendation: B, the two-stage physics estimator** (`py -3.14 -m afmac.c5x`; model `results/c5x/model/final.pkl`
frozen 2026-12-17 13:59 EST).
- It measures MinForce at a gentle operating point (AC240, A0 4 nm, setpoint ratio 0.5).
- For small tips (below 12 nm) it rescans at A0 2 nm, where the adhesion curve is about twice as steep.
- When the reading falls in the large-tip ambiguity band, it takes a third reading at A0 30 nm.
- The calibration curve is monotone (isotonic, then PCHIP) in ln R, built from 10 new labelled calibration
  samples.

Gaussian-process and tree residual models (C, D) and their hybrid (E) were built and cross-validated, but they
were not chosen; see "Selection".

Live blind results are in "Blind test". The original solution is kept unchanged as Algorithm A
(`afmac/tipest.py`, tables in `afmac/tip_tables/`).

## 1. What the original solution did, and where it failed (reproduced)

- A inverts a per-probe MinForce-versus-radius table built from three calibration samples.
- It uses the "meniscus envelope" (the median of the lines within 20 % of the most attractive one), a running
  maximum, and log-linear interpolation.
- Reproduced exactly (`scripts/c5x_offline.py`; tipest equality in `tests/test_c5x.py`):
  - legacy leave-one-sample-out error, AC240: median 22.4 % for small tips, 1.1 % mid, 7.7 % large;
  - the same for AC160: 76.9 %, 95.4 % and 23.0 %;
  - benchmark failures: -27 % (c01, rough lamellar, R 6.5 nm) and -30 % (c05, R 4.1 nm), neither covered by
    A's interval.
- The deployed tables are not the ones the calibration script writes. The script averages (mean); the shipped
  tables use the envelope. They differ by up to 4.3 nN at R 100 nm.
- The old 2D blind-reconstruction "upper bound" was not a bound: on c02 it gave 30.9 nm for a 48.3 nm tip.

## 2. New calibration data (labelled; true radius used only as a training label)

All scans are 64 points, 100 nm, 1 Hz, and use only settled lines (line 0 is dropped). About 82 min of twin
time in total (`results/c5x/calib/`, log `results/c5x/logs/calib.log`).

| set | what | samples × radii |
|---|---|---|
| cal1 | AC240 A0 4 nm, r 0.5, 8 lines | 10 samples × 10 radii (2-100 nm) |
| op | other operating points | AC160 A0 1, 1.5 and 2.5 nm; AC240 A0 2 nm (2 samples); AC240 r 0.7; AC240 A0 30 nm (2 samples) |
| cal2 | AC240 A0 2 nm, R ≤ 30 nm | 5 more samples (7 in total with op) |
| cal160 | AC160 A0 1 nm | 4 more samples (5 in total) |
| long | 32 lines at R 80 and 100 nm, rough lamellar | 1 sample |
| ident | Hamaker halved; half-angle 10° and 35° | 3 × 10 radii |

The 10 cal1 samples:
- flat, with roughness 0, 0.5, 1 and 2 nm rms;
- flat 1 nm rms at E 1 GPa;
- flat 1 nm rms with correlation length 3 nm;
- lamellar 30 nm deep, 1.4 nm rms;
- sinusoidal;
- the default stiff/soft sample;
- blazed.

**Twin facts found on the way:**
- The server now rejects tip radii outside 2-100 nm. Both crashed attempts are kept in
  `results/c5x/calib/failed/`.
- Modulus (1 GPa vs 70 GPa) and roughness correlation length barely change MinForce.

## 3. Physics and features

- Each line gives robust MinForce statistics: median, 5 % and 95 % quantiles, IQR, MAD and trimmed mean.
- MaxForce, phase (spread and attractive fraction), amplitude error and height roughness are also recorded
  (`afmac/c5x/features.py`).

**Two adhesion states.** Large tips (≥ 30 nm on rough samples) switch between meniscus and no-meniscus states.
This happens between lines, and also within a line, pixel by pixel.
- A no-meniscus 80-100 nm tip reads -2.0 to -2.2 nN, like a 17-25 nm tip.
- B detects bimodal pixel forces (two line states, or a per-line IQR above 0.3 nN). It then uses the 5 % quantile
  of the pixel forces, which recovers the meniscus level when it appears anywhere in the line.
- With that, every large tip in cross-validation is within 0.8 % (A: up to 59 % error).

**Sensitivity limit for small tips.** At A0 4 nm the curve is nearly flat below 8 nm: MinForce goes from -1.36
to -1.55 nN between 2 and 8 nm, about 0.14 nN per e-fold. The scatter between samples at 2 nm is about 0.23 nN.
Because σ_lnR = σ_F / sensitivity, small tips cannot be resolved better than ±(20-80) % at this operating
point, whatever the model. At A0 2 nm the sensitivity roughly doubles and the scatter halves (0.12 nN), so the
small-tip rescan is a measurement fix, not a statistical one.

## 4. Algorithms compared

| | method |
|---|---|
| A | original tipest (deployed tables) |
| B | monotone calibration curve (envelope across samples, isotonic + PCHIP in ln R). Robust per-condition force (median of line medians, or the 5 % pixel quantile when bimodal). Empirical interval: ±2σ from measurement noise, sample-to-sample spread and the training residual scale, divided by the local sensitivity. Flags: out of range, ambiguity band, low confidence. **Final version:** two-stage (A0 2 nm rescan below 12 nm) plus the A0 30 nm check in the ambiguity band. |
| B + roughness | B with the force shifted by β·(measured roughness). β is fitted in-fold, clipped to the training roughness range. A series-curvature model, 1/R_eff = 1/R + 1/r_a, was also tried. |
| C | B plus a Gaussian-process residual on ln(R_true / R_B). Targets come from out-of-fold B estimates; features are ln F, roughness, IQR/F, phase spread and MaxForce; kernel Matérn 2.5 + white noise. |
| D | the same residual with shallow trees: ExtraTrees (D), RandomForest (D_rf) and gradient boosting (D_gbr), all depth ≤ 3 |
| E | B, plus C's correction only when in-domain, sd < 0.15 and \|mu\| > sd |

## 5. Grouped cross-validation (AC240 A0 4 nm, 10 samples × 10 radii, labels only for scoring)

Source: `results/c5x/offline/summary.json` and `selection.json`.

| | MdAPE | mean APE | small (< 10 nm) median / worst | 10-50 nm worst | > 50 nm worst | interval coverage | median width (×) |
|---|---|---|---|---|---|---|---|
| A, leave-one-sample-out | 0.54 % | 7.0 % | 5.0 % / 82 % | 20 % | 59 % | 0.88 | 1.23 |
| A, leave-one-family-out | 0.62 % | 7.1 % | 5.4 % / 83 % | 20 % | 59 % | 0.85 | 1.22 |
| A, leave-one-radius-out | 12.8 % | 13.9 % | 12.9 % / 56 % | 26 % | 46 % | 0.44 | 1.26 |
| B (A0 4 nm only), sample | 0.55 % | 6.6 % | 6.9 % / 83 % | 35 % | **0.75 %** | **0.99** | 1.32 |
| B, family | 0.66 % | 6.7 % | 5.7 % / 83 % | 35 % | 0.75 % | 0.99 | 1.22 |
| B, radius | **3.0 %** | 6.9 % | 7.4 % / 57 % | 32 % | 2.3 % | **0.86** | 1.24 |
| C (GP), sample | 0.36 % | 4.5 % | 3.6 % / 51 % | 35 % | 3.5 % | 1.00 | 2.01 |
| C, family | 0.83 % | 5.0 % | 3.9 % / 51 % | 35 % | 3.5 % | 1.00 | 1.90 |
| D (ExtraTrees), sample | 0.93 % | 6.1 % | 6.4 % / 69 % | 35 % | 1.6 % | 1.00 | 1.63 |
| E, sample | 0.46 % | 4.8 % | 4.3 % / 51 % | 35 % | 0.75 % | 0.99 | 1.32 |
| E, family | 0.66 % | 5.4 % | 5.5 % / 57 % | 35 % | 0.75 % | 0.99 | 1.22 |

**Two-stage B** was compared on the 7 samples measured at both amplitudes, using the same folds:

| | small median | small mean | small worst | coverage |
|---|---|---|---|---|
| A0 4 nm only, sample | 6.4 % | 16.8 % | 83 % | 1.00 |
| **two-stage, sample** | **3.0 %** | **8.9 %** | **45 %** | 1.00 |
| A0 4 nm only, family | 6.1 % | 16.8 % | 83.5 % | 1.00 |
| **two-stage, family** | **3.0 %** | **9.0 %** | **50 %** | 0.90 |

**Transfer to the old data.** The B curve from the new calibration was applied to the deployed-table samples
(66 conditions) and to the 8 original benchmark runs:
- tables: median 2.3 % vs A's 4.3 % (A is evaluated on its own training samples there), coverage 0.85 vs 0.67;
- benchmark: median 1.0 % vs 3.4 %, worst 21 % vs 21 %, coverage 8/8 vs 6/8.

The worst cases in every method are the 2-3 nm tips on the smooth flat sample (reads 70-80 % too large) and on
the roughest samples (reads too small). This is the sensitivity limit of section 3.

## 6. Selection: what was kept, what was rejected, and why

1. **Large-tip bistability: fixed** by the bimodal 5 %-quantile rule. The worst large-tip error falls from 59 %
   to 0.75 %. This is the largest gain.
2. **Roughness correction: rejected.**
   - Leave-one-sample-out, the linear shift made the worst small-tip error larger (83 % → 156-198 %); the
     series-curvature version was no better.
   - The measured roughness depends on the tip as well as the sample, because a blunt tip smooths the image
     (S04: 1.7 nm at R 2 vs 0.2 nm at R 8). That makes it a confounded predictor.
   - The rejected runs are kept (`results/c5x/logs/offline_B_rough_linear.log`, `summary_B_rough_linear.json`).
3. **Small tips: two-stage measurement adopted.** It halves the small-tip median and mean error and cuts the
   worst case from 83 % to 45 %.
   - The GP residual (C, E) also improved the A0 4 nm small-tip tail (worst 51 %), with wider intervals.
   - The physical rescan was preferred: it improves the measurement itself, rather than learning a correction
     from 10 samples.
   - E combined with two-stage was not tested.
4. **ML residuals (C, D, E): not adopted.**
   - Their gains are on the small-tip tail, which two-stage already addresses.
   - Per the brief, complexity is not preferred without a clear held-out gain.
   - C's intervals are about 1.6× wider.
5. **AC160: supported at A0 1 nm, with low expected accuracy.**
   - At A4 (the original operating point), AC160 is almost flat for small tips.
   - At A0 1 nm, five-sample leave-one-sample-out gives: median 2.7 %; small tips median 19 %, worst 87 %; large
     tips worst 81 %, because on the rough lamellar sample 20-100 nm tips stay in the no-meniscus state and
     read like 10 nm.
   - A's AC160 was 77 % median for small tips.
   - The estimator reports AC160 results with their flags; AC55 has no calibration and says so.
6. **A0 30 nm second condition**, used only in the ambiguity band:
   - 80-100 nm tips read -7.4 / -9.0 nN on both samples (no bistability);
   - 2-30 nm tips read -3.8 to -4.6 nN;
   - a 50 nm tip on the rough lamellar sample still reads -3.6 (p05 -5.7).
   So it is adopted only if it implies more than 65 nm. Only two samples were calibrated, so this rule is the
   least validated part of B.
7. **How many lines.** On the long rough-lamellar runs, a 100 nm tip spent its first 12 lines in the
   no-meniscus state.
   - Windows of fewer than 13 lines read about -80 %; windows of 17 or more were always right.
   - The live estimator stops after 9 stable lines, but an 80-100 nm tip in the no-meniscus state falls in the
     ambiguity band. That triggers the A0 30 nm reading, which does not depend on the meniscus.
8. **Hamaker constant and half-angle (identifiability).**
   - Halving the Hamaker constant (2e-19 → 1e-19 J) changed MinForce by < 0.01 nN at every radius.
   - So did changing the half-angle to 10° or 35°.
   - In this twin, at this operating point, MinForce is not sensitive to either. The radius estimate is
     therefore robust to them here, but this cannot be extrapolated to a real instrument, where van der Waals
     scales with the Hamaker constant.

## 7. Blind test (live, frozen model, fresh seed)

Fresh conditions, drawn after the model was frozen, from recorded seeds:
- AC240 seed 5151: 14 conditions, random profile, depth, modulus, 0-2 nm roughness and radius;
- 10 "same tip" runs: 6 nm and 40 nm tips, each on 5 surfaces;
- AC160 seed 5152: 4 conditions.

Each run executed `estimate_tip` with no labels; labels were attached afterwards. The paired comparison applies
A's deployed table to the same measured lines (offline), not to a separate live run of A.
Sources: `results/c5x/blind/blind_scores.csv`, `blind_summary.json`; log `results/c5x/logs/blind.log`.

| set | n | MdAPE | mean APE | worst | within 10 % | interval coverage | A on the same lines: MdAPE / mean / worst / within 10 % |
|---|---|---|---|---|---|---|---|
| blind AC240 | 14 | **1.0 %** | **2.8 %** | **13.1 %** | 13/14 | 14/14 | 2.1 % / 4.7 % / 23.4 % / 12/14 |
| same tip, 5 surfaces | 10 | 0.6 % | 2.3 % | 7.8 % | 10/10 | 10/10 | 0.9 % / 5.6 % / 29.0 % / 8/10 |
| blind AC160 (A0 1 nm) | 4 | 0.8 % | 2.9 % | 10.0 % | 4/4 | 4/4 | not comparable (A's AC160 table is for A0 4 nm) |

**Same tip on different surfaces** (`results/c5x/figures/blind_results.png`):
- 6 nm tip: estimates 5.5-6.4 nm on smooth flat, rough flat, soft lamellar, stiff sinusoidal and stiff/soft
  (spread 14 %, CV 5.6 %). With A's table on the same lines, the rough flat sample read 4.3 nm (-29 %).
- 40 nm tip: 39.9-40.2 nm (spread 0.9 %, CV 0.4 %).

**Per-condition notes:**
- Small tips (< 10 nm, 8 blind + 5 same) all took the A0 2 nm rescan.
  - It moved 4.6 → 5.2 nm (true 5.29), 4.8 → 5.5 (true 6.0) and 7.7 → 8.0 (true 8.42).
  - The largest blind error is a 2.96 nm tip on rough lamellar: +13 %, confidence low, interval 2.0-5.7 nm.
- Large tips: every 80-90 nm blind tip formed a meniscus somewhere in its lines.
  - The bimodal 5 %-quantile rule then gave ≤ 0.6 % error.
  - The A0 30 nm check ran once (a 17.8 nm tip in the ambiguity band) and correctly kept the first estimate.
  - Its adoption branch (a large tip that never forms a meniscus) was not exercised by the blind draw.
- Runtime: median 52 s per estimate (35 s without a rescan, 74 s when bistability extended the scan to 24
  lines).
- With 28 blind conditions, the 28/28 interval coverage is consistent with the CV coverage (0.86-0.99) but does
  not establish a 95 % level.

## 8. Geometry (blind tip reconstruction)

- A 1D Villarrubia reconstruction per line, with a sphere-cone fit (`afmac/c5x/geometry.py`).
- On noise-free synthetic spikes, particles and steps, it recovers the tip as an outer bound.
- With 0.1 nm noise at a 1.56 nm pixel, the fitted apex radius is unreliable and can fall below the true radius.
- It is therefore reported only as a consistency flag, never averaged with the force estimate, and never
  presented as a bound.

## 9. Leakage and safety audit

- Inference (`afmac/c5x/estimate.py`) never reads `params` and never calls `run_held` (which returns the full
  parameter block). It requests only Height, Amplitude, Phase, MinForce and MaxForce.
- It does not change the sample or tip, and sends no labels. Tests: `tests/test_c5x.py`, class Leakage, with
  regex checks for tip_radius, half_angle and hidden-property keys, plus a fake-twin test of the request
  payloads.
- Labels live only in the `label` field of calibration records. `predict()` blocks are tested to contain none.
- Calibration (`scripts/c5x_calibrate.py`), model fitting (`scripts/c5x_build_model.py`), inference
  (`afmac/c5x`) and scoring (`scripts/c5x_blind.py --score`) are separate programs.
- The blind harness mounts each condition, runs `estimate_tip` without labels, and attaches the labels only
  after the result is returned.
- The blind seeds (5151; 5152 for AC160) were fixed before the model was frozen. The drawn conditions were not
  used for any choice.
- The user's unknown sample was not used anywhere.
- The API key is read from `SMARTAFM_KEY` or `~/.smartafm/key` and never printed.

## 10. Limitations

- Small tips (2-5 nm) remain the hard case, even with two-stage: worst held-out errors of 45-50 %, from
  sample-to-sample offsets of about 0.1 nN.
- Intervals are empirical (±2σ). Their coverage was measured, not guaranteed, and is not a 95 % interval.
- AC160 large tips on rough samples can stay in the no-meniscus state and read far too small, with no second
  condition. AC55 is not calibrated.
- The A0 30 nm rule rests on two calibration samples.
- Everything is calibrated to this twin's force model. Hamaker and half-angle had no effect here; a real
  instrument would need its own calibration.
- Only 10 samples were used for A0 4 nm and 7 for A0 2 nm. Unusual surfaces (very tall or steep features,
  contamination) are outside the calibration domain.

## 11. Files

- `afmac/c5x/`: features, data loaders, calibration curves, models A-E, geometry, inference, CLI.
- `scripts/c5x_calibrate.py`: labelled calibration harness (resumable).
- `scripts/c5x_offline.py`: grouped CV for A-E (LOSO, LOFO, leave-radius-out, combined), transfer test,
  sample independence.
- `scripts/c5x_select.py`: selection study (two-stage, AC160, A0 30 nm, prefix).
- `scripts/c5x_build_model.py`: freeze the model with provenance.
- `scripts/c5x_blind.py`: blind, same-tip and AC160 blind sets, and `--score`.
- `scripts/c5x_figures.py`: figures in `results/c5x/figures/`.
- `notebooks/C5_tip_estimation.ipynb`: beginner walk-through.
- `tests/test_c5x.py`: unit, leakage and inference tests.
