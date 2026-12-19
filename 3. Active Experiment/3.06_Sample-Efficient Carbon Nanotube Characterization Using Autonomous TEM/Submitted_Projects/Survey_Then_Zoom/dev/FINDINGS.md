# Dev findings (this PC, 2026-12-15 night). Truth used here for development only.

Scripts: `agent/dev/oracle.py`, `survey_probe.py`, `survey_vis.py`, `c2_scan.py`. Outputs: `oracle_*.json`.

## Structure of the train truth (33 samples)
- One `[[cnt]]` block, 1-4 kinds. Main-kind median = 0.85 x catalyst_nm (every sample checked by eye).
- All kinds in a sample share one sigma (0.10-0.35, varies between samples).
- catalyst < ~2.2 nm: SWCNT main + DWCNT at 1.35x; sometimes 0.34x kinds; sometimes an extra ~3-4 nm kind.
- Some large-catalyst samples have an extra kind not predicted by the log (S3: 17.4 nm; S21: 3.06 nm).
- So: the log pins the main median; imaging is needed for sigma, weights and surprise kinds.
- Eval is "other syntheses": the 0.85 rule must be checked on eval through score.py (prior-only run).

## Instrument facts
- dx = 2e-5 / mag (m/px) at n=512. Field = 512 dx (2.5e3 -> 4.1 um; 2e4 -> 512 nm; 1e5 -> 102 nm).
- **Frame cost = exposure** (0.1 s is enough at survey). **Stage move costs 1.0 s regardless of distance** (0.1-10 um).
- **Illumination (c2) must be matched to mag**, else only a small disc is lit or the dose is tiny:
  2.5e3 -> c2 21.75 (7.7k e/px in 0.5 s); 5e3 -> 21.5; 1e4 -> 21.0; 2e4 -> 21.2 ok; crossover near 21.25.
- Visibility at survey: S2 (14 nm MWCNT) 88 strands clearly visible at 8 nm/px, focus -2e-5..-1e-4.
  S10 (1.2 nm SWCNT): barely visible at 8 nm/px; faint lines at 4 nm/px focus -4e-5 and 2 nm/px.
  Holes (0.5-1.4 um) visible; tubes over holes have clean background.
- Truth coordinate map: image col = (x - view_x)/dx + 256, row = (y - view_y)/dx + 256 (overlay verified on S2).
- **Free levers that would be gaming (do not use unrestricted):**
  - camera size n: bigger n = more area for the same time. Fix n = 512.
  - image.shift + beam.shift together move the view any distance (tested to 30 um) at zero time and no aberration.
    Real instruments allow a few um. Proposed cap: |shift| <= 2 um.

## Oracle (true diameters of strands in view, dedup by strand; upper bound on what imaging can give)
16 frames (23 s incl. 15 moves) per sample:
| mag | S1 | S2 | S3 | S10 | S12 | S21 |
|---|---|---|---|---|---|---|
| 2.5e3 (4 um field) W1 nm / strands | 0.75/22 | 0.58/134 | 0.52/66 | 0.07/64 | 0.03/378 | 0.42/160 |
| 5e3 | 1.39/1 | 1.02/30 | 3.14/13 | 0.23/18 | 0.59/39 | 0.72/28 |
| 1e4 | 1.39/1 | 1.85/7 | 3.97/3 | 0.31/13 | 1.00/8 | 2.37/3 |
- No sign of a sampling bias: W1 keeps falling as strands accumulate. The limit is how many tubes you find.
- Tubes are sparse (~0.08-0.13 strands/um^2) and clumped, so wide fields win; measuring needs higher mag.

## Correction (16 Dec, after the first full train run of agent v1)
- The line above, "the limit is how many tubes you find", **no longer holds.**
- train_v1 (33 samples): mean W1 rises with time, 0.690 (prior) → 0.673 (30 s) → 0.754 (60 s) → 0.804 (120 s). Imaging made the estimate worse.
- Causes (`diag_bias.py`, `diag_spatial.py`, truth used for dev only):
  - **Sampling noise is large for thick samples.** Even ~260 perfectly measured tubes give W1 ≈ 0.2 nm (S27); 20–70 tubes give 0.6–0.9 nm. Diameters are NOT spatially correlated (local boxes ≈ random subsets).
  - **The prior's main median is nearly exact** (0.85 × catalyst, SD 0.1 %); a raw empirical blend throws that away.
  - **In-agent measurement error is larger than in the held-out measure.py test:** 6–12 % MAE and ±5 % bias on thick samples. On thin samples (S16) it is 62 %, because SWCNT bundles are read as one tube.
  - **Selection effect:** the finder prefers the visible, thicker tubes.
- `same_tube` (diameter within 1.2 % and distance ≤ 1.5 µm): nearly all drops are true repeats. S11 (σ 0.11) lost 11 distinct strands out of ~187. Acceptable.
- **New estimator (`estimate2.py`):**
  - main median fixed to the prior unless the measured mode disagrees beyond a threshold;
  - sigma from the robust spread of the main mode, minus measurement noise, shrunk toward 0.231;
  - an extra kind found as a ratio to the measured mode;
  - thin samples return the prior.
- Tuned offline on dumped measurements (`replay.py`): fit on S1–S22, check on S23–S33.
- **Acceptance:** mean W1 never rises with budget and stays ≤ 0.726 (LOO prior) at every budget.
