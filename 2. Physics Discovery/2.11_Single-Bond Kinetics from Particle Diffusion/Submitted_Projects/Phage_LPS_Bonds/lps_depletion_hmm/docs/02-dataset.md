# Dataset — challenge 2.11

## Source, licence and integrity

**Conca, D. V., & Bally, M. (2026). *Questions Hackaton December 2026*** [Data set]. Zenodo, v0,
published 2026-12-07. <https://doi.org/10.5281/zenodo.24957323>. Licence **CC BY 4.0**: cite it
on anything shared (code, summary, video).

The record holds two archives. Challenge 2.11 uses only the first:

| Archive | Bytes | MD5 | Used by |
|---|---:|---|---|
| `Phage_tracking_kinetics_hackaton.zip` | 636,623,776 | `16cca1c05ed7f1a813003d18117a3ddb` | **2.11** (this project) |
| `SARS2_surface_dynamics_hackathon.zip` | 1,249,869,213 | `e7eff7a19ed71bbe781d1dfa9c921a0f` | 1.26 |

`bash scripts/download_data.sh` downloads the archive, checks size and MD5, tests every CRC,
extracts it to `data/raw/Phage_tracking_kinetics_hackaton/` and makes that tree read-only.
`bash scripts/download_data.sh --verify` re-checks the archive and the extraction (176 entries:
166 files and 10 folders). **Verified on 15 December 2026**: MD5 matches Zenodo v0, CRC OK.

`data/` is git-ignored. Never commit raw data or redistribute it outside the citation.

## Layout

```
data/raw/Phage_tracking_kinetics_hackaton/public/      (= bondkin.DATA_ROOT, ~755 MB on disk)
├── README.md                     task statement (verbatim copy: docs/challenge/dataset_README.md)
├── score.py                      organisers' scorer (verbatim copy: docs/challenge/score.py;
│                                 analysed in docs/06-submission.md)
├── conditions.csv                15 known conditions
├── submission_template_data.csv  movie_id + empty kon, koff, kdig, D_anchor (75 rows)
├── submission_template_test.csv  same for the 75 test movies
├── data/               movies.csv (with condition_id) + tracks/<movie_id>.parquet   75 movies
├── test/               movies.csv (no condition_id)   + tracks/<movie_id>.parquet   75 movies
├── examples_bonds/     movies.csv + tracks/ with a `bonds` column                     3 movies
└── examples_kinetics/  movies.csv + kinetics.csv (true parameters) + tracks/          3 movies
```

Readers: `bondkin.load_conditions()`, `load_movies(set)`, `load_tracks(set, movie_id)`,
`load_kinetics_truth()` (all read-only). Full generated inventory: `scripts/py
scripts/inspect_dataset.py -o docs/_inventory.md` (about 7 s; the output is git-ignored).

## Tables

### `conditions.csv` (15 rows)

| condition | particle | N | rel. particle conc. | rel. LPS conc. | dt (s) | noise | what it varies (our reading) |
|---|---|---:|---:|---:|---:|---|---|
| C01 | 9NA | **18** | 1 | 1 | 1 | standard | N = 18 picture |
| C02 | P22 | 6 | **6** | 1 | 1 | standard | P22, many particles |
| C03 | P22 | **18** | 0.167 | 1 | 1 | standard | P22, N = 18, few particles |
| C04 | 9NA | 6 | 1 | 1 | 1 | standard | reference settings |
| C05 | 9NA | 6 | 1 | 1 | 1 | **high** | localisation noise |
| C06 | P22 | 6 | 1 | 1 | 1 | standard | P22 reference |
| C07 | 9NA | 6 | **0.167** | 1 | 1 | standard | few particles |
| C08 | 9NA | 6 | 1 | **6** | 1 | standard | much LPS |
| C09 | 9NA | 6 | 1 | 1 | 1 | standard | reference settings |
| C10 | 9NA | 6 | 1 | 1 | **0.2** | standard | fast frames |
| C11 | 9NA | 6 | 1 | 1 | **5** | standard | slow frames |
| C12 | 9NA | 6 | 1 | 1 | 1 | standard | reference settings |
| C13 | 9NA | 6 | **6** | 1 | 1 | standard | many particles |
| C14 | P22 | 6 | **0.167** | 1 | 1 | standard | P22, few particles |
| C15 | 9NA | 6 | **6** | **0.167** | 1 | standard | many particles, little LPS |

All conditions: movie length 3600 s, field 100 µm. **C04, C09 and C12 have identical known
settings**, and C05 differs from them only in noise; their hidden parameters differ (see
`examples_kinetics`: C12 has kdig = 0, C09 does not).

### `movies.csv` (per set)

Columns: `movie_id, dt_s, n_frames, label_fraction, n_tracks` (+ `condition_id` except in `test/`).
`n_frames = 3600 / dt_s` (18,000 at 0.2 s, 3,600 at 1 s, 720 at 5 s).

| Set | Movies | Tracks | Positions | label_fraction | Notes |
|---|---:|---:|---:|---|---|
| `data` | 75 | 37,532 | 28,022,954 | 0.023–1.0 (22 movies at 1.0) | 5 movies per condition |
| `test` | 75 | 39,750 | 28,189,652 | 0.0246–1.0 (21 movies at 1.0) | shuffled, no condition_id; 5 at dt 0.2 s, 5 at 5 s, 65 at 1 s |
| `examples_bonds` | 3 | 1,412 | 1,109,999 | 0.143–0.428 | conditions C09, C12, C06 |
| `examples_kinetics` | 3 | 1,987 | 1,091,224 | 0.212–0.684 | conditions C09, C12, C06 |

The test frame times (5 movies each at 0.2 s and 5 s) match C10 and C11 exactly, which suggests
(not stated) that the test set also has 5 movies per condition. No movie_id appears in two sets.
`label_fraction` is 1.0 for every movie of C03, C07, C14, C15 and for some of C06 and C09; it is
very low (0.02–0.03) in C08.

### `examples_kinetics/kinetics.csv` (truth for 3 movies)

| movie | condition | kon (1/s) | koff (1/s) | kdig (1/s) | D_anchor (µm²/s) |
|---|---|---:|---:|---:|---:|
| SAUJ7P | C09 | 0.01689 | 0.00926 | 0.01121 | 0.668 |
| FZKVZK | C12 | 0.00648 | 0.00381 | **0** | 0.608 |
| X6BIQ3 | C06 | 0.00822 | 0.00283 | 0.00775 | 0.401 |

Order of magnitude: rates 10⁻³–10⁻² s⁻¹ (dwell times of tens to hundreds of seconds),
D_anchor ≈ 0.4–0.7 µm²/s. D_anchor differs between movies of the same condition.

### `tracks/<movie_id>.parquet`

| Column | Type | Unit | Notes |
|---|---|---|---|
| `movie_id` | str | — | constant per file |
| `track_id` | int | — | unique within a movie |
| `frame` | int | — | 1 … n_frames − 1 observed; frame 0 never appears |
| `t_s` | float | s | exactly `frame · dt_s` (checked on every row) |
| `x_um`, `y_um` | float32 | µm | can lie outside the 0–100 µm field (−80 to 189 µm seen); stored as float32 in all 156 files (difference in float64) |
| `bonds` | int | — | `examples_bonds` only; 1 … N |

## Verified structure (15 December 2026)

Checked on all 156 movie files with `scripts/inspect_dataset.py` and ad hoc checks in the setup
session. Numbers are from the files.

1. **Clean tables.** Columns as documented in every file; no NaN, no duplicated
   (track_id, frame); rows already sorted by (track_id, frame) in 156/156 files (WP1 check); `n_tracks` in `movies.csv` equals the file in all 156 movies; every movie
   listed has a file and vice versa.
2. **No left censoring.** No track starts at frame 0 in any movie (the surface starts empty).
   Every track starts at a landing.
3. **Tracks are not cut at the field border.** ≥ 99.3 % of first positions are inside
   0–100 µm (landing in the field), but tracks continue far outside it. Track ends are therefore
   **detachment or end of movie**, not leaving the field.
4. **Right censoring is common and condition-dependent.** The share of tracks still present at
   the last frame ranges from 2 % (C15) to 96 % (C08) per movie; per-condition means: C08 91 %,
   C12 78 %, C04 64 %, C01 48 %, C03 34 %, C07 34 %, … C02 9 %, C15 2.5 %.
5. **Gaps.** Positions are missing inside tracks: 2.5 % of frames on average (max 4.9 % in a
   movie), 2.7 % of steps span a gap, gaps up to 5–6 frames. The bond count can change across a
   gap. The HMM must handle unequal time steps.
6. **Short tracks were removed.** No track has fewer than 5 positions; the shortest track
   of a movie has 5 positions in most movies and up to 22 in a few (a selection rule we infer;
   not stated). Longest: the full movie (3,600 frames at 1 s, ~17,600 at
   0.2 s).
7. **examples_bonds** (8PXAOX C09, BWPU3Z C12, 9HV39E C06; all N = 6, dt = 1 s):
   - bonds take every value 1–6; occupancy peaks at 3 (C09, C06) or 4–5 (C12, the movie with
     kdig = 0 in its condition's kinetics example);
   - over consecutive frames the bond count changes by ±1 in 97.9 %, 99.5 % and 98.6 % of the
     changes, but ±2 (and rarely ±3) also occur: **several events can fall within one 1-s
     frame**;
   - **first bond count is 1** in 504/529, 219/220, 646/663 tracks; all the others start at 2
     (landing plus a second bond before the first recorded frame);
   - tracks ending before the last frame end at bonds = 1 in 375/406, 20/23, 494/520; the
     others end at 2 (mostly) or 3–6 (a handful).
8. **D(k) is not D_anchor/k.** The noise-corrected (lag-1 covariance) per-frame diffusion
   coefficient at fixed k, from steps where k did not change:

   | movie | D(1) | D(2) | D(3) | D(4) | D(5) | D(6) | D(k)·k for k = 1 → 6 |
   |---|---:|---:|---:|---:|---:|---:|---|
   | 8PXAOX (C09) | 0.448 | 0.256 | 0.179 | 0.135 | 0.107 | 0.093 | 0.45 → 0.56 |
   | BWPU3Z (C12) | 0.395 | 0.217 | 0.151 | 0.114 | 0.093 | 0.078 | 0.39 → 0.47 |
   | 9HV39E (C06) | 0.557 | 0.308 | 0.212 | 0.161 | 0.130 | 0.107 | 0.56 → 0.64 |

   (µm²/s.) The form **D(k) = D(1) / (1 + β (k − 1))** fits each movie to within 0.6–2.6 % with
   β = 0.77, 0.82, 0.82; a power law D(1)·k^−α (α ≈ 0.86–0.89) is worse (3–5 %), and
   D_anchor/k + constant is worse still (7–8 %). **Preliminary**: three movies, one dt, N = 6,
   a simple estimator; it must be re-derived with the HMM and checked at N = 18 indirectly.
   The same law written against the scored parameter D_anchor is item 11.
9. **Positional noise is small at dt = 1 s.** The lag-1 covariance of displacements at fixed
   k is between −0.009 and +0.002 µm² per axis (white noise variance of order 0.01 µm² or less),
   against step variances of 0.16–1.1 µm². The effect of `noise = high` (C05) is not measured yet.
10. **D_anchor varies by movie.** D(1) is 0.39–0.56 µm²/s in the bond examples and D_anchor is
    0.40–0.67 µm²/s in the kinetics examples, with no shared movie. Whether the empirical D(1)
    equals D_anchor (no wobble bias) can be checked on `examples_kinetics` by estimating D on the
    first frames after landing (k = 1). Checked in the planning session: it does not (item 11).

### Added by the planning session (15 December 2026, probes P1–P5)

Scripts in `scripts/probes/`, outputs in `results/tables/probes/` (regenerate with
`scripts/py scripts/probes/<name>.py`). The bond examples are used with their true k; everything
here is in-sample and descriptive. The model built on these facts is in
[`07-model-and-methods.md`](07-model-and-methods.md).

11. **The ladder is D(k) = D_anchor/(k + δ), and the mobility with one bond is not D_anchor.**
    1/D(k) is linear in k in the three bond examples (largest residual 0.4–1.5 %):
    D(1)/D(k) = 1, 1.80–1.83, 2.56–2.67, 3.37–3.51, 4.15–4.31, 4.95–5.25 for k = 1…6; weighted
    fits give δ = 0.27, 0.24, 0.20 (P1). This is item 8's law with β = 1/(1 + δ). In the
    kinetics examples the mean D of the first step of every track is 0.79, 0.76 and 0.87 of the
    **true** D_anchor (P3), close to what δ ≈ 0.25 predicts (D(1) = D_anchor/1.25). Submitting
    D(1) as D_anchor would cost about 0.1 log10 per movie.
12. **Each particle has its own mobility scale.** Per-track D relative to the movie ladder
    (true k) has a standard deviation of 0.131–0.138 after removing sampling noise, and the
    scale of a track correlates 0.72–0.87 between its k = 2, 3 and 4 segments (P4). The README
    mentions a spread of the rates only.
13. **Particle spread of the rates is visible**: with the true k, the binding rate per free
    site rises with k (0.0157 → 0.0189 1/s from k = 1 to 5 in 8PXAOX; 0.0096 → 0.0116 in
    9HV39E), because particles that bind faster sit at higher k. The loss rate per bond is flat
    in k and in time (P1).
14. **Gaps are random with a per-movie probability.** The share of missing frames inside
    tracks is 0.05–4.9 % depending on the movie (P5; 4.2–4.4 %, 0.9 % and 3.4–3.5 % in the bond
    examples) and does not depend on k (P1). Steps across a gap have the variance expected for
    their Δt (P1).
15. **Positional noise by condition** (lag-1 covariance of consecutive displacements, P5):
    condition means between about 0 and 0.001 µm² per axis in standard conditions (standard
    error per movie 0.0003–0.0008 µm² at dt = 1 s); 0.0002–0.00065 µm² per movie at dt = 0.2 s
    (C10, standard error 0.00003–0.00005); 0.0016–0.0058 µm² per movie in C05 (`noise = high`).
    It differs between movies of one condition.
16. **Positions sample a continuous path.** A step during which k goes 1 → 2 has a variance of
    0.74 µm² per axis in 8PXAOX, between the k = 1 (0.91) and k = 2 (0.51) levels; there is no
    extra jump when a bond forms or breaks (P1). Displacements at fixed k are Gaussian up to
    the particle spread (kurtosis 3.03–3.10).
17. **LPS depletion with the true k.** The binding rate per free site falls from 0.0183 to
    0.0154 1/s between the first and the last ten minutes of 8PXAOX (C09) and stays flat in
    BWPU3Z (C12) and 9HV39E (C06) (P1). The integral of the bonds held by all particles over the
    hour is 3.2·10⁶, 1.2·10⁷ and 2.5·10⁶ bond·s in the three movies.
18. **Landings scale with the concentrations and decline where depletion is expected** (P5).
    n_tracks/label_fraction, mean per condition: 1,016–1,409 at reference settings (C01, C04,
    C05, C06, C09, C10, C11, C12), 6,004–7,316 in C02, C08, C13, 197–231 in C03, C07, C14, and
    1,154 in C15 (6 × 0.167). Landings in the last 20 min over the first 20 min, mean per
    condition: 0.68–0.73 in C01, C02, C08, C13; 0.87–0.88 in C10, C11; 0.91–0.97 in C03, C04,
    C05, C06, C09; 1.00–1.12 in C07, C12, C14, C15.
19. **Movies of one condition have different parameters.** Loss rate with the true k against
    the kinetics example of the same condition: 0.0140 vs 0.0205 1/s (C09), 0.0027 vs 0.0038
    (C12), 0.0107 vs 0.0106 (C06) (P1). First-step D ranges from 0.28 to 0.66 µm²/s over the
    75 `data/` movies (P5).
20. **File size looks capped.** Every dt = 1 s movie with label_fraction < 1 has
    3.3–3.9·10⁵ positions, which suggests label_fraction was chosen to cap the output
    (inventory). Not stated anywhere.

### Added by WP2 (15 December 2026, `scripts/fit_emission.py`, in-sample)

Model and numbers in [`07-model-and-methods.md`](07-model-and-methods.md) § 1 (items 2–4, 7, 13);
full tables in `results/tables/emission_models.md` (generated).

21. **The ladder offset δ differs between the bond examples.** D(k) = D_anchor/(k + δ) is as
    good as a free level per k in all three; δ = 0.262 ± 0.009 for 9NA (C09, C12 examples) and
    0.184 ± 0.010 for P22 (C06 example); D(1) = D_anchor/(1 + δ). The kinetics examples agree
    roughly (first-step D against the true D_anchor and rates). **Revised in WP3:** δ fitted
    freely per movie over 46 movies shows no phage separation and a between-movie spread of
    0.06–0.25 within conditions (07 § 1 item 3). **Settled in WP4 (gate G1):** on twins with one
    true δ the free δ is unbiased with sd 0.020, so the variation between real movies is real
    (δ differs by movie, or a non-M1 effect enters it the same way) and δ is fitted per movie.
22. **Particle mobility scale:** lognormal (or gamma) with sd 0.133 ± 0.003, the same in the
    three movies; not uniform; independent of track length and of the bonds held.
23. **Particle spread of the rates:** sd ≈ 0.18 for binding and ≈ 0.145 for loss (gamma);
    largest loss spread (0.206) in the C12 example.
24. **The mobility drifts during a movie:** +7.6 %/h (8PXAOX), +0.8 %/h (BWPU3Z), +3.6 %/h
    (9HV39E) at fixed k. Cause unknown.
25. **Noise by bond count:** flat in k at k ≥ 2 (≤ 0.001 µm²); 0.0066 ± 0.0027 µm² at k = 1
    (weak evidence).
26. Steps where k changes by 2 or more between frames: 725, 52 and 343 in the three bond
    examples (0.01–0.2 % of steps); left out of the emission fit.

### Added by WP4 (15 December 2026, twins of the examples, `results/tables/twin_examples_summary.md`)

27. **Landings fall during C12 movies:** 196 tracks start in the first 20 min and 136 in the last
    20 min of the two C12 examples together (z = −3.3), although FZKVZK has kdig = 0; the C09
    and C06 examples are flat. Not explained by LPS cleavage.
28. **BWPU3Z (C12) has few short tracks:** 10 % of its tracks last < 212 s, against 102 ± 22 s
    in twins at its fitted rates.

### Added by WP5 (16 December 2026, depletion profiles of all 156 movies, model-based)

29. **The binding rate at c = 1 scales with the LPS concentration:** kon0 (the profile's rate at
    the start of the movie) is 0.099–0.145 1/s in C08 (6× LPS), 0.0021–0.0029 in C15 (1/6 LPS)
    and 0.0028–0.030 in all other conditions (`results/tables/lref_calibration.md`). With a few
    other features it identifies rel_lps_conc of all 81 movies with known conditions.
30. **LPS depletion follows the bond load:** the binding clock's c(T), as condition medians, is
    0.47 (C08, 6× LPS), 0.57 (C13) and 0.67 (C02) at 6× particles, 0.70 in C01 (N = 18), 0.77 in
    C04, 0.85–0.94 at the other reference settings (C05, C06, C09, C10, C11), 0.94–0.97 at 1/6
    particles or 1/6 LPS (C03, C07, C15) and 1.00 in C12 and C14. Across the 81 movies with
    known conditions 1 − c(T) grows with kloss·A(T)/rel_lps_conc (slope 3.35·10⁻⁶ ± 0.08·10⁻⁶,
    offset −0.018 ± 0.007), with 7.6 × more scatter than the profiles' intervals: the slope is
    f/L_ref per movie, and f = kdig/kloss differs between movies (`07` § 7.1). Model-based (M1
    with rate spread and drift, converged clock).
31. **The landing rate is not a clean cleavage clock:** it agrees with the binding clock where
    depletion is strong (19 of 20 movies) but falls in FZKVZK (kdig = 0; c(T) = 0.60 from
    landings), continuing finding 27.
32. **Mobility drift is common:** fitted per movie in the depletion clock, the relative change
    of D over the movie is −0.14…+0.33 (median +0.025) over 156 movies, largest in C08 and C01
    (condition medians +0.16, +0.15).
33. **C04 depletes LPS despite slow loss:** its c(T) is 0.76–0.93 (median 0.77) with kloss ≈
    0.0026 1/s, the slowest loss of all conditions but C12. With koff ≥ 0, two C04 movies
    (H96AER, P1RW7A) allow L_ref ≤ 1.3·10⁵ and 1.8·10⁵ bonds: they set the population bound,
    and if L_ref is near that, most of C04's loss is cleavage. C12, with the same known
    settings, shows no depletion (c(T) = 1.00) — the two conditions differ in their hidden
    rates, not only in their loss rate.

## Descriptive hints, not conclusions

- **Track survival separates the "same settings" conditions.** C04 and C12 keep most particles
  to the end of the movie (64 % and 78 % of tracks reach the last frame; median track 1,085 s
  and 1,406 s), C09 does not (20 %; median 359 s). With kdig = 0 known for C12, this suggests C04
  also has low loss rates; C09 has fast turnover. (Median track durations are medians of the
  per-movie medians.) To be estimated, not assumed.
- **Landing counts are too noisy to read c(t) per movie.** The ratio of landings in the last
  20 min to the first 20 min ranges 0.35–1.35 between movies; condition means range 0.68 (C13)
  to 1.12 (C07). In the two C12 example movies landings fall by about 30 % over the hour (first
  against last 20 min: 91 → 62 in BWPU3Z, 105 → 74 in FZKVZK; item 27), but across
  the five C12 movies of `data/` the ratio is 0.71–1.32 (mean 1.05): no systematic decline.
  The decay of c(t) will have to be read from the binding events, pooled over all tracks of a
  movie, rather than from landings alone. At the level of a condition the landing ratio does
  carry signal (item 18).

## Handling rules

1. `data/raw/` is **read-only** (enforced by file permissions after extraction and by a `deny`
   rule in `.claude/settings.json`). Derived tables go to `data/interim/` (regenerable) or
   `data/processed/`.
2. Every position of every track needs a bond answer: never drop rows from the tracks you
   predict on. Filters are allowed only for **fitting**, and must be counted and reported.
3. Units: µm, s, µm²/s, s⁻¹. Use each movie's own `dt_s`; never assume 1 s.
4. Unequal steps: compute Δt from `frame` (or `t_s`), not from row order.
5. Treat `test/` as blind: no tuning on it, no peeking at score-like statistics.
6. The examples are the only ground truth. Do not report a method's accuracy on the movies it
   was tuned on as if it were held out; keep a simulation-based validation as well.

## Open questions (data)

See also the list in [`00-problem-statement.md`](00-problem-statement.md#open-questions-for-the-challenge-contact).

1. Is the minimum track length of 5 positions a deliberate filter? It removes particles that
   detach within ~5 frames, which biases the kinetics slightly.
2. What causes the gaps: blinking, missed detections, or a deliberate thinning?
3. What does `noise = high` change exactly (localisation σ only, or also wobble)?
4. Does c(t) count only digested LPS (README) or also LPS held by bound particles?
