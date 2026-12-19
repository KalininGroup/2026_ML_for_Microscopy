# Master plan — challenge 2.11

Deadline: **17 December 2026, 23:59 EST** (18 December 00:59 Bolivia, 05:59 Central Europe).
Rewritten on 15 December 2026, 17:10 Bolivia time, after a planning session that measured the
example movies (probes P1–P5). It replaces the first plan of the setup session.

Companion: [`07-model-and-methods.md`](07-model-and-methods.md) holds the equations, algorithms
and module interfaces. This file says **what to build, in which order, how to know it is done,
and what to do when it is not**.

## 0. How to use this document

A new Claude Code session starts here:

1. Read `CLAUDE.md`, then § 3 (status board) and § 8 (schedule) of this file.
2. Take the first work package (WP) of § 6 whose status is not `done` and whose dependencies
   are `done`. Read its section and the sections of `07-model-and-methods.md` it names.
3. Follow the session protocol of § 9. One WP per session when possible.
4. Before stopping: update the status board, the score log and the docs, and say what the next
   session should do.

If a result contradicts this plan, the result wins: write it down (§ 15) and change the plan.

## 1. What winning means

Two audiences, both must be served.

- **The scorer** (`score.py`): share of the 56 million positions with exactly the right bond
  count, and the mean absolute log10 error of kon, koff, kdig, D_anchor over 150 movies.
- **The jury**: a panel with a non-disclosed rubric focused on **domain understanding, physical
  significance and solution robustness**; deliverables are a ~2-minute video, a 1–2-page summary
  and public code.

A black-box classifier trained on three example movies can serve neither: it has no truth for
N = 18, dt = 0.2 s, dt = 5 s or high noise, and it explains nothing. Our position:
**we do not classify motion, we invert the experiment.** Every number we submit is the
output of an explicit physical model with units, an uncertainty and a check.

## 2. Strategy

### 2.1 Thesis

The dataset follows a generative model that the README states in words. We reconstruct that
model quantitatively from the examples (model M1, § 1 of `07`), build its exact likelihood,
and answer with the Bayes-optimal decision for the scorer's own metric. A simulator of the
same model (the *digital twin*) validates each step where the examples cannot.

### 2.2 Six signature ideas

These are what make the project more than an HMM. Each maps to work packages and to a figure.

| # | Idea | Why it matters | WP |
|---|---|---|---|
| 1 | **A mobility law read from the data:** D(k) = D_anchor/(k + δ), δ ≈ 0.25 in the probes (0.226 pooled in WP2; fitted per movie since v2, median 0.24) — friction adds per bond, plus a constant term worth about a quarter of an anchor. Consequence: the mobility seen with one bond is about 0.8·D_anchor, not D_anchor | physics discovery in the literal sense; taking D(1) for D_anchor would cost about 0.1 log10 (a factor 1.25) in every movie, and a 1/k ladder misplaces every level | WP2 |
| 2 | **Particles are individuals:** each has its own mobility scale (sd ≈ 13 %) and rate multipliers; we marginalise them instead of ignoring them | bond accuracy (0.48 → 0.49, 0.50 → 0.57, 0.54 → 0.56 in the prototype) and unbiased movie rates | WP3, WP7 |
| 3 | **Two clocks for cleavage:** only cleavage uses LPS up, so the binding rate *and* the landing rate decay together; a mass balance over all particles (visible or not) turns the decay into kdig | this is the only route to the koff/kdig split, and the agreement of two independent clocks is a model check the jury can see | WP5 |
| 4 | **The LPS inventory from a physical bound:** koff ≥ 0 in all 150 movies bounds the one constant that converts depletion into kdig, on top of the two calibration movies | removes the weakest link (a constant calibrated on two movies) | WP5, WP7 |
| 5 | **Score-aware Bayesian decisions:** posterior mode for bonds, posterior median in log space for rates, a joint koff/kdig choice that prices the risk of answering 0 | the scorer's asymmetric cost is handled by design, not by a tuned threshold | WP7 |
| 6 | **A digital twin with a Bayes ceiling:** on simulated movies the exact decoder is optimal; if the real examples reach the same accuracy, the remaining errors are irreducible and we can say so. The twin also yields an identifiability atlas: which experimental designs can resolve kdig | robustness with a proof-like argument, and advice an experimentalist can use | WP4, WP9 |

### 2.3 What we deliberately do not do

- No neural decoder as the main method. Under M1 the exact posterior is optimal; a network
  could only match it. It is a gated stretch (S1) in case the twin shows M1 is incomplete.
- No condition-level answers. Classes are priors (rule 7 of `CLAUDE.md`).
- No tuning on `test/`. Test movies enter through their own likelihood and through the shared
  hierarchical prior, never through truth (there is none) nor through hand-set thresholds.
  Global constants come from the examples and the twin only.

## 3. Where we stand

### 3.1 Status board (update at the end of every session)

| WP | Title | Status | Evidence / where | Updated |
|---|---|---|---|---|
| WP0 | Data, loaders, inventory, documentation | done | `02-dataset.md`, `tests/test_io.py` | 15 Dec |
| — | Planning probes P1–P5 | done | `scripts/probes/`, `results/tables/probes/` | 15 Dec |
| WP1 | Submission plumbing, scoring harness, baseline (v0) | done | `prep`, `nuisance`, `submission`, `scoring`, `baseline` modules; 39 tests; v0 valid (150 files, 56,212,606 rows), archived `results/submissions/v0/`; score log row 1 | 15 Dec |
| WP2 | Emission law from the truth | done (item 7 moves to WP3, as planned) | `scripts/fit_emission.py` → `config/constants.toml`, `results/tables/emission_models.md`; `07` § 1 items 2–4, 7, 13; G1 triggered: δ per particle type | 15 Dec |
| WP3 | Inference engine and first HMM submission (v1) | done | `bondkin.generator.build_tables`, `bondkin.hmm`, `bondkin.fit`; `scripts/run_fit.py`, `run_decode.py`, `check_delta.py`; v1 installed and archived; G2 passed (0.560) | 15 Dec |
| WP4 | Digital twin, recovery, Bayes ceiling | done | `bondkin.simulate`, `scripts/run_twin.py`, `summarise_twin.py` → `results/tables/twin_examples_summary.md`; G3 passed (ceiling gap ≤ 0.008); G1 → δ per movie; kloss bias −5 % (to −9.5 %) for § 9.3 | 15 Dec |
| WP5 | LPS depletion, two clocks, κ profiles, L_ref | done | `bondkin.depletion` (leveled HMM tables, rate-spread nodes, drift term), `scripts/run_profiles.py`, `landing_profiles.py`, `kdig_from_profiles.py`, `run_depletion_twin.py`, `plot_depletion.py`; converged profiles of all 156 movies (`v2c`; the first, unconverged run `v2d` read false depletion and is superseded); 32 + 8 + 24 converged twins (τ = 1); G4 passed on strong classes (19/20) but the landing clock fails the kdig = 0 control → not used; § 6.5 variant rejected; two non-unimodal test profiles rescanned; G5 a narrow fail (bound/calibration 0.64 vs 0.67; the calibration is weak and contains the bound), joint L_ref = 1.72·10⁵ in `config/constants.toml`; v3 installed | 16 Dec |
| WP6 | Test movies: N and class | done (the N = 18 depletion profiles of the ten N = 18 test movies, `v4p18`, finished 17 Dec 05:23 UTC) | `bondkin.select`, `scripts/run_select.py` (fit/decide/adopt), `tests/test_select.py`; `results/tables/n_selection.md`, `data/processed/test_classes.csv`; N right in 81/81 known movies (with the class prior; 79/81 with equal odds); 10 test movies N = 18; G6: no mixing needed (smallest test |Λ| with N = 18 is 12.6); v4 installed | 17 Dec |
| WP7 | Hierarchy, decision layer, bias correction (v2, v3) | done (v5; re-run 17 Dec 07:30 UTC with all ten N = 18 profiles; last regenerated 10:24 UTC with the C10 kloss correction of WP8) | `bondkin.decide`, `bondkin.hierarchy`, `scripts/run_hierarchy.py`, `tests/test_decide.py`, `tests/test_hierarchy.py`; `results/tables/hierarchy_v5.md`, `kinetics_v5.csv`; examples kdig 0.569 → 0.077, koff 0.238 → 0.110 (first v5: 0.067, 0.100); class-consistent twins kdig 0.256 → 0.037 (first v5: 0.029), 90 % coverage 22/24; 13 exact kdig = 0 (12 C12 movies, two of them examples, + D3AN1V: 11 in the submission); koff/kdig intervals from the joint (f, kloss) posterior; G7: C08 kon/kloss and C09 kloss corrected | 17 Dec |
| WP8 | Hard settings: dt = 5 s, dt = 0.2 s, N = 18, high noise | done | `scripts/run_hard_twins.py` → `results/tables/twin_hard{,_more}_{rows,summary}`; `run_depletion_twin.py --only C15_hard C05_hard C11_hard C03_hard` → `depletion_twin_hard_*`, `--only C01_hard C10_hard --tag _hard2` → `depletion_twin_hard2_*`; no engine refinement passes G8 (fit = ceiling within 0.002 in every setting); per-class G7 corrections in `run_hierarchy.py` (C15, C11 kon/kloss; C03 kloss, D_anchor; C10 kloss, D_anchor; C01 none); validation table in `07` § 12.1 | 17 Dec |
| WP9 | Validation report, events, identifiability atlas, figures | done | `bondkin.events`, `scripts/run_validation.py` (events, reliability, ablation, coverage), `scripts/run_atlas.py`, `scripts/make_figures.py`, `tests/test_events.py`; `docs/08-results.md` (all numbers with command and flag); figures F1–F8; event F1 0.27 (twins 0.275); calibration error 0.016; coverage kon 0.89, kloss 0.83, kdig 0.92; atlas: one-factor-at-a-time (9 cells × 2), not factorial | 17 Dec |
| WP10 | Deliverables and hand-in | in progress | `deliverables/summary.md`, `deliverables/video_script.md`, README rewritten (results, reproduction), `notebooks/01_demo.ipynb` (executed, BWPU3Z: 0.589 exact, fit 57 s in the stored run, 85 s when it ran beside the test suite; five plots), `notebooks/02_results_tour.ipynb` (every result with its figure, from stored outputs), `bondkin.viz` (figures F1–F15, published under `docs/figures/`, F4 redrawn, animated F3; bond counts drawn on a reversed-viridis scale shared by F3, its animation, the demo's track figure and the explorer), interactive explorer `docs/explorer.html` (S2: 8 movies, 48 tracks), since 17 Dec built by `bondkin.explorer` and embedded in both notebooks (tour § 4, demo § 3), `results/tables/` and the kinetic answers of `submission/` versioned; 95 tests green (90 took 416 s before the explorer's five); open: licence, video recording, Google Docs copy, hand-in channel, Miro card, and which pipeline the team hands in (`origin/main` has its own v5; `06` part B) | 17 Dec |

Latest scores on the examples (organisers' `score.py`, `results/tables/scores_log.md`):

| version | bonds share exact (8PXAOX, 9HV39E, BWPU3Z) | kon | koff | kdig | D_anchor | in-sample |
|---|---|---|---|---|---|---|
| v0 baseline | 0.424 (0.399, 0.468, 0.406) | 0.165 | 0.285 | 0.462 | 0.023 | partly: δ and the first-step ratio come from probes on the examples; D_anchor is effectively in-sample (ratio measured on these three movies) |
| v1 HMM (WP3) | 0.560 (0.507, 0.580, 0.589) | 0.019 | 0.177 | 0.526 | 0.013 | partly: δ and τ_D were fitted on the bond examples with their truth (WP2); every movie's rates, D_anchor and scales are fitted without truth; the kinetics examples were used only to check |
| v2 = v1 + δ free per movie (G1) | 0.560 (0.507, 0.580, 0.589) | 0.026 | 0.181 | 0.524 | 0.004 | partly: τ_D from WP2; δ now fitted per movie without truth; the switch was decided on the twin (WP4), not on these scores |
| v3 = v2 bonds + WP5 kinetics | 0.560 (0.507, 0.580, 0.589) | 0.011 | 0.238 | 0.569 | 0.004 | partly: L_ref is calibrated on SAUJ7P and X6BIQ3 (two of these three movies); τ = 1 from twins, the bound from data/; f per movie from an interim prior (WP7 replaces it) |
| v4 = v3 + WP6 N for test | 0.560 (0.507, 0.580, 0.589) | 0.011 | 0.238 | 0.569 | 0.004 | as v3; identical on the examples by construction (their N is known): WP6 changes only test movies |
| v5 = v4 + WP7 hierarchy | 0.560 (0.507, 0.580, 0.589) | 0.005 | 0.100 | 0.067 | 0.004 | partly: L_ref still calibrated on SAUJ7P and X6BIQ3; the six examples are left out of the hyperparameter fit (predicted as new movies of their class) |
| v5 + WP8 corrections, 10/10 N = 18 profiles | 0.560 (0.507, 0.580, 0.589) | 0.005 | 0.110 | 0.077 | 0.004 | as v5; WP8 touches no example class (C06, C09, C12): koff/kdig moved because the global centre μ0 stepped 0.10 → 0.00 on its grid when 7LXU2J's N = 18 profile entered (hyperparameter softness) |

`submission/` holds v5 (valid; 150 files, 56,212,606 rows): v4 with the WP7 class hierarchy
over f = kdig/kloss and expected-loss decisions, the WP8 per-class twin corrections, and the
N = 18 depletion profiles of all ten N = 18 test movies (`v4p18`, finished 17 Dec 05:23 UTC;
regenerated 07:30 UTC, and once more at 10:24 UTC with the C10 kloss correction: manifest
10:23:50 UTC, example scores unchanged). The five C01-like ones show clear depletion (c(T) 0.64–0.85, f* 0.40–0.47),
the five C03-like ones little (c(T) 0.81–1.00, f* ≈ 0.51 from the class).
Before WP7: v4 = v3 with the WP6 N. Ten test movies
are N = 18 (their bonds change at 45–95 % of positions, ≈ 2.4 M positions); `n_binders` = the
inferred N. Their kon and kloss come from the N = 18 fit and their koff/kdig split from the
interim prior alone (f* = 0.335) until their N = 18 depletion profiles (`v4p18`) were in.
Previously (v3) test movies used N = 6. v3 takes kon, koff and kdig from the WP5 depletion profiles (converged clock,
`v2c`): kon improves (0.026 → 0.011) because the profile maximum re-fits the rates with the
rate spread and the drift; the koff/kdig split comes from an interim prior on f = kdig/kloss
that dominates in weakly depleted movies such as these three, so it is not better than v2's
fixed f = 0.5 here (kdig 0.569 vs 0.524, koff 0.238 vs 0.181; v2's 0.5 happens to sit near
their true f of 0.55, 0.73 and 0). These three movies cannot show the gain where it is
expected, in the 28 test movies whose own profile excludes c(T) = 1. The hierarchy of WP7 is
what should move the numbers of the weakly depleted ones.

### 3.2 What the planning session measured

All numbers are from the probes (prototype code, the six example movies, in-sample). Full list
with labels in § 1 of `07`; data facts in `02-dataset.md`.

1. The ladder is D(k) = D_anchor/(k + δ): 1/D(k) is linear in k within 0.4–1.5 %, with
   δ = 0.27, 0.24, 0.20 in the three bond examples; the first step of a track gives 0.76–0.87
   (mean 0.81) of the true D_anchor in the kinetics examples (P1, P3, P4).
2. Each particle has its own mobility scale, sd ≈ 0.13 (P4).
3. Gaps are random, per-movie probability 0.05–4.9 %, independent of k (P1, P5).
4. Positional noise is small: σ² ≲ 0.001 µm² on average in standard conditions, 0.0016–0.0058
   µm² per movie in C05; it differs between movies (P5).
5. With the true parameters and the corrected ladder, a prototype decoder gets **0.49, 0.57,
   0.56 share exact** on the three bond examples (0.48, 0.50, 0.54 without the mobility scale)
   (P4). In a C09-like movie a bond state lasts about ten frames, and neighbouring levels of
   the ladder differ by a factor 1.8 (k = 1, 2) down to 1.19 (k = 5, 6), so a score near
   0.5–0.6 at dt = 1 s, N = 6 is what the information allows. Expect more at
   dt = 0.2 s and much less at dt = 5 s and N = 18.
6. Plain EM does not converge in a useful number of iterations (P2); the truth is nearly a
   fixed point of the corrected model, within 2–10 % for the rates (P4).
7. Depletion at reference concentrations is small: with the true k, kon·c falls from 0.0183
   to 0.0154 1/s between the first and the last ten minutes of 8PXAOX (C09) and stays flat in
   BWPU3Z (C12) and 9HV39E (C06) (P1). The prototype's
   error on c(T) is about ±0.07, the size of the effect (P4). Landings fall by about 30 % over
   the hour in C01, C02, C08, C13 and not in C03, C07, C12, C14, C15 (P5).
8. One movie suggests L_ref ≈ 2.4·10⁵ LPS (P4); this is an order of magnitude, not a constant.
9. Movies of one condition differ: loss rate 0.0140 vs 0.0205 1/s in C09; first-step D from
   0.28 to 0.66 µm²/s across `data/` (P1, P5).
10. Machine: 28 cores, ~15 GB RAM. One prototype pass over a 3.5·10⁵-position movie costs
    about 0.1 s (P2).

### 3.3 Consequences

- kon, kloss and D_anchor are identifiable in every movie; the job is to remove biases.
- The kdig/koff split is identifiable per movie only where many particles digest (6× particle
  conditions, the N = 18 reference condition, C08). Elsewhere it needs pooling within the class
  and a decision under uncertainty. **This is where the parameter score is won or lost.**
- The bond score is capped by information, not by cleverness. The way to stand out is to reach
  the cap, prove it, and be best in the hard settings (N = 18, dt = 5 s) that a method trained
  on the examples cannot handle.

## 4. Targets

Goals to steer by, not results. "Examples" numbers are in-sample by construction.

| Quantity | v1 (16 Dec midday) | Final (v3) | Basis |
|---|---|---|---|
| Bonds, share exact, mean of the three bond examples | ≥ 0.52 | ≥ 0.55, and within 0.02 of the twin ceiling | prototype 0.49 / 0.57 / 0.56 with truth-derived parameters |
| kon, kloss (= koff + kdig) on `examples_kinetics` | within 15 % | within 6 % (≤ 0.025 log10) | fixed-point bias 2–10 % before correction |
| D_anchor on `examples_kinetics` | ≤ 0.04 log10 | ≤ 0.02 log10 | sampling error of a first-step estimate ≈ 1/√n_tracks; the full fit uses every step |
| kdig = 0 call for FZKVZK | hedged | correct | |
| kdig for SAUJ7P, X6BIQ3 | hedged | within a factor 2 | calibration movies: in-sample |
| Twin, all 15 class settings | — | scores per class reported, intervals calibrated | WP9 |
| Complete valid `submission/` | from v0 on, always | | |

## 5. Architecture

```
tracks ─► prep ─► nuisance (σ², p_gap, first-step D)
                    │
                    ▼
   global constants (δ, τ_D; WP2) ─► per-movie fit (kon, kloss, D_anchor | κ)  ◄─┐
                                         │                                       │ refresh A(t), ŝ
                                         ├─► posterior of k per position ────────┘
                                         │        │
                                         │        └─► decide_bonds ─► submission/bonds/<movie>.csv
                                         ▼
                             κ profile: binding clock + landing clock
                                         │
            N and class (test) ─► hierarchy over movies + L_ref ─► posterior of (kon, kloss, f, D_anchor)
                                         │
                                         ▼
                 twin bias correction ─► decide_params ─► submission/params_{data,test}.csv

digital twin (same model, known truth) ─► recovery tests · Bayes ceiling · zero-call calibration
                                          · bias correction · identifiability atlas
```

Artefacts on disk (git-ignored, except `results/tables/` and the kinetic answers and manifest
of `submission/`, versioned since 17 Dec; § 15):

| Path | Content |
|---|---|
| `data/interim/steps/<set>/<movie_id>.npz` | step arrays per movie |
| `data/processed/fits/<movie_id>.json` | fitted parameters, errors, log-likelihood, N, timings, code version |
| `data/processed/profiles/<movie_id>.parquet` | κ grid with ℓ_bind, ℓ_land and the re-fitted rates |
| `data/processed/posteriors/<movie_id>.parquet` | per position: P(k), mode, mean |
| `data/processed/twin/<suite>/…` | twin movies in the dataset's format, with truth |
| `results/tables/scores_log.md` | one line per scoring run |
| `results/submissions/v<N>/` | archived copy of every submission with its manifest |
| `submission/` | the current answer folder |

## 6. Work packages

Each WP lists: goal, dependencies, what to build (module names are binding, see § 13 of `07`),
checks ("done when"), a time-box, and the fallback. Time-boxes are for a focused session.

### WP1 — Submission plumbing, scoring harness, baseline (v0)

**Goal.** A complete, valid `submission/` and a one-command score on the examples. From this
point on there is always something to hand in.
**Depends on:** WP0. **Time-box:** 2.5 h.

Build:
- `bondkin/prep.py` — `prepare_movie(set, movie_id)`: sorted tracks → step arrays (track
  offsets, Δframe, Δt_s from the movie's `dt_s`, r²_um2, frame of each position, censoring
  flag), cached under `data/interim/steps/`.
- `bondkin/nuisance.py` — σ² from the lag-1 covariance of consecutive displacements, p_gap from
  missing frames inside tracks, first-step D.
- `bondkin/submission.py` — `write_bonds`, `write_params`, `validate(folder)`: 150 bond files,
  each with exactly the (track_id, frame) rows of its tracks file, integer bonds in 1…N;
  both parameter files in template order, finite and ≥ 0; optional `n_binders` column.
- `bondkin/scoring.py` + `scripts/score_examples.py` — run the organisers' `score.py`
  (the copy under `data/raw/`, as a subprocess, unmodified) on `results/examples/…`, parse the
  output, append one line to `results/tables/scores_log.md` (date, commit or "uncommitted",
  what, per-movie and overall bonds scores, per-parameter errors, in-sample flag).
- `scripts/run_baseline.py` — baseline bonds: windowed D (±10 frames in time, gaps respected)
  snapped in log space to the ladder D_anchor/(k + 0.25), with D_anchor = first-step D / 0.81
  (probe P3). Baseline parameters: D_anchor as above; kon and kloss from the event counts and exposures
  of the baseline path; koff/kdig from `decide.py` in its prior-only mode (see WP7; until it
  exists, kdig = 0.5·kloss with a comment that this is a placeholder). N from the condition in
  `data/`; in `test/` use N = 6 and flag it in the manifest.
- `scripts/make_submission.py` — assemble, validate, archive to `results/submissions/v0/`.
- Tests: `tests/test_submission.py` (round trip, validator catches a missing row, a 0, a 7 at
  N = 6, a NaN), `tests/test_prep.py` (Δt across gaps, no step across tracks).

Done when: `validate()` passes for all 150 movies; both example scores are in the score log;
`submission/` is archived as v0. The baseline's scores are the floor every later version beats.

Fallback: none needed; this is plumbing. If the baseline's kon/kloss are poor, leave them: v1
replaces them.

### WP2 — Emission law from the truth

**Goal.** Fix the global constants of the motion model with a proper likelihood, using the true
k of `examples_bonds`. **Depends on:** WP1 (prep). **Time-box:** 2.5 h.
**Read:** `07` § 1 (items 3–8), § 3.3, § 4.

Build (`bondkin/ladder.py`, `scripts/fit_emission.py`, results in `config/constants.toml`):
1. Per movie and pooled, maximise the likelihood of all steps given the true k at both ends
   (pair variance = mean of the two levels for steps where k changes by ±1) over D_anchor-free
   ladders: (a) D₁/(k + δ)-type with δ free, (b) D₁/k, (c) D₁·k^(−α), (d) D₁/(1 + γ ln k). Report
   ΔlogL and AIC with a track bootstrap (seed 2611, 200 resamples). Expected: (a) with δ ≈ 0.25.
2. Leave-one-movie-out: δ from two movies, likelihood on the third.
3. Particle mobility scale: per-track scale given the true k; deconvolve sampling noise; fit
   log-normal and uniform shapes; store the shape and τ_D. Check that s does not depend on
   track length or landing time.
4. Particle rate spread: per-track up and loss rates with the true k (Poisson-gamma or
   deconvolved moments) → τ_on, τ_loss; test whether they are correlated with s.
5. Noise: σ² per movie by lag-1 covariance; does it depend on k (wobble shrinking with bonds)?
6. Does D_anchor = (1 + δ)·D(1)? Use `examples_kinetics`: D_anchor(true) against the first-step
   estimator and against the k = 1 level of a fit with the truth rates. Store the factor.
7. Unsupervised cross-checks where no truth exists: free δ per movie inside the HMM (after WP3)
   on C01, C03 (N = 18), C02, C06, C14 (P22), C10 (0.2 s), C11 (5 s), C05 (noise).

Done when: `config/constants.toml` holds δ, the scale prior, τ's with their errors and the
command that produced them; § 1 of `07` is updated ([H] → [M] or corrected); the model
comparison table is in `results/tables/emission_models.md`; `02-dataset.md` has the new facts.

Gate **G1**: if δ differs between movies by more than twice its bootstrap error (the three
weighted fits of P1 span 0.20–0.27), or between 9NA and P22, δ becomes a per-movie (or
per-particle-type) parameter with the pooled value as prior.

### WP3 — Inference engine and first HMM submission (v1)

**Goal.** The exact-likelihood machinery of `07` § 3–5, fast enough for 56 million positions,
and a first complete HMM submission. **Depends on:** WP1, WP2. **Time-box:** 5 h.
**Read:** `07` § 3, § 4, § 5, § 14.

Build:
- `bondkin/generator.py` — Q with killing; P(Δt); Van Loan tables for D̄_ab, dwell times and
  event counts; start vector π0 and end vector β(a) with p_gap. Tests: rows of P sum to the
  survival probability; D̄ and the counts against numerical quadrature and against 10⁵ simulated
  bridges (seed 1); N = 6 and N = 18.
- `bondkin/hmm.py` — Numba scaled forward, backward, per-position posterior, expected
  statistics, Viterbi. Test against a brute-force enumeration of all paths on tiny chains
  (N = 3, 6 steps) to 1e-10.
- `bondkin/fit.py` — `fit_movie`: initialisation, L-BFGS-B on (log kon, log kloss,
  log D_anchor) at fixed κ, outer refresh of ŝ per track (prior from WP2), Laplace errors.
  κ = 0 in this WP.
- `scripts/run_fit.py`, `scripts/run_decode.py` — over sets and movies with `joblib`
  (20 workers, `NUMBA_NUM_THREADS=1`), resumable, per-movie JSON and posterior Parquet.
- Decoding: posterior marginalised over the s grid; write the mode.
- v1 parameters: kon, kloss, D_anchor from the fit; koff/kdig from the prior-only decision.

Done when:
- unit tests pass; one forward pass over a dt = 1 s movie takes ≤ 0.15 s;
- on `examples_bonds`: share exact ≥ 0.52 on average (gate **G2**: below 0.50, stop and compare
  step by step with probe P4, which reaches 0.49/0.57/0.56 with truth-derived parameters);
- on `examples_kinetics`: kon and kloss within 15 %, D_anchor within 0.04 log10;
- the full run over 150 movies finishes (target ≤ 2 h wall) and v1 validates and is archived;
- the score log has the v1 lines; the status board is updated.

Fallbacks: if L-BFGS-B stalls, use Nelder–Mead on the same three parameters from two starting
points; if the run time is too long, apply the speed-ups of `07` § 14 in order; if dt = 0.2 s
movies are the bottleneck, fit them on a random half of the tracks (count it) and decode all.

### WP4 — Digital twin, recovery, Bayes ceiling

**Goal.** A simulator of M1 with truth, and the three checks that only it can give.
**Depends on:** WP2 (constants). Independent of WP3's files: **can run in a second session in
parallel with WP3** (owns `simulate.py`, `tests/test_simulate.py`, `scripts/run_twin.py`).
**Time-box:** 4 h. **Read:** `07` § 11, § 12.

Build:
- `bondkin/simulate.py` — as specified in `07` § 11 (global event queue, depletion, landing
  ∝ c(t), per-particle multipliers, ladder, noise, gaps, 5-position rule, label fraction),
  writing the dataset's formats. Seeds explicit.
- Tests: with kdig = 0 and no heterogeneity, occupancy matches the analytic quasi-stationary
  law and lifetimes match first-passage times; with kdig > 0, c(T) equals 1 − digested/L0
  exactly; step variances match 2·D(k)·dt.
- `scripts/run_twin.py --suite examples` — twins of the six example movies (true parameters
  where known, fitted otherwise), 5 seeds each (seeds 20261215 + i).
- **Posterior predictive check** against each example (list in `07` § 11). A mismatch is a
  finding: record it in `07` § 1 and fix M1 before continuing.
- **Recovery:** run WP3's fit on the twins; report bias and spread per parameter.
- **Free δ (G1 reopened in WP3):** on twins with one true δ, the spread and bias of the
  per-movie free δ (`fit_movie(..., free_delta=True)`), against the 0.06–0.25 seen between
  real movies of one condition.
- **Bayes ceiling:** decode the twins with their true parameters; compare with the real
  examples decoded with fitted parameters.

Done when: PPC table passes or the deviations are explained; recovery within the `07` § 5
tolerances; ceiling gap reported (gate **G3**: gap > 0.02 means M1 misses something — suspects
in order: shape of the mobility-scale prior, rate heterogeneity, within-step mixture, noise
correlation, time-varying rates; test each on the twin before adding it to the engine).

Fallback: if the global event queue is slow, step c(t) on a 1-s grid and simulate particles
independently between updates (document the approximation).

### WP5 — LPS depletion: closure, two clocks, κ profiles, L_ref

**Goal.** For every movie the profile likelihood of κ; a calibrated L_ref with an honest error.
**Depends on:** WP3; WP4 for validation. **Time-box:** 5 h. **Read:** `07` § 6, § 7.

Build (`bondkin/depletion.py`, `scripts/run_profiles.py`):
1. A(t) from the posteriors, with the label fraction and gap corrections; c(t; κ).
2. c-dependent transition tables (32 levels) inside `fit_movie`; refit at each κ of the grid;
   store ℓ_bind(κ) and the re-fitted (kon, kloss, D_anchor).
3. Landing likelihood ℓ_land(κ).
4. Twin validation first: on twins of classes with strong, weak and no depletion (kdig = 0 and
   > 0), check that ℓ(κ) peaks at the true κ and that Δℓ between κ̂ and 0 behaves like a
   likelihood ratio (calibrate its distribution under κ = 0 per class).
5. Real movies: profiles for all 150 (overnight run if needed).
6. **Two-clock check** on the strong-depletion movies (gate **G4**: if κ_bind and κ_land
   disagree beyond their errors in most of them, drop the landing clock and record why).
7. **L_ref:** calibration on SAUJ7P and X6BIQ3, control on FZKVZK; population bound from all
   movies (κ·L_ref·rel_lps_conc ≤ kloss). Gate **G5**: if the calibration and the bound differ
   by more than a factor 1.5, keep both in a wide prior and let the decision layer hedge.
8. One-off test of the variant "LPS held by bonds counts" (`07` § 6.5).

Done when: κ profiles exist for all movies; a figure shows c(t) from both clocks for one movie
per class; L_ref and its error are in `config/constants.toml` with provenance; `07` § 6–7 are
updated with what was found; the examples' kdig errors are in the score log (in-sample).

Fallback: if the binding clock is too noisy everywhere except the 6× classes, rely on the
hierarchy (WP7) with class-level evidence and say so in the summary.

### WP6 — Test movies: N and class

**Goal.** N for the 75 test movies and class probabilities for the priors.
**Depends on:** WP3. **Time-box:** 2 h. **Read:** `07` § 8.

Build (`bondkin/select.py`): fit N = 6 and N = 18 for every test movie at dt = 1 s (movies at
0.2 s and 5 s are N = 6 if the test set mirrors `data/`; verify with the likelihood anyway);
validate the rule on the 75 `data/` movies where N is known (must be 75/75, report margins);
class features and probabilities trained on `data/`, balanced assignment as a soft constraint;
write `data/processed/test_classes.csv` with probabilities and the N margin.
Add `n_binders` = N to both parameter files (harmless if unscored; `07` § 8).

Done when: N is right for all `data/` movies by the same rule; the test count of N = 18 is
plausible (≈ 10); bonds of test movies use the inferred N (gate **G6**: for any movie with a
small margin, mix the two posteriors with their evidence weights instead of choosing).

### WP7 — Hierarchy, decision layer, bias correction (v2, v3)

**Goal.** Final parameters per movie with intervals. **Depends on:** WP5, WP6; WP4 for the
correction. **Time-box:** 4 h. **Read:** `07` § 7, § 9.

Build:
- `bondkin/decide.py` first (it is small and v1 needs its prior-only mode): expected-loss
  minimiser under the scorer's formula for single parameters and for the (koff, kdig) pair;
  unit test against the cost table of `06-submission.md`.
- `bondkin/hierarchy.py`: grid-based empirical Bayes over (π, μ_g, τ_f, L_ref) from the stored
  profiles; posterior draws per movie. Check first whether the zero is a class property (C12).
- Bias correction with the twin per class (`07` § 9.3), applied only where the bias exceeds
  twice its standard error (gate **G7**).
- v2 = WP5 + WP6 with per-movie decisions; v3 = with hierarchy and bias correction. Score both
  on the examples and on the twin benchmark; keep the better one as final, per parameter if
  they differ.

Done when: every movie has (kon, koff, kdig, D_anchor) with 90 % intervals; the number of exact
kdig = 0 answers is reported with the evidence for each; twin coverage of the intervals is
85–95 %; v3 validates and is archived.

### WP8 — Hard settings

**Goal.** Make sure the engine is right where the examples are silent. **Depends on:** WP3,
WP4. **Time-box:** 3 h, each item gated by a twin result (gate **G8**: build a refinement only
if it gains > 0.01 share exact or > 0.02 log10 on the twin of that setting).

| Setting | Movies | Suspect | Refinement |
|---|---|---|---|
| dt = 5 s (C11 class) | 5 + 5 | several events per step; the Gaussian step is a poor fit | two-component step mixture (`07` § 3.3) |
| dt = 0.2 s (C10 class) | 5 + 5 (one third of all positions) | noise term and its correlation; run time | σ² free in the fit; check against the twin |
| N = 18 (C01, C03 classes) | 10 + ~10 | tiny level spacing at high k; prior-dominated decoding; ladder untested above k = 6 | per-movie δ check; band-limited recursion; report the ceiling |
| high noise (C05 class) | 5 + 5 | σ² up to 0.006 µm² | σ² free; twin at that level |
| 6× particles, 1/6 LPS (C15 class) | 5 + 5 | very short tracks; the 5-position rule | truncated likelihood if the twin bias > 5 % |

Done when: the validation table has a row per setting with twin scores before and after.

### WP9 — Validation report, events, identifiability atlas, figures

**Goal.** The evidence the jury sees. **Depends on:** WP7 (numbers), WP4. **Time-box:** 4 h.
Can start as soon as v2 exists.

Build (`bondkin/events.py`, `bondkin/viz.py`, `scripts/run_validation.py`,
`scripts/make_figures.py`):
- Ablation table (examples and twin): baseline → HMM with 1/k ladder → measured ladder → pair
  emission → mobility scale → c(t) → final.
- Reliability diagram of the bond posterior; interval coverage of the parameters on the twin.
- Event metrics (`07` § 10).
- Identifiability atlas: twin grid over particle concentration {1/6, 1, 6}, LPS {1/6, 1, 6},
  dt {0.2, 1, 5}, movie length {0.5, 1, 2 h}; expected error of kdig and bond accuracy.
  Output: one figure and two sentences of advice for the experiment.
- Figures F1–F8 of § 13.2, all with units and counts, saved under `results/figures/`.
- `docs/08-results.md`: the validation tables, each number with its command, commit and
  in-sample flag.

Done when: every claim planned for the summary has a table row or a figure behind it.

### WP10 — Deliverables and hand-in

**Goal.** Everything of `06-submission.md`, part B, plus the final answer folder.
**Depends on:** WP9. **Time-box:** 4 h. Details in § 13.

Done when: `/submission` reports all green; the repository reproduces from a clean clone with
the documented commands; the hand-in is confirmed by a human.

### Stretch items (only after v3 is archived, or on a gate)

| ID | Item | Trigger |
|---|---|---|
| S1 | Learned decoder (1D CNN or bi-GRU on displacement sequences plus HMM posteriors, trained on twin movies; GPU) | gate G3 still open after its suspects are exhausted, and before 17 Dec 08:00 Bolivia |
| S2 | Interactive explorer (one HTML page, Plotly: a movie's tracks coloured by inferred k, the posterior ribbon, c(t)) for the video. **Built 17 Dec**: `scripts/make_explorer.py` → `docs/explorer.html`; the same page inside the notebooks through `bondkin.explorer` (§ 15) | v3 archived |
| S3 | Command-line tool for experimental tracks: `scripts/fit_tracks.py tracks.parquet --dt-s 1 --n-sites 6` → bonds, parameters, intervals | v3 archived; it is what the card literally asks for ("an analysis pipeline") |
| S4 | Simulation-based second opinion on the zero call (a small regressor on twin summary statistics) | G5 open |

## 7. Decision gates (summary)

| Gate | After | Question | If no |
|---|---|---|---|
| G1 | WP2 | Is δ one constant (spread within its bootstrap error, same for P22 and 9NA)? | δ per movie or per particle type, with a prior |
| G2 | WP3 | Bonds ≥ 0.50 on the examples? | stop; compare with probe P4 step by step |
| G3 | WP4 | Twin reproduces the examples; ceiling gap ≤ 0.02? | find the missing ingredient before adding features |
| G4 | WP5 | Do the two clocks agree? | drop the landing clock |
| G5 | WP5 | L_ref from calibration and from the bound within a factor 1.5? | wide prior; hedge |
| G6 | WP6 | N margins clear, count plausible? | mix N = 6 and N = 18 posteriors |
| G7 | WP7 | Is the twin bias stable (> 2 se, same sign across seeds)? | no correction for that parameter |
| G8 | WP8 | Does a refinement gain on the twin? | do not build it |

## 8. Schedule

Bolivia time (UTC−4); EST is one hour earlier. Written at 17:10 on 15 December; 55.8 h to the
deadline. The order matters more than the clock; if a block slips, apply § 11.

| Block | When (Bolivia) | Work | Leaves behind |
|---|---|---|---|
| B1 | Tue 15, 17:30–20:00 | WP1 | **v0** (valid baseline) |
| B2 | Tue 15, 20:00–23:00 | WP2 | constants, emission table |
| B3 | Wed 16, 08:00–13:00 | WP3 (second session: WP4 on its own files) | **v1**; full run over lunch |
| B4 | Wed 16, 14:00–18:00 | WP4 finish, WP6 | twin, ceiling, N for test |
| B5 | Wed 16, 18:00–23:00 | WP5; `decide.py` | κ profiles running overnight |
| B6 | Thu 17, 08:00–12:00 | WP7, WP8 (gated) | **v2**, then **v3** candidate |
| — | Thu 17, 12:00 | **code freeze** for the answer pipeline; final full run | **v3** archived by 14:00 |
| B7 | Thu 17, 12:00–18:00 | WP9, WP10 (figures, notebook, summary, video) | deliverables |
| B8 | Thu 17, 18:00–21:00 | clean-clone reproduction, `/submission`, hand-in | **hand-in by 21:00** (20:00 EST) |
| buffer | Thu 17, 21:00 – Fri 18, 00:59 | only fixes | |

After the freeze, the answer pipeline changes only for a bug that the validator or the score
log exposes; every such change needs a new archived version and a score-log line.

## 9. Session protocol

1. **Orient.** `CLAUDE.md`, § 3 and § 8 here, the WP section, the named sections of `07`.
   `bash scripts/check_env.sh`; `git status --short`.
2. **Declare.** Say which WP, which files will be created or changed, and the checks that will
   prove it done. If two sessions run at once they must own disjoint files (module table in
   `07` § 13).
3. **Build.** Tests for pure functions first. Model and assumptions in the module docstring.
   Units in names. `scripts/py` for all Python. Long runs in the background with a log under
   `results/logs/`, resumable per movie.
4. **Check.** `scripts/py -m unittest discover -s tests -v`; `/score`; for an estimator, the
   recovery test on the twin. Show the real output.
5. **Record.** Status board (§ 3.1); score log; `02-dataset.md` for data facts;
   `07` labels ([H] → [M]) and constants; § 15 here for anything that changed the plan.
6. **Hand over.** Five lines: what works, what was measured, what is in-sample, what is open,
   what the next session starts with. Propose a commit; commit only when the user says so.

Rules that sessions most easily break (all from `CLAUDE.md`): repository text in English;
no subagents; `data/raw/` read-only; no package installs without asking; never a number that
was not produced by code in this repository; never an invalid `submission/`.

Fixed seeds: twin suites 20261215 + index; bootstraps 2611; simulated bridges in tests 1;
class assignment 7. Record any other seed where it is used.

## 10. Human tasks (not for Claude)

| Task | When | Note |
|---|---|---|
| Team card on the Miro *Teams* frame (team, challenge 2.11, members, repository) | 16 Dec | by hand in Miro |
| Decide which pipeline is handed in (this branch, `pabloux/problem-2.11` of the team repository `willymenacho/Single_bond_kinetics`, or the parallel work on its `main`; `06` part B) and the licence (MIT matches the organisers' repository) | 17 Dec | needed for WP10; the repository itself is settled |
| Record the ~2-minute video from the storyboard (§ 13.3) | 17 Dec afternoon | |
| Paste the summary into a Google Doc, check the references | 17 Dec afternoon | references in `03-background.md` are unverified |
| Give the explorer a public address: GitHub Pages of the hand-in repository served from `/docs` (Settings → Pages), then link `…/explorer.html` in the summary | 17 Dec afternoon | GitHub shows only the source of an HTML file; optional (the file also opens locally) |
| Hand in: video, summary, code link, and the `submission/` folder through the channel the organisers name | 17 Dec, by 21:00 Bolivia | |

Open questions on the challenge. Each is settled by a documented working assumption
(`00-problem-statement.md`, open questions) and, where possible, checked on the twin:

> Team question on challenge 2.11 (Zenodo 10.5281/zenodo.24957323):
> 1. Where and how should the `submission/` folder be handed in, and is there a leaderboard?
> 2. `score.py` scores an optional `n_binders` column that the README does not mention. Is it
>    the maximum multivalency N of the movie (6 or 18), and should we submit it for test movies?
> 3. Is the LPS concentration c(t) reduced only by digested LPS, with an initial amount
>    proportional to `rel_lps_conc`? Is the landing rate proportional to c(t) as well?
> 4. In the examples the mobility with one bond is about 0.8 × D_anchor and
>    D(k) ≈ D_anchor/(k + 0.25). Is that the intended mobility model?

## 11. If time runs short: cut order

Cut from the bottom; never cut above the line.

1. A valid, complete submission (WP1). Always.
2. Ladder constants (WP2) and HMM bonds with kon, kloss, D_anchor (WP3): most of the score.
3. N for test movies (WP6, first half): 20 movies' bonds depend on it.
4. κ profiles and the decision layer with per-movie evidence (WP5, `decide.py`).

— line: below this, the submission is still competitive —

5. Twin recovery and ceiling (WP4): the robustness argument. Cut the atlas before the ceiling.
6. Hierarchy and bias correction (WP7).
7. Hard-setting refinements (WP8).
8. Events, explorer, command-line tool, learned decoder.

Deliverables (WP10) are never cut: reserve the last six hours for them whatever the state of
the pipeline. A modest method that is explained and validated beats a better one that is not.

## 12. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| L_ref rests on two calibration movies with weak depletion | every kdig > 0 shifts by the same factor | population bound (idea 4); wide prior and hedged decisions |
| kdig not identifiable in low-concentration classes (C03, C07, C14, C15) | large kdig and koff errors in ~40 movies | class-level pooling; decision layer; report which movies are prior-driven |
| A hidden ingredient of the simulator is missing in M1 | bonds below the ceiling, biased rates | twin PPC and ceiling gap (G3) expose it early |
| Class assignment of test movies wrong for C08/C15 types | L0 off by 6×, kdig off by 0.78 log10 | their features are extreme (label fraction, landings, track length); carry probabilities, not labels |
| N wrong for a test movie | that movie's bonds mostly wrong | likelihood margin; mixing (G6); validated 75/75 on `data/` first |
| dt = 5 s and N = 18 score low whatever we do | lower average | report the ceiling per setting; the claim is optimality, not a high number |
| Run time (dt = 0.2 s movies are a third of all positions) | late final run | profile early; speed-ups in `07` § 14; code freeze at noon on the 17th |
| Over-tuning on six example movies | optimistic claims | twin benchmark, leave-one-movie-out, in-sample flags in every table |
| Optimiser stuck in a local optimum (slow likelihood surface) | biased rates in some movies | two starting points; compare log L; twin recovery |
| Submission channel still unknown | no machine score | the folder is valid from v0 on; watch the hackathon channels for hand-in instructions |
| A session invents or carries over a number | credibility | rule 3; every number in `08-results.md` carries its command |

## 13. Deliverables blueprint

### 13.1 Summary (1–2 pages)

1. *Problem* (3 lines) and what is asked (bonds per position, four parameters per movie).
2. *Approach* — "inverting the experiment": the generative model, exact likelihood, decisions.
   Figure F1.
3. *What the data taught us* — the mobility law (F2), particle individuality, random gaps.
4. *Cleavage versus release* — two clocks and the LPS mass balance (F4); where it can and
   cannot be resolved (F7).
5. *Validation* — scores on the examples (flagged in-sample), on the twin per setting, the
   Bayes ceiling (F5), calibration (F6), ablation table.
6. *Limits and advice for the experiment* — two sentences from the atlas.
7. *Reproducibility* — repository, one command, dataset citation (Conca & Bally 2026,
   doi:10.5281/zenodo.24957323, CC BY 4.0).

### 13.2 Figures

| ID | Content |
|---|---|
| F1 | Pipeline: tracks → model → posterior → decisions, with the twin loop |
| F2 | Mobility ladder: D(k) against k for the three bond examples, 1/D linear in k with intercept δ; competing laws |
| F3 | One real track: positions coloured by inferred k, the step length, the true k against the posterior mean and mode (bond example); animated as `F3_track.gif`. The full posterior ribbon P(k \| track) is in `01_demo.ipynb` and in the explorer |
| F4 | c(t) from the binding clock (used, with its 95 % band) and from the landing clock (not used: it fails the kdig = 0 control, shown in the C12 panel), one movie per class |
| F5 | Bayes ceiling: share exact on the twin (true parameters) against the real examples, per setting |
| F6 | Calibration: reliability of the bond posterior; coverage of the parameter intervals |
| F7 | Identifiability atlas: expected error of kdig over particle and LPS concentration, dt, movie length |
| F8 | Parameters per movie by class with intervals: kon, koff, kdig, D_anchor |
| F9 | Scores on the examples, version by version (score log) |
| F10 | Ablation: bond share exact and rate errors with one more part of the model per row |
| F11 | The ladder offset δ fitted freely per movie, by condition and phage |
| F12 | Bond events: precision, recall and F1, real examples against their twins |
| F13 | N of each movie: Λ = log evidence for N = 18 against N = 6, known and test movies |
| F14 | LPS left at the movie end, c(T), binding clock of all 156 movies by class |
| F15 | Answered share of cleavage f by class, with the truth of the kinetics examples |

F9–F15 were added on 17 Dec for the results notebook (they draw tables that existed already).
All figures are functions of `bondkin.viz`; `scripts/make_figures.py --publish` writes them to
`results/figures/` and to the versioned `docs/figures/`.

### 13.3 Video storyboard (120 s)

| Time | Scene |
|---|---|
| 0–15 s | The question: how many bonds does a phage hold, read from its motion alone (F3 animated) |
| 15–40 s | The idea: invert the experiment; the mobility law found in the data (F2) |
| 40–70 s | Bonds and events on real tracks, with uncertainty (the explorer `docs/explorer.html`, or F3) |
| 70–95 s | Cleavage versus release: two clocks, one LPS budget (F4) |
| 95–110 s | Why to trust it: twin, ceiling, calibration (F5, F6) |
| 110–120 s | What it enables for the experiment (F7); repository and citation |

### 13.4 Repository at hand-in

README rewritten around results and one reproduction path; `environment.yml` matching the
imports; licence; `notebooks/01_demo.ipynb` (one movie end to end, executed, light) and
`notebooks/02_results_tour.ipynb` (every result with its figure, executed, reads stored outputs);
`docs/figures/` (F1–F15 and the animated F3), `docs/explorer.html`, `results/tables/` and the
kinetic answers (`submission/params_*.csv`, `manifest.json`) versioned so that a reader of the
repository sees the evidence without running anything; `docs/08-results.md`; tests green; no
raw data, no bond files (580 MB) and no scratch figures in git; dataset cited.

## 14. Reproduction path (target state)

```bash
bash scripts/download_data.sh                      # data, verified
bash scripts/check_env.sh
scripts/py scripts/fit_emission.py --boot 200 --jobs 20 --write-constants   # WP2 → config/constants.toml
scripts/py scripts/run_fit.py --version v1 --jobs 20                  # WP3 fit, δ by particle type: the WP4 twins are built on it
scripts/py scripts/run_twin.py --suite examples --seeds 5 --jobs 20   # WP4: 30 twins → twin_examples_*.csv (read by run_hierarchy.py and WP9)
scripts/py scripts/summarise_twin.py --suite examples
scripts/py scripts/run_fit.py --version v2 --free-delta --jobs 20
scripts/py scripts/run_decode.py --version v2 --jobs 20
scripts/py scripts/run_profiles.py --fit-version v2 --out-version v2c --drift --jobs 24   # WP5
scripts/py scripts/run_profiles.py --fit-version v2 --out-version v2c --drift --sets test --movies UA9KNA KC844L --rescan-from-peak
scripts/py scripts/landing_profiles.py --profiles v2c --jobs 16
scripts/py scripts/kdig_from_profiles.py --profiles v2c --base v2 --out v3 --temper 1.0 --write-constants
scripts/py scripts/run_depletion_twin.py --seeds 3 --jobs 20 --u-nodes 3 --v-nodes 3 --x-nodes 1 --drift --tag _conv   # WP5: 24 calibration twins (read by run_hierarchy.py)
scripts/py scripts/run_select.py fit --jobs 20    # WP6: N = 6 and N = 18 fits of every movie (115 min)
scripts/py scripts/run_select.py decide           # N rule, check on known movies, classes
scripts/py scripts/run_select.py adopt --base v2 --out v4
scripts/py scripts/run_decode.py --version v4 --jobs 20 && mv data/processed/predictions/v4 data/processed/predictions/v4dec
scripts/py scripts/run_profiles.py --fit-version v4 --out-version v4p18 --drift --sets test --movies 1MFN9H 5NQ9ZN 76INFX 7LXU2J 7TU8DK 7WTZRV CE0VRB UA9KNA YNOFL6 Z43JAC --jobs 10
scripts/py scripts/kdig_from_profiles.py --profiles v2c --base v4dec --out v4 --temper 1.0
scripts/py scripts/make_submission.py --version v4
scripts/py scripts/run_hard_twins.py --seeds 3 --jobs 12                                  # WP8
scripts/py scripts/run_hard_twins.py --settings C01 C03 C05 C15 --seeds 5 --seed-offset 3 --jobs 6 --suite hard_more
scripts/py scripts/run_depletion_twin.py --only C15_hard C05_hard C11_hard C03_hard --seeds 3 --jobs 12 --u-nodes 3 --v-nodes 3 --x-nodes 1 --drift --tag _hard
scripts/py scripts/run_depletion_twin.py --only C01_hard C10_hard --seeds 5 --jobs 10 --u-nodes 3 --v-nodes 3 --x-nodes 1 --drift --tag _hard2
scripts/py scripts/run_hierarchy.py --profiles v2c v4p18 --base v4dec --out v5 --twins   # WP7 (+ WP8 corrections)
scripts/py scripts/make_submission.py --version v5                                       # validate, install, archive
scripts/py scripts/score_examples.py --version v5 --what "v5" --in-sample partly         # organisers' score.py, logged
scripts/py scripts/run_validation.py events                                              # WP9 (reads the v5 answers on the examples)
scripts/py scripts/run_validation.py reliability
scripts/py scripts/run_validation.py ablation --jobs 4
scripts/py scripts/run_atlas.py --seeds 2 --jobs 8
scripts/py scripts/run_validation.py coverage
scripts/py scripts/make_figures.py --publish --animation                                 # F1–F15 -> results/figures/, docs/figures/
scripts/py scripts/make_explorer.py                                                      # docs/explorer.html
scripts/py notebooks/make_demo.py && scripts/py -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_demo.ipynb
scripts/py notebooks/make_tour.py && scripts/py -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_results_tour.ipynb
```

The version table of the ablation (`08` § 7) reads the score log: it also needs v0, v1, v2 and
v3 built and scored (pipeline commands in [`06-submission.md`](06-submission.md), part A; each
scored with `score_examples.py --version <v> --what "…" --in-sample partly`).

## 15. Change log

- **17 Dec, the explorer inside the notebooks (WP10).** The interactive explorer existed only as
  the page `docs/explorer.html`. No pipeline output and no answer changed. (1) Its code moved
  from `scripts/make_explorer.py` into the package: `bondkin.explorer` (payload, track choice,
  rendering) with its page `src/bondkin/explorer_template.html`; the script is now a thin
  command. The page rebuilt through the module carries the same data as the one published
  before (embedded payload identical, 1,366,399 characters); the template gained a notebook
  variant (no page title, lead or footnotes), a frame that follows the height of the page, an
  optional clock and answer table, and a notice when plotly.js cannot be loaded.
  (2) `explorer.show(...)` returns an object that displays itself in a notebook as that page
  inside an `<iframe srcdoc>`: slider and play run in the browser with no kernel round trip,
  and the view stays in the saved notebook. In a notebook any of the 156 movies and any track
  can be opened (`show("79CHLZ")`, `show((set, movie), track_ids=[...])`), and a posterior held
  in the session can be shown without stored outputs (`show_posterior(steps, gamma)`: no clock,
  no answers). (3) `02_results_tour.ipynb` § 4 embeds the eight movies of the page, 79CHLZ
  (C08, six times more LPS; c(T) = 0.62 [0.54, 0.71]) and track 209 of BWPU3Z (1,493
  positions), each with the check "decode = stored in 100 % of positions" printed;
  `01_demo.ipynb` § 3 embeds six tracks of BWPU3Z with the posterior fitted in that notebook.
  Every other cell output of both notebooks is identical to the committed one (compared cell
  by cell). Sizes: tour 1.45 → 3.13 MB, demo 0.46 → 0.60 MB; the tour executes in 26 s.
  (4) Checked in a headless Chromium: the standalone page (deep link; the notice with the CDN
  blocked), the embedded view at two widths with and without clock (play, pause, movie and
  track change, frame height), both notebooks exported to HTML, and the tour opened in
  JupyterLab 4.5.7 (not trusted: a one-line notice in place of the view; trusted: the view,
  play and movie change). Not checked: VS Code's notebook view, the Notebook 7 interface, and
  what GitHub's static rendering shows in place of the view. (5) `tests/test_explorer.py`
  (five tests on a simulated movie; suite: 95 tests, green). No package was installed: plotly
  6.6.0 and the Jupyter stack were already in the environment.
- **17 Dec, visual deliverables (WP10).** The repository showed one notebook with one plot and
  no figure at all (`results/` was ignored and no document embedded an image). Added, without
  changing any pipeline output: (1) `bondkin.viz`, one function per figure, used by
  `scripts/make_figures.py` (`--publish` writes the versioned copies under `docs/figures/`) and
  by the notebooks; F4 redrawn in the house style with the binding clock as the result and the
  landing clock labelled as the rejected alternative (it was a copy of the WP5 working figure);
  F3 now shows the path coloured by the decoded k, and exists animated (`F3_track.gif`); seven
  figures F9–F15 drawn from tables that existed (scores per version, ablation, δ per movie,
  events, Λ per movie, c(T) by class, answered f by class). (2) `notebooks/01_demo.ipynb` with
  five plots (movie overview, confusion, one track with the full posterior P(k | track), ladder,
  reliability) and `notebooks/02_results_tour.ipynb` (all results, reads stored outputs, runs in
  seconds). (3) Stretch item S2: `scripts/make_explorer.py` → `docs/explorer.html`, 48 real
  tracks of 8 movies (the three bond examples with truth; C13, C01, C10, C11 and one N = 18 test
  movie without), with the posterior recomputed from the stored v4 fits and checked equal to the
  stored decode in 100 % of positions; rendered in a headless browser for two states.
  (4) `bondkin.fit.posterior_movie` (the full posterior; `decode_movie` is its summary,
  unchanged results), `tests/test_viz.py` (suite: 90 tests green). (5) `.gitignore`: `results/tables/` (0.9 MB of text
  tables), `submission/params_*.csv` and `manifest.json`, and GIF files under `docs/` are now
  versioned. Numbers quoted by the new figures come from the tables; none was recomputed by
  hand. Not done: S3 (command-line tool for experimental tracks); the play button of the
  explorer was not exercised in the headless check (the slider path it calls was).

- **17 Dec, documentation audit.** The documents of the branch read against each other, the
  generated tables, the code and the git history; no pipeline output changed. Corrected:
  (1) numbers of the first v5 that had survived the final regeneration (`hierarchy_v5.md` of
  10:23 UTC): μ0 0.10 → 0.00, C12 P(z = 0) 0.999 → 0.998 and log BF +9.1 → +8.6,
  class-consistent twins kdig 0.029 → 0.037 and koff 0.031 → 0.037, hidden-zero cost 1.33 →
  1.32, examples koff/kdig 0.100/0.067 → 0.110/0.077 (`08` § 6, `07` § 7.2, the status board,
  `CLAUDE.md`, the summary). The WP7 and audit entries below keep the first-v5 numbers they
  were written with. (2) The format re-check in `06` carried a time later than its commit: the
  check was re-run and recorded (12:41 UTC, valid). (3) § 14: `score_examples.py` and
  `run_validation.py` had no arguments; the WP4 twins and the 24 calibration twins that
  `run_hierarchy.py` reads were missing; the v5 submission and its score now precede the WP9
  steps that read them; `tabulate` added to `environment.yml`. (4) Text that described a
  superseded state: δ per movie (`07` § 2, § 5, § 15; `02` item 21), v3 as "the current
  submission" (`06`), steps that relied on questions to the organisers (`01`, G5, § 12; the
  open points are settled by working assumptions), the repository decision
  (`01`, § 10). (5) Wording: the range of δ and the drift in the summary and `CLAUDE.md`,
  landings in the C12 examples (about 30 %, not ~40 %), the sign convention of the G7
  corrections (`07` § 7.2), δ ≈ 0.25 marked as the probe value. Numbers computed in the audit
  session from stored outputs, not by a pipeline script: per-movie δ of the final fits (median
  0.24, 5–95 % 0.11–0.60; `data/processed/predictions/v5/params.csv`), landing counts per C12
  example (tracks files), the 2.7 τ distance of X6BIQ3 from its class centre
  (`hierarchy_v5.md`, `kinetics.csv`). Not checked: external links and the references of `03`.

- **17 Dec, WP9.** Validation report `docs/08-results.md` and figures F1–F8. Bond events
  (`bondkin.events`, ±3 frames): F1 0.269 on the bond examples against 0.275 on their twins
  (0.280 with true parameters): four in five changes are not visible one by one, and the model
  predicts its own event resolution. Bond posterior calibrated (error 0.016, slightly
  over-confident). Ablation: the particle mobility scale is the largest single gain (+0.05–0.06
  bonds, rate errors ÷4–7), the measured ladder fixes D_anchor. Identifiability atlas (twins of
  SAUJ7P, one factor at a time, 2 seeds): the 90 % width of f from one movie drops from 0.80 to
  0.34 at 6× particles, 0.49 at 6× LPS, 0.54 for 2 h; dt does not matter for f; bonds best at
  dt = 0.2 s (0.70) and 1/6 LPS (0.82). Coverage on atlas twins: kon 0.89, kloss 0.83 (misses
  at 1/6 LPS, where the profile rates are biased low as in C15). Deviation: events come from the
  per-position mode (no Viterbi path); the atlas is not factorial.

- **17 Dec, WP8.** Twins of the hard settings, run alongside the N = 18 test profiles
  (`scripts/run_hard_twins.py`: one template per class, the median-size data/ movie, v4 fit
  parameters, no depletion; 3 seeds, 8 for C01, C03, C05, C15). **Bonds: the fit reaches the
  decoder's ceiling in every setting** (|share with true parameters − share fitted| ≤ 0.002):
  C10 (dt = 0.2 s) 0.70, C15 0.83, C03 0.54, C09 0.52, C05 0.51, C01 0.42, C11 (dt = 5 s)
  0.37. No engine refinement passes G8: at dt = 5 s only 4.6 % of steps carry two or more bond
  changes and the dt = 5 s movies hold about 1 % of all positions, so the step mixture of `07`
  § 3.3 cannot move the score; σ² is estimated without bias at high noise (C05 0.0020–0.0025
  against 0.0024 µm²) and at dt = 0.2 s, so "σ² free" was not built. **Parameters**: the
  profile pipeline (it gives kon and kloss) has large stable biases in two settings, measured
  with `run_depletion_twin.py` on hard templates: C15 kon −0.099, kloss −0.044 log10 (short
  tracks and the 5-position rule), C11 kon +0.060, kloss +0.027; C03 kloss +0.005; C05 none.
  The free-δ fit biases D_anchor in C03 (−0.024) and C10 (−0.004); C01 (−0.016) and C15
  (−0.014) miss the pre-registered one-sign rule by one twin each and are not corrected. All
  passing biases are removed per class by `run_hierarchy.py` (`07` § 9.3; the truncated
  likelihood of § 3.6 was not built, the twin correction removes the C15 bias at the
  template). Then (same day) the profile pipeline at N = 18 for C01 and at dt = 0.2 s
  (clock thinned to 1 s) on 5 twins each (`--only C01_hard C10_hard --tag _hard2`, 2.7 h):
  C01 kon −0.025 ± 0.012 with one twin positive and kloss −0.005 (no correction: the fit's
  −0.03/−0.04 of the plain fit largely vanish in the profile, as in C09); C10 kloss +0.012 ±
  0.004, five of five positive, corrected. v5 re-installed with the corrections; then, once the ten N = 18 test profiles
  finished (4.8 h the longest), re-run with all of them (score on the examples unchanged).

- **17 Dec, audit of WP6 and WP7.** Numbers in the docs re-derived from the generated tables:
  all agree. Fixed: (1) the koff and kdig intervals came from the posterior of f alone, so the
  12 C12 movies answered kdig = 0 had a zero-width koff interval (FZKVZK's missed its truth, two
  missed their own answer); they now come from the joint posterior of (f, kloss), non-zero
  bounds widened by the twins' kloss spread; answers unchanged. (2) `run_hierarchy.py --twins`
  now prints the class-consistent / counterfactual split quoted below. v5 regenerated and
  reinstalled (valid; examples 0.560 / 0.005 / 0.100 / 0.067 / 0.004 as before); UA9KNA's
  N = 18 profile had finished and is now used (kloss 0.01127 → 0.01198, f* 0.535 unchanged).
  Caveats now written down (`07` § 7.2, § 8.1): truth inside the 90 % interval on the three
  kinetics examples is kdig 2/3, koff 2/3 (X6BIQ3, true f = 0.73, answered 0.52, misses both);
  the hyperparameters are weakly determined; half of C12's zero evidence comes from test
  movies assigned to C12; the 81/81 of WP6 depends on the prior clip. Audit-only checks (a
  scratch script on the repository's functions, not a pipeline output) are marked as such.

- **17 Dec, WP7.** `bondkin.decide` (expected-loss answers under the scorer's formula; unit
  test against the cost table of `06`) and `bondkin.hierarchy` (`07` § 7.2). Each movie's
  profile becomes a likelihood of f = kdig/kloss integrated over the L_ref posterior; classes
  (known in data/, WP6 probabilities in test/) carry a class spike z_g (no cleavage at all), a
  movie spike ε and logit f ~ N(μ_g, τ²) with partially pooled μ_g; empirical Bayes on the 150
  scored movies, the six examples left out and predicted. Two defects of the first version were
  fixed before any score was taken: the class prior counted the movie's own profile twice (now a
  leave-one-out cavity), and zeros were allowed only per class (now ε, fitted: 0.03). Result:
  π = 0.9, f centre 0.52, s_μ = 0.25, τ = 0.35: the cleaving classes all sit at f ≈ 0.47–0.60.
  **The zero is a class property of C12** (P(z = 0) = 0.999, log Bayes factor +9.1 over its
  ten scored movies; FZKVZK and BWPU3Z, not in the fit, are answered 0) and nowhere else (C07
  0.41, C15 0.15, C14 0.12: low-load classes where the profiles barely inform, so they hedge).
  Exact kdig = 0 answers: 13 (12 C12 movies, and D3AN1V whose own profile excludes the class's
  depletion). Examples (official score.py): kon 0.011 → 0.005, koff 0.238 → 0.100, kdig
  0.569 → 0.067. Depletion twins answered with the real-data hyperparameters: the 15 twins that
  behave like their real class get kdig 0.029 (WP5 interim prior 0.256) and koff 0.031 (0.142),
  all inside their 90 % intervals; the 9 counterfactual twins with kdig = 0 inside a cleaving
  class (C09, C13) get 1.33 (interim 0.76), 7 of 9 covered: the price of pooling, paid only if
  such movies exist in the data. That mean hides two opposite cases: the six C09 nulls (weak
  profiles) cost 1.99 each (interim 1.14; 4 of 6 covered), the three C13 nulls (strong load)
  are answered 0 exactly. G7: the profile pipeline is unbiased overall (kon +0.004 ±
  0.005, kloss −0.0005 ± 0.0025 log10 over 24 twins); corrected C08 kon −0.029, kloss −0.022 and
  C09 kloss +0.007; D_anchor (−0.003 ± 0.001) not corrected (one template of six has the other
  sign). Coverage of the kon, kloss and D_anchor intervals (posterior quantiles widened by the
  twins' spread) was not measured separately.

- **17 Dec, WP6.** N by evidence (`bondkin.select`, `07` § 8): every movie fitted at N = 6 and
  N = 18 (δ free; dt = 0.2 s movies thinned to 1 s for both; 312 fits, 115 min wall on 20
  workers), margin Λ = ℓ_18 − ℓ_6 of the marginal likelihood over the track scales. With equal
  prior odds 79/81 known movies right: **N is not identifiable from motion in C14 and C15**
  (1/6 particles with P22, or 1/6 LPS; |Λ| < 3 in 7 of 10, FF0XJA +2.8, RFT9I4 +0.02): their
  particles rarely hold more than two bonds and at low k the binding rate depends only on
  kon·N. The prior odds are therefore P(C01 or C03) from a class model on N-free features of the
  N = 6 fit (leave-one-out for data/, clipped to [0.02, 0.98]): **81/81 right**. Smallest
  margins of true N = 18 movies: ZHC6P8 (C03) +4.9 (decided at P = 0.73: the weakest call;
  its class prior is 0.02: with a clip of 0.005 it would be wrong, so the 81/81 is in-sample
  with respect to the clip), then +19. Test: **10 movies N = 18** (5 C01-like, 5 C03-like; Λ
  from +12.6 to +76; all 8 v2 movies with δ < 0 under N = 6 among them, plus UA9KNA and
  1MFN9H), 65 N = 6; six test movies have |Λ| < 10 and are N = 6 by the class prior (S9DRBN
  Λ = +1.1, P(N = 18) = 0.06). G6: no test movie with 0.1 < P(N = 18) < 0.9, so no mixing (among known movies FF0XJA 0.25
  and ZHC6P8 0.73, whose N is given). 1S8KLB
  (44 % of positions at k = 6 in v1, an N = 18 suspect) is N = 6 at Λ = −43: a 6× LPS movie
  (class C08). Classes: leave-one-out 71/75 on data/; the test assignment after the soft balance
  is 5 per class except C05 4, C06 6; rel_lps_conc from the class agrees with WP5's provisional
  rule in 65/65 test movies with a profile. v4 = v3 with the inferred N (examples unchanged:
  0.560 / 0.011 / 0.238 / 0.569 / 0.004). The ten N = 18 test movies use the interim prior for
  koff/kdig until their N = 18 profiles (`v4p18`, started 17 Dec 00:33 UTC, hours each) finish;
  then re-run `kdig_from_profiles.py` on v2c with those ten replaced.

- **15 Dec, setup session.** First plan (six phases) after the data were verified.
- **15 Dec, planning session.** Probes P1–P5. Changes against the first plan: the ladder is
  D_anchor/(k + δ) and D(1) is not D_anchor; particles have individual mobility scales; EM is
  replaced by direct likelihood maximisation; emissions sit on steps with bridge-averaged
  variance; the kdig split becomes a profile likelihood with two clocks, a global LPS inventory
  and a decision layer; the simulator moves from "as time allows" to a core work package;
  the learned decoder becomes a gated stretch. Old phases 1–6 map to WP1, WP2, WP3, WP5–WP7,
  WP4, WP9–WP10.
- **15 Dec, WP1 session.** Every open point of § 10 is decided by a documented working
  assumption (`00-problem-statement.md`). Deviations from the WP1 text: (1) no `.npz` step
  cache: reading the largest tracks file takes 0.04 s, so `prep` builds the arrays on the fly;
  (2) the baseline's kon and kloss come from a **flux
  balance** on the occupancy times (detachments / time at k = 1; net crossings for kon) instead
  of event counts, because the snapped path flickers (16–17 % of steps change level against
  2–9 % with the true k) and counting inflated the rates 1.5–7× on the examples; the choice was
  made after looking at the examples (partly in-sample), and both estimators recover simulated
  rates within 8 % on true paths (`tests/test_baseline.py`); (3) `config/constants.toml`,
  `constants.py` and `ladder.py` exist already with the provisional probe values (WP2 replaces
  the values); (4) two helper modules added: `baseline.py` (WP1 estimator) and `provenance.py`
  (code version for manifests and logs). Full pass over 156 movies: 3.5 s with 12 workers;
  assembling, validating and archiving v0: 21 s.
- **16 Dec, WP5 session.** Built to `07` § 6 with three findings that changed the design
  (numbers in `07` § 6.6, § 7.1): (1) the clock must integrate each track's binding and loss
  multipliers (rate spread): without them the particles left late are the sticky ones and a
  strongly depleted twin reads c(T) = 0.95 for 0.74; (2) a mobility drift of a few %/h reads as
  depletion (c(T) ≈ 0.84 on a null twin): it is re-fitted with the rates at every c_end; (3) the
  landing clock fails the kdig = 0 control (FZKVZK) and is not used for kdig, although it agrees
  with the binding clock in 19 of 20 strong-depletion movies (G4). The population bound on L_ref
  was first a factor 3.5 below the calibration (G5 failed); its drivers were low-load movies
  whose c(T) is noisy and truncated at 1, and the data/ movies scatter around the depletion law
  7.1 × more than their profiles say; tempered by that χ²/dof the bound agrees (G5 passed).
  [Superseded the same day by "WP5 closed" below: these profiles had a convergence defect.]
  Across 81 movies 1 − c(T) follows kloss·A/rel with zero offset. L_ref = 1.68·10⁵ bonds (95 %
  0.89–2.51·10⁵). Test rel_lps_conc from kon at c = 1 (81/81 on known movies). The kdig
  answers use an interim prior on f; WP7 must replace it with the class hierarchy (data/
  medians of f* already order the classes: C12 lowest, 0.20).
- **16 Dec, WP5 closed.** Testing the § 6.5 variant (rejected) exposed a convergence defect in
  the binding clock: one x/θ alternation per grid value left ℓ at c = 1 too low by a median
  1.7 log units for N = 6 (up to 160 in strongly depleted movies) and 10.5 for N = 18 (up to
  44), against a median 0.5 and 1.6 at the maximum: a false preference for depletion that the
  tempering τ = 1.5–2 had been hiding. Every grid value now iterates to convergence; re-calibrated on 24 twins it needs
  no tempering (τ = 1; 1 of 24 truths outside the 95 % interval, 0 of 12 nulls with false
  depletion). All 156 profiles re-run (`v2c`, 178 CPU-h, ≈ 9 h wall; two pools crossing in the
  queue computed nine movies twice until the copies were stopped; runs now claim movies). Two
  test profiles were not unimodal (a jump to a better optimum part-way down) and were rescanned
  from their maximum (UA9KNA 0.64 → 0.95, KC844L 0.64 → 0.79). With the converged profiles the
  population bound is set by strongly depleted movies (C04 first: clear depletion with slow
  loss), L_ref ≤ 2.1·10⁵, and G5 fails narrowly against the weak calibration (0.64 vs 0.67);
  the joint L_ref is 1.72·10⁵ (95 % 1.02–2.29·10⁵), consistent with the depletion law at mean
  f ≈ 0.55. v3 regenerated: example scores kon 0.011, koff 0.238, kdig 0.569 (weakly depleted
  examples, prior-dominated). Numbers in `07` § 6.6 and § 7.1.
- **16 Dec, v2.** `run_fit.py --free-delta`: the v1 pipeline with δ free per movie (G1). Full
  fit 30 min wall; 14 movies at the round limit. Against v1 over the 150 scored movies: D_anchor
  moves by a median +0.002 log10 (90 % within 0.066), kon within 0.09 (max 0.24). δ in data/:
  5–95 % 0.09–0.57, per-condition medians 0.15–0.41. **Eight test movies get δ < 0** (to
  −0.21; none in data/, where N is known): the signature expected from N = 18 movies fitted at
  N = 6 (C01 and C03, fitted at their true N = 18, give normal δ). Their count matches the ~10
  N = 18 test movies expected; WP6 should use δ < 0 under N = 6 as a feature and refit them.
- **15 Dec, WP4 session.** Twin built to `07` § 11 (grid h = min(dt, 1 s), exact Gillespie
  paths inside a step, c(t) per step; tested against exact first-passage times, Poisson
  landings, exact c(T) and step variances). 30 twins of the six examples (seeds 20261215–19)
  fitted with the WP3 pipeline; numbers in `07` § 1 items 3, 9, 11 and § 5, § 12.
  Outcomes: (1) **G3 passed**: the real bond examples sit within 0.008 of their twins'
  ceiling, and fitted parameters decode as well as true ones; bond accuracy under M1 is at the
  information limit; (2) **G1 decided: δ per movie** — the free δ is unbiased with sd 0.020 on
  twins with one δ, against 0.118 between real movies of a condition, and it fixes the 5.5 %
  one-step-D misfit of SAUJ7P; it also removes the need for the phage of test movies (WP6
  simplifies to N); (3) recovery: kon −2.3 %, D_anchor −0.6 %, kloss −4.9 % (to −9.5 %); the
  twin reproduces the kinetics examples' real errors, so the § 9.3 bias correction is
  calibrated (WP7); Laplace intervals under-cover (33 % for kloss): use the twin; (4) predictive
  check: 10 of 93 statistics beyond 3σ, explained (twins of the bond examples inherit v1's low
  rates; SAUJ7P's δ) except two open findings: **landings fall 30 % over the hour in C12 with
  kdig = 0** (not cleavage: the landing clock of § 6.2 is not clean — WP5 must model or drop
  it) and **BWPU3Z has fewer early detachments** than M1 predicts. Run time 8 min for 30 twins
  (3 fits each) on 20 workers.
- **15 Dec, WP3 session.** Engine built to `07` § 3–5 (`build_tables`, Numba `hmm`, `fit`),
  tested against path enumeration (1e-10) and on simulated movies; details and numbers in `07`
  § 4, § 5 ("As built"), § 14. Measured, and acted on: the plug-in particle scale in the
  θ-step biases the rates up (+10 % kon, +6 % kloss on 4 simulated seeds; nil with the true
  scales), so the θ-step marginalises the scale (3 Gauss–Hermite nodes per track): +2.5 %,
  +1.4 %. Full run: 156 movies in 21.6 min wall on 20 workers (dt = 0.2 s movies 13 min each,
  N = 18 5 min, dt = 1 s 1.5 min, dt = 5 s 20 s); 12 movies stopped at the 6-round limit with
  last parameter changes of 0.03–1.05 % (accepted, flagged in the manifest); decoding 28 s.
  v1 beats v0 everywhere except kdig (placeholder). The engine's Laplace errors are too small
  against the kinetics truth (D_anchor off by 3–5σ): use the twin's spread (WP4).
  Seen in the v1 fits, for later work packages: (1) the fitted rates of the kinetics examples
  sit 1–10 % below the truth, as expected from exposure weighting of the rate spread and from
  depletion (WP4/WP5/WP7); (2) C04 and C12 have a loss rate of ≈ 0.003/s against 0.018/s in
  C09, with the same known settings — the strongest lead so far for the koff/kdig question
  (WP5/WP7); (3) C08 (6× LPS) sits near k = N and its kon is poorly determined (between-movie
  sd 0.53 in ln); (4) test movie 1S8KLB spends 44 % of its positions at k = 6 under N = 6:
  an N = 18 candidate for WP6.
  (5) **Gate G1 reopened.** With δ free per movie inside the HMM (46 movies, no truth used;
  `07` § 1 item 3) the phage separation of WP2 (three movies) does not show: condition means
  0.17–0.27 for both phages, spread between movies of one condition 0.06–0.25, partly
  confounded with the particle-scale spread. The free δ improves D_anchor on the kinetics
  examples (mean log10 error 0.013 → 0.004) but changes it by up to 0.09 log10 elsewhere.
  v1 keeps δ by type (decided before this check). WP4 must measure the spread and bias of the
  free δ when the truth has one δ; WP7 then chooses δ by type, by movie, or a shrunk mix.
- **15 Dec, WP2 session.** Emission law fitted with a marginal likelihood over the particle
  mobility scale (`bondkin.emission`), 200-resample track bootstrap. Results in `07` § 1.
  Consequences for the plan:
  (1) **gate G1 triggered: δ is a property of the phage** (9NA 0.262 ± 0.009, P22 0.184 ±
  0.010; per-movie δ adds nothing beyond the type, p = 0.63). WP3 uses δ by particle type:
  from the condition in `data/` and the examples; for test movies, WP6 chooses the type by the
  ladder likelihood (the ladder shape itself separates the two phages) and, where the margin is
  small, mixes both; the pooled δ = 0.226 is the fallback. N = 18 is untested (WP3 item 7);
  (2) D_anchor is confirmed as the constant of the ladder by an independent check on
  `examples_kinetics`; WP3 initialises D_anchor with `generator.expected_first_step_d` instead
  of the constant ratio 0.81 (kept only for the v0 baseline);
  (3) the mobility scale prior is lognormal with τ_D = 0.133 (uniform rejected); the rate
  multipliers have τ_on ≈ 0.18, τ_loss ≈ 0.145 (gamma); these feed the twin (WP4);
  (4) **new finding: the mobility drifts during a movie** (β = 7.6, 0.8, 3.6 %/h; `07` § 1
  item 13). It does not move δ; it could move D_anchor by ≤ 4 % depending on what the truth
  means. A per-movie β in the WP3 engine is gated by G8; its link to LPS digestion is a
  hypothesis for WP4/WP5;
  (5) hints for later, not acted on: σ² larger at k = 1 (2.4σ); the spread of the loss
  multiplier may carry a weak signal of f = kdig/kloss (`07` § 1 item 2).
  Run time of `fit_emission.py`: 8.5 min with 20 workers (memory-bound; acceptable for a
  one-off). The v0 baseline would now read the pooled δ = 0.226 if re-run; v0 as archived used
  0.25.
