# 08 — Results and validation (WP9)

Every number below was produced by code in this repository; each section names the command, the
commit and whether the number is **in-sample** (tuned on the same movies) or **validated** (twins
with known truth, or movies not used for the choice). Tables are regenerated under
`results/tables/` (versioned); figures under `results/figures/`, with the published copies under
[`docs/figures/`](figures/). The same results as a notebook with every figure:
[`notebooks/02_results_tour.ipynb`](../notebooks/02_results_tour.ipynb). Dataset: Conca & Bally 2026,
doi:10.5281/zenodo.24957323 (CC BY 4.0).

Status: all sections final as of 17 Dec 2026 (v5 installed 10:24 UTC). "v5" on this page is the later version of
this model, in `submission/`. The team submitted **v3c** ([`v3c_submission/`](../v3c_submission/)): the bonds,
`D_anchor`, `kon` and `koff + kdig` of this model at commit `0431caa`, with the split of v1 (in the table of
section 1, row v3 has the same scores for the bonds, `kon` and `D_anchor`). The sections on the bonds, on
`D_anchor` and on the validation with twins describe the engine that both share; the sections on the split of
`koff` and `kdig` describe v5 only.

## 1. Scores on the examples (organisers' `score.py`, unmodified)

Command: `scripts/py scripts/score_examples.py --version <v> …`; log
`results/tables/scores_log.md` (one row per run, with commit and raw output). Bonds: share of
positions with the exact count on the three bond examples (1,109,999 positions). Parameters: mean
|log10 error| on the three kinetics examples.

| version | what changed | bonds | kon | koff | kdig | D_anchor |
|---|---|---|---|---|---|---|
| v0 | baseline: windowed D on the ladder, flux balance | 0.424 | 0.165 | 0.285 | 0.462 | 0.023 |
| v1 | HMM with exact CTMC tables, particle scale marginalised | 0.560 | 0.019 | 0.177 | 0.526 | 0.013 |
| v2 | δ free per movie | 0.560 | 0.026 | 0.181 | 0.524 | 0.004 |
| v3 | kinetics from the LPS depletion clock (WP5) | 0.560 | 0.011 | 0.238 | 0.569 | 0.004 |
| v4 | N inferred for test movies (WP6; identical here) | 0.560 | 0.011 | 0.238 | 0.569 | 0.004 |
| v5 | class hierarchy over kdig/kloss, expected-loss answers, WP8 corrections, ten N = 18 profiles | 0.560 | 0.005 | 0.110 | 0.077 | 0.004 |

**In-sample flags.** δ and τ_D were measured on the three bond examples with their truth (WP2):
the bond scores are partly in-sample. L_ref is calibrated on two kinetics examples (SAUJ7P,
X6BIQ3): koff and kdig are partly in-sample. The six examples are left out of the WP7
hyperparameter fit. The v5 koff/kdig moved from 0.100/0.067 (first v5) to 0.110/0.077 when the
global centre of f stepped one grid point (μ0 0.10 → 0.00) as N = 18 test profiles entered: the
hyperparameters are soft (Δ log L < 1 over τ 0.2–0.5), and this is the size of that softness.

## 2. Bonds: the information limit (WP4, WP8)

**Bayes ceiling** (twins decoded with their true parameters, same decoder; `scripts/run_twin.py`,
WP4, `07` § 12): 0.512, 0.582, 0.581 for twins of 8PXAOX, 9HV39E, BWPU3Z
against 0.507, 0.580, 0.589 on the real movies. Fitted parameters decode as well as the true ones
(0.570 against 0.569 over 30 twins). **Validated**: under the model, the bonds are at the limit
of what the motion carries.

**Hard settings** (`scripts/run_hard_twins.py`, commit c424df7; table `07` § 12.1; figure F5):
fitted = ceiling within 0.002 in every setting — dt = 0.2 s 0.70, C15 0.83, N = 18 0.42 (C01)
and 0.54 (C03), high noise 0.51, dt = 5 s 0.37. No engine refinement passes gate G8.

## 3. Bond posterior calibration (WP9)

Command `scripts/py scripts/run_validation.py reliability` (commit c424df7+uncommitted);
`results/tables/validation_reliability.md`; figure F6a. On the three bond examples (1.11 M
positions) the hit rate of the decoded k follows its posterior probability: expected calibration
error 0.016, largest bin gap 0.031 (in the sparsest bin, 87 positions; ≤ 0.019 in every bin with
more than 20,000 positions). The posterior is slightly over-confident (hit rate 0.6–1.9 points
below the stated probability). **Partly in-sample** (δ and τ_D from these movies).

## 4. Bond events (WP9)

Command `scripts/py scripts/run_validation.py events`; `results/tables/validation_events.md`.
Events are unit changes of k between consecutive positions, matched within ±3 frames (same
track and sign), from the submitted per-position decision (a Viterbi path was not built).

| data | decoder | true events | reported | precision | recall | F1 | timing error (frames) |
|---|---|---|---|---|---|---|---|
| 3 bond examples | v5 (fitted) | 65,224 | 31,029 | 0.417 | 0.199 | 0.269 | 1.49 |
| 30 twins of them | fitted | 664,027 | 324,304 | 0.419 | 0.205 | 0.275 | 1.48 |
| 30 twins of them | true parameters | 664,027 | 332,091 | 0.420 | 0.210 | 0.280 | 1.49 |

Reading: four in five bond changes are not visible one by one in the motion, and the decoder
reports about half as many changes, 42 % of them within 3 s of a true one. The reason is the
level spacing against the scatter of a single step: one step's squared displacement scatters by
100 % (exponential), while adjacent levels differ in D by a factor (k + 1 + δ)/(k + δ), 1.8
between one and two bonds but 1.2 between five and six, so a change shows only after tens of
frames; true states between two changes last a median of 8, 11 and 28 s in the three bond
examples (7–25 % of them 3 s or less; dt = 1 s). The real movies match their
twins (F1 0.269 against 0.275), so the model predicts its own event resolution. Whether a given
loss was a release or a cleavage is not resolved per event; only the movie-level share
f = kdig/kloss is (section 6).

## 5. N of the test movies (WP6)

Command `scripts/py scripts/run_select.py fit` then `decide` (commit 9960a04);
`results/tables/n_selection.md`. Marginal likelihood at N = 6 and N = 18 with a class prior on
N-free features: **81/81 movies of known N right** (75 data/, 6 examples; leave-one-out for the
class prior; 79/81 with equal prior odds, the misses in C14/C15 where particles rarely exceed two
bonds and kon·N is all the motion fixes). Test: 10 movies N = 18 (margins Λ 12.6–76), 65 N = 6.

## 6. Release versus cleavage (WP5, WP7)

Commands in `04` § 14 (commits cb1a42f, b603911, 6a28540; final table `hierarchy_v5.md` generated
17 Dec 10:23 UTC with c424df7+uncommitted). The split of kloss into koff and kdig
is decided per movie by the LPS depletion it causes (binding clock c(t)), pooled per class:
f ≈ 0.5 in every cleaving class (class centres 0.45–0.59, τ = 0.35), no cleavage in C12
(P = 0.998; log BF +8.6 with the test movies assigned to it). Twins (`hierarchy_v5.md`,
**validated**): class-consistent twins kdig error 0.037 log10 (interim prior 0.256), koff 0.037;
a kdig = 0 movie hidden in a cleaving class costs 1.32 log10 on average (1.97 in C09, where the
profile is weak; 0 in C13, where the profile finds the zero): the stated price of pooling. kdig
is inside its 90 % interval in 22 of 24 twins. These are the numbers of the final v5; the first
v5 (17 Dec 00:57 UTC, before the WP8 corrections and the N = 18 test profiles) gave 0.999,
+9.1, 0.029, 0.031 and 1.33.

## 7. Ablation (WP9)

Command `scripts/py scripts/run_validation.py ablation` (commit c424df7+uncommitted);
`results/tables/validation_ablation.md`, raw scorer output `validation_ablation_score.txt`.
Each step refits the three bond examples (partly in-sample: δ and τ_D come from them) and one
WP4 twin of each (truth known, **validated**) with one more part of the model switched on.

| step | bonds, examples | bonds, twins | kon error, twins | kloss error, twins | D_anchor error, twins |
|---|---|---|---|---|---|
| v0 baseline (windowed D on the ladder) | 0.424 | — | — | — | — |
| HMM, 1/k ladder (δ = 0), no particle scale | 0.494 | 0.508 | 0.126 | 0.086 | 0.063 |
| + measured ladder (δ of the particle) | 0.496 | 0.510 | 0.106 | 0.081 | 0.022 |
| + particle mobility scale (τ_D = 0.133) = v1 | 0.560 | 0.559 | 0.016 | 0.018 | 0.002 |
| + δ free per movie (v2–v5) | 0.560 | 0.559 | 0.016 | 0.018 | 0.004 |

Parameter errors: mean |log10 error| over the three twins (one twin per example: indicative).
Reading: the exact HMM alone gains 0.07 over the windowed baseline; the measured ladder fixes
D_anchor (0.063 → 0.022: under 1/k the fit reads D(1) as D_anchor) but barely moves the bonds;
**the particle's own mobility scale is the largest single gain** (+0.05–0.06 in bonds, rate
errors down by a factor 4–7; without it the rates come out biased low, presumably because a fast
particle is read as one holding fewer bonds). δ free per movie changes nothing on these twins (their δ is the particle's);
it was adopted because δ varies between movies (WP3, gate G1). The pair emission (bridge-mean
step variance) is in the engine from v1 and was not ablated. Kinetics through the versions
(section 1): the depletion clock (v3) and the class hierarchy with expected-loss answers (v5)
are what move koff and kdig (0.524 → 0.077 for kdig).

## 8. Interval coverage (WP9)

Command `scripts/py scripts/run_validation.py coverage` (commit c424df7+uncommitted);
`results/tables/validation_coverage.md`; figure F6b. 90 % intervals built as in production
(`run_hierarchy.py`: posterior quantiles over (L_ref, f), widened by the twins' spread), tested
on the 18 atlas twins, which were **not** used to set that spread (**validated**), plus the WP7
twin check for kdig with the class prior.

| parameter | twins | covered | coverage | note |
|---|---|---|---|---|
| kon | 18 atlas | 16 | 0.89 | both misses in the 1/6-LPS cell |
| kloss | 18 atlas | 15 | 0.83 | misses: 1/6 LPS (2), 1/6 particles (1) |
| D_anchor | 18 atlas | 15 | ≥ 0.83 | lower bound: only the twin-spread part of the width |
| kdig, koff | 18 atlas | 18, 18 | 1.00 | movie alone, flat prior on f: wide intervals, over-covering |
| kdig | 24 depletion twins | 22 | 0.92 | production class prior (WP7) |

Reading: where a movie carries information the intervals hold their 90 %; the misses sit in
the low-information cells. At 1/6 LPS the profile rates are biased low (kon −0.086, kloss −0.059
log10 on these twins), the same bias the C15 twins showed (kon −0.10, kloss −0.044) and that
production corrects for C15; the atlas twins are not a class, so no correction was applied.
Coverage of kloss is therefore slightly below target where LPS is scarce.

## 9. Identifiability atlas and advice for the experiment (WP9)

Command `scripts/py scripts/run_atlas.py --seeds 2 --jobs 8` (commit c424df7+uncommitted;
13,268 s); `results/tables/atlas_summary.md`; figure F7. Twins of SAUJ7P (C09 kinetics example,
its true parameters, f = kdig/kloss = 0.55), one factor changed at a time, 2 seeds per cell
(**validated**, simulated; interactions between factors not measured). kdig from the movie
alone (flat prior on f, no class pooling): the width of the 90 % interval of f says how well
one movie separates cleavage from release (1 = no information).

| factor | level | tracks | positions | true c(T) | f interval width | bonds share exact |
|---|---|---|---|---|---|---|
| reference | 1× particles, 1× LPS, dt 1 s, 1 h | 954 | 322 k | 0.92 | 0.80 | 0.535 |
| particle concentration | 1/6× | 174 | 67 k | 0.98 | 0.91 | 0.533 |
| particle concentration | 6× | 4,863 | 1.38 M | 0.67 | **0.34** | 0.559 |
| LPS concentration | 1/6× | 944 | 71 k | 0.95 | 0.90 | **0.823** |
| LPS concentration | 6× | 995 | 1.73 M | 0.87 | 0.49 | 0.441 |
| frame interval | 0.2 s | 1,042 | 1.72 M | 0.91 | 0.81 | **0.704** |
| frame interval | 5 s | 784 | 63 k | 0.92 | 0.84 | 0.422 |
| movie length | 0.5 h | 481 | 142 k | 0.96 | 0.90 | 0.530 |
| movie length | 2 h | 1,865 | 644 k | 0.84 | 0.54 | 0.540 |

The kdig errors of these answers (0.04–0.10 log10) say little: with a flat prior the answer sits
near f = 0.5 whatever the width, and the truth is 0.55.

**Advice for the experiment** (two sentences, from this table): to tell cleavage from release
in a single movie, deplete the surface measurably — six times more phages (or six times more
LPS, or a 2-h movie) shrinks the 90 % range of the cleaved share from 0.8 to 0.34–0.54, while the
frame interval does not matter for it. To count bonds, film fast (dt = 0.2 s: 0.70 exact against
0.53 at 1 s and 0.42 at 5 s) and keep LPS low, where few bonds form and each one shows (0.82 at
1/6 LPS against 0.44 at 6×).

## 10. Profile pipeline at N = 18 (C01) and dt = 0.2 s (C10) (WP8 follow-up)

Command `scripts/py scripts/run_depletion_twin.py --only C01_hard C10_hard --seeds 5 --jobs 10
--u-nodes 3 --v-nodes 3 --x-nodes 1 --drift --tag _hard2` (commit c424df7+uncommitted; 9,699 s);
`results/tables/depletion_twin_hard2_rows.csv`. Templates CZU2XZ (C01) and L7GDB1 (C10) with
their v4 fit and WP7 share f; **validated** (twins).

| setting | twins | kon bias (log10) | kloss bias (log10) | G7 | true c(T) | c(T) read |
|---|---|---|---|---|---|---|
| C01, N = 18 | 5 | −0.025 ± 0.012 (one twin positive) | −0.005 ± 0.006 | no correction | 0.87–0.89 | 0.83–1.00 |
| C10, dt = 0.2 s | 5 | +0.007 ± 0.006 | +0.012 ± 0.004 (5 of 5 positive) | kloss corrected | 0.93–0.94 | 0.88–1.00 |

The plain fit's rate bias at N = 18 (kon −0.03, kloss −0.04 on the WP8 twins) mostly vanishes
in the profile, as it did at reference settings (C09). v5 was regenerated with the C10 kloss
correction (10:24 UTC; example scores unchanged, as no example is C10).

## Figures

| ID | File (`results/figures/`) | Command |
|---|---|---|
| F1 | `F1_pipeline.png` | `scripts/py scripts/make_figures.py --only F1` |
| F2 | `F2_ladder.png` | `… --only F2` (WP2 fits, in-sample) |
| F3 | `F3_track.png` | `… --only F3` |
| F4 | `F4_depletion_clocks.png` | `… --only F4` (redrawn 17 Dec by `bondkin.viz.depletion_clocks`: same movies, profiles `v2c` and numbers as the WP5 figure of `scripts/plot_depletion.py`; the landing clock is drawn as the rejected alternative) |
| F5 | `F5_ceiling.png` | `… --only F5` |
| F6 | `F6_calibration.png` | `… --only F6` |
| F7 | `F7_atlas.png` | `… --only F7` |
| F8 | `F8_parameters.png` | `… --only F8` |
| F9 | `F9_scores.png` | `… --only F9` (section 1, from `scores_log.md`) |
| F10 | `F10_ablation.png` | `… --only F10` (section 7) |
| F11 | `F11_delta.png` | `… --only F11` (`delta_free.csv`, WP3; 46 movies) |
| F12 | `F12_events.png` | `… --only F12` (section 4) |
| F13 | `F13_n_selection.png` | `… --only F13` (section 5, `n_selection.csv`) |
| F14 | `F14_depletion_by_class.png` | `… --only F14` (section 6; stored profiles `v2c`, `v4p18`) |
| F15 | `F15_cleaved_share.png` | `… --only F15` (section 6, `kinetics_v5.csv`, `hierarchy_v5.md`) |

All figures are drawn by `bondkin.viz`; `scripts/py scripts/make_figures.py --publish --animation`
writes them to `results/figures/` and to `docs/figures/` (with `F3_track.gif`, the animated F3).
F9–F15 draw tables of the sections named; they add no number. Interactive view of single tracks
(posterior P(k | track), step length, the movie's c(t) and answers):
[`docs/explorer.html`](explorer.html), built by `scripts/py scripts/make_explorer.py` from the
stored v4 fits (8 movies, 48 tracks; the recomputed decode equals the stored one in 100 % of
their positions). The same view is embedded in the notebooks (`bondkin.explorer`):
`02_results_tour.ipynb` § 4 shows those 8 movies, a movie with six times more LPS (79CHLZ, C08)
and one long track (BWPU3Z, track 209, 1,493 positions), each with the same check printed;
`01_demo.ipynb` § 3 shows six tracks of BWPU3Z with the posterior fitted in that notebook.
