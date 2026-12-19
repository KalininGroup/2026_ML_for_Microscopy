# Counting phage–LPS bonds from motion alone: the second solution

> This is the account of the **second solution alone**, in its later version (v5 of this folder), whose answers
> were not submitted. The summary of the project, with both solutions, is
> [`summary/SUMMARY.md`](../../summary/SUMMARY.md). What the team submitted from this folder is
> [`v3c_submission/`](../v3c_submission/): the same bonds, `D_anchor` and sum `koff + kdig`, with the split of v1.

**Challenge 2.11 — Single-Bond Kinetics from Particle Diffusion** · Microscopy Hackathon 3,
track *Physics Discovery* · Code: <https://github.com/willymenacho/Single_bond_kinetics>
· Data: Conca, D. V., & Bally, M. (2026), Zenodo, doi:10.5281/zenodo.24957323 (CC BY 4.0).

## 1. The problem

P22 and 9NA phages land on a supported lipid bilayer that carries LPS, bind it with up to N
tailspike sites (N = 6 or 18), slow down with every bond, gain and lose bonds one at a time —
a loss is either a **release** (koff) or an enzymatic **cleavage** of the LPS (kdig) — and leave
when no bond is left. From the tracks alone (150 movies, 56 M positions) we answer the bond
count at every position and, per movie, kon, koff, kdig (1/s) and the one-bond mobility
D_anchor (µm²/s). Only six example movies carry any truth.

## 2. Approach: invert the experiment

Instead of training a classifier on six movies, we wrote down the physics as a generative model
and inverted it exactly (figure F1). Per movie: the bond count is a continuous-time Markov chain
(binding kon·(N − k), loss kloss·k, detachment from k = 1); each step's displacement is Gaussian
with the bond-dependent diffusion D(k) averaged over the step, plus localisation noise; each
particle has its own mobility scale; frames may be missing. The likelihood of every track is
computed exactly by forward–backward over k, with the particle's scale integrated out, and the
rates are fitted by maximum likelihood. The posterior gives the bond count at every position;
N of the test movies is chosen by marginal likelihood (N = 6 against N = 18). Every step is
validated on a **digital twin** — a simulator of the same model with known truth, scored with
the organisers' `score.py`.

## 3. What the data taught us

- **Each bond slows the phage by a fixed law**, D(k) = D_anchor/(k + δ), with δ ≈ 0.2 (1/D is
  linear in k with an offset; F2). Hence D(1) ≈ 0.8·D_anchor: reading the one-bond mobility as
  D_anchor costs ~0.1 log10. δ is fitted per movie (median 0.24, 5–95 % 0.11–0.60).
- **Particles are individuals**: each has its own mobility (lognormal, sd 0.13) and its own
  rates (sd ≈ 0.15–0.18), and the mobility drifts within a movie (fitted change over the hour
  −14 % to +33 %, median +2.5 %). Modelling
  the particle's mobility is the single largest gain of the model (ablation: +0.05–0.06 in bond
  accuracy, rate errors ÷4–7).
- **Bonds are only partly visible.** Adjacent bond levels differ in mobility by 1.2–1.8×, while
  one step scatters by 100 %: four in five individual bond changes cannot be seen one by one
  (event F1 = 0.27 on the real examples, 0.275 on their twins).

## 4. Cleavage versus release

Release and cleavage leave the same trace on a single particle; they differ in what they do to
the surface. **Only cleavage consumes LPS**, so binding slows down over the movie as LPS is
used up. We measure the LPS left, c(t) = 1 − κ·A(t) with A(t) the cumulative bond load, by a
binding clock inside the model (F4): c(T) falls to 0.47–0.67 at six times more particles or
LPS, 0.85–0.94 at reference settings, and stays at 1.00 in condition C12. Converting the
depletion into kdig needs the LPS inventory (L_ref = 1.7·10⁵ bonds, from two example movies
and a physical bound). Where one movie depletes too little, movies of the same
condition are pooled by an empirical-Bayes hierarchy over f = kdig/kloss: **f ≈ 0.5 in every
cleaving condition, and no cleavage at all in C12** (posterior probability 0.998). Answers
minimise the scorer's expected loss. Cleavage versus release is resolved statistically per
movie, never per event.

## 5. Results and validation

| | bonds (share exact) | kon | koff | kdig | D_anchor |
|---|---|---|---|---|---|
| baseline (windowed D on the ladder) | 0.424 | 0.165 | 0.285 | 0.462 | 0.023 |
| **final (v5)** | **0.560** | **0.005** | **0.110** | **0.077** | **0.004** |

Organisers' `score.py` on the example movies (three for bonds, three for parameters; parameter
columns are mean |log10 error|). **Partly in-sample**: δ and the mobility spread were measured
on the bond examples, L_ref on two kinetics examples.

Why to trust it (twins and held-out checks, F5–F7):

- **The bonds sit at the information limit.** Twins decoded with their *true* parameters reach
  0.512/0.582/0.581 against 0.507/0.580/0.589 on the real examples, and fitted equals true
  parameters within 0.002 in every hard setting (dt = 0.2 s 0.70, dt = 5 s 0.37, N = 18
  0.42–0.54, six times more particles at 1/6 LPS 0.83).
- **The bond posterior is calibrated** (expected calibration error 0.016 over 1.1 M positions).
- **N is right in 81 of 81 movies of known N** (leave-one-out condition prior); ten test movies
  hold N = 18.
- **kdig on twins**: 0.037 log10 error when a movie behaves like its condition; its 90 %
  interval covers the truth in 22 of 24 twins; kon and kloss intervals cover 89 % and 83 % on
  independent twins. Rate biases found on twins in hard settings (kon −0.10 log10 with six
  times more particles at 1/6 LPS, +0.06 at dt = 5 s) are corrected per condition.

## 6. Limits, and advice for the experiment

- In weakly depleted movies the koff/kdig split comes from the condition, not the movie: a
  movie without cleavage inside a cleaving condition would be answered f ≈ 0.5 (cost 1.3 log10
  on twins). One example's true f (0.73) falls outside its interval. L_ref rests on two movies.
- N cannot be read from motion where particles rarely hold more than two bonds (low LPS); there
  the condition decides.
- **Advice** (identifiability atlas on twins, one factor at a time, F7): to tell cleavage from
  release in a single movie, deplete the surface measurably — six times more phages, six times
  more LPS or a 2-h movie narrows the 90 % range of the cleaved share from 0.80 to 0.34–0.54,
  and the frame interval does not matter for it. To count bonds, film fast (0.70 exact at
  dt = 0.2 s against 0.42 at 5 s) and keep LPS low (0.82 at 1/6 LPS).

## 7. Reproducibility

Python package `bondkin` (NumPy, Numba, SciPy) with unit and recovery tests; one environment
file; every number in `docs/08-results.md` carries its command, commit and in-sample flag.
Figures F1–F15 (`docs/figures/`) are regenerated by `scripts/make_figures.py --publish`. Two
executed notebooks show the method on one movie (`notebooks/01_demo.ipynb`) and every result
with its figure (`notebooks/02_results_tour.ipynb`); an interactive page (`docs/explorer.html`,
also embedded in both notebooks) plays single tracks with their bond posterior. Dataset: Conca,
D. V., & Bally, M. (2026). *Questions Hackaton December 2026* [Data set]. Zenodo.
doi:10.5281/zenodo.24957323, CC BY 4.0.

---

*Not part of the two pages.* Figures referred to above, for the Google Docs copy (two fit on the
second page; F4 and F5 carry the two claims a reader will check first):
[F1](../docs/figures/F1_pipeline.png) pipeline ·
[F2](../docs/figures/F2_ladder.png) mobility law ·
[F3](../docs/figures/F3_track.png) one real track ·
[F4](../docs/figures/F4_depletion_clocks.png) cleavage versus release ·
[F5](../docs/figures/F5_ceiling.png) information limit ·
[F6](../docs/figures/F6_calibration.png) calibration and coverage ·
[F7](../docs/figures/F7_atlas.png) advice for the experiment.
