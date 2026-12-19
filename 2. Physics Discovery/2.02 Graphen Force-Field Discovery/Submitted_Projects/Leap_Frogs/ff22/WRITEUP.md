# Challenge 2.2: Graphene Force-Field Discovery, progress report (2026-12-14)

Draft: produced with AI assistance (Claude); all numbers still need checking by the team.

**Sections 1–6 are the state of 14 Dec.** Later work (thresholds from four models, the DFT-trained MACE model, other
voltages, electronic excitation) is in `RESULTS.md` and in the 2-page summary (`../paper/summary.pdf`). Section 7 lists
what became of the open items (updated 17 Dec).

## Goal
From a 50-frame HAADF-STEM video of Si-doped graphene (Valleti et al., Sci. Adv. 2021; Nion UltraSTEM, 100 kV, 30 mrad,
20 pA, 33.5 s/frame), derive a quantitative interaction law U(r)/F(r) for Si-C (and C-C), validate it independently,
and connect it to the observed structure and dynamics.

## 1. Data facts that shape the method
- **Calibration.** The graphene {10-10} FFT spot gives 0.1587 Å/px, so the field of view is 8.1 nm. The README's 16 nm
  does not fit 512 px. The length scale is fixed on graphene, so only ratios, strains and dynamics are results.
- **No thermal information in positions.** Each frame takes 33.5 s, far longer than a vibration period, so atom
  positions are time averages. Boltzmann inversion of bond-length histograms is therefore not valid.
  - Frame-to-frame jitter gives a localisation error of 0.082 Å per coordinate.
  - Noise alone gives a bond-length sd of 0.117 Å; the observed C-C sd is 0.125 Å.
  - We use a forward model of equilibrium geometry instead.
- **Atom-finder bias near Si.** The Si peak is about 4× brighter than C, and its tail pulls the neighbouring C centroids
  toward Si. We tested this on an abTEM simulation of the MACE structure (`bias_sim.py`, `finders.py`):

  | positions from | Si-C / C-C ratio | C1-C2 strain |
  |---|---|---|
  | truth (MACE) | 1.110 | −3.2 % |
  | centroid, 1/2/3 px window | 1.063 / 1.050 / 1.022 | −0.1 / +0.2 / +1.6 % |
  | joint Gaussian fit | 1.077 | +3.4 % |
  | given data coordinates | 1.106 ± 0.009 | +2.5 ± 0.4 % |

  The given coordinates cannot measure the Si-C geometry directly. Our earlier "buckling confirmed" claim was withdrawn.

## 2. Interaction model (`vff.py`, `fit_mace.py`)
- **Form.** A Keating-type valence force field written in torch: Morse bond stretch, ½kθ(cos θ − cos θ0)² angle bend,
  and an out-of-plane h² term for 3-fold C. Forces were checked against finite differences.
- **C-C terms.** Force-matched to MACE-MP-0 on rattled and strained graphene. Force RMSE 0.31 eV/Å (MACE RMS 1.50),
  energy RMSE 12 meV/atom.
  - r0 1.423 Å, D 2.31 eV, a 2.31 Å⁻¹ (k = 24.7 eV/Å²)
  - kθ 5.57 eV, k_oop 5.14 eV/Å²
- **Si-C terms.**
  - Stiffness and angle terms from MACE: D 4.06 eV, a 1.15 Å⁻¹ (k = 10.7 eV/Å²), θ0 115°, kθ 2.75 eV.
  - Bond length r0 fitted to the images (section 3).

## 3. Image-space fit of the 3-fold Si site (`patches.py`, `imgmodel.py`, `fit_exp.py`)
- **Data.** 38 embedded 3-fold Si sites (24 frames), cut as rotated, Si-centred 12×12 Å patches and averaged.
- **Model.** Incoherent HAADF: aberration-free probe (100 kV, 30 mrad) convolved with a Gaussian source. Free Si and C
  amplitudes and widths, plus background. Geometries are VFF relaxations with r0(Si-C) from 1.50 to 2.20 Å, buckled or
  held flat. No atom finder is involved.
- **Checks.**
  - On the noise-free abTEM image of MACE Si_sub3 the fit returns 1.578 Å (truth 1.582).
  - On synthetic averages with the experimental N and noise: MACE truth gives 1.589 ± 0.013 Å; flat truth 1.599 Å gives
    1.606 ± 0.013 Å.
- **Result.** Projected Si-C = **1.62 ± 0.05 Å** (bootstrap over instances). Variants of the fit radius and Si selection
  give 1.616–1.634 Å. Even and odd frames give 1.68 ± 0.08 and 1.58 ± 0.06 Å.
  - MACE (1.58 Å) is within 1σ.
  - The finder-based value (~1.57 Å) is short, as the bias test predicts.
- **Fitted bond length.** r0(Si-C) = **1.91 (1.77–2.09) Å**. The relaxed structure has a 3D Si-C of 1.85 Å and a height
  of 0.88 Å (MACE: 1.80 Å, 0.86 Å). The image fixes the projected length only; r0 and the Si height trade off along a
  ridge, and the MACE-fitted angle terms pick the point on it. So r0 is a model parameter of the strained defect, not a
  measured free bond length.
- **Limit.** One projection cannot measure the buckling. Synthetic buckled data also prefer the flat model in 71 % of
  resamples, so the height comes from the model's angle terms, not from the image.
- **Unexplained.** The fitted Si/C amplitude is 15–22 (Z^1.7 predicts about 4). This does not move the fitted length.

![laws](final_laws.png)

## 4. Transfer tests (Si structures never used in the Si fit)

| structure | Si-C 3D, VFF | Si-C 3D, MACE | Si height, VFF | Si height, MACE |
|---|---|---|---|---|
| 4-fold Si in divacancy | 1.94 Å | 1.90 Å | −0.45 Å | 0.00 Å |
| 2-fold edge Si | 1.87 Å | 1.83 Å | −0.91 Å | 0.01 Å |
| E(flat) − E(buckled), 3-fold Si | 1.67 eV | 1.04 eV | | |

Bond lengths transfer to within 2 %. Out-of-plane behaviour does not: one θ0 for Si wrongly buckles 4-fold and 2-fold Si.
A coordination-dependent (bond-order) term is needed (added later as a planarity term, see section 7).

The strain beyond 3.5 Å from Si is not usable as a constraint: frames 0–39 give +0.1 to +0.8 %, frames 40–49 give −0.3 to
−1.1 %. Frame-to-frame scan distortion dominates it.

## 5. Beam-driven dynamics (`track.py`, `si_refine.py`, `mf.py`, `dynamics.py`)
- **Tracking.** Frames are registered globally (affine) and then locally around each Si (median shift of the C atoms
  2.2–8 Å away). Si positions are refined by a Gaussian fit on the raw image.
- **Jump probability per Si per frame** (68 % block bootstrap):

  | Si type | n | jump 1.1–2.9 Å | jump or loss > 1.1 Å | any move > 0.5 Å (upper bound) |
  |---|---|---|---|---|
  | 3-fold embedded | 239 | 0.15 (0.13–0.17) | 0.19 (0.16–0.22) | 0.38 |
  | 4-fold | 57 | 0.19 | 0.26 | 0.53 |
  | edge | 304 | 0.24 | 0.39 | 0.59 |

- **Dose.** 4.2 × 10⁹ e per frame on 8.13 nm gives 6.3 × 10⁵ e/Å² per frame.
- **Law.** Event rate = σ × dose, with σ from McKinley–Feshbach knock-on at 100 kV (300 K thermal velocities).
  - The 3-fold Si jump cross-section is 26–34 b per Si (≈ 9–11 b per neighbouring C). We assume the knocked atom is one of its 3 C neighbours (the Susi 2014
    mechanism).
  - This gives a displacement threshold **E_d(C next to Si) ≈ 16.4–17.1 eV**, or 13.6 eV if all moves > 0.5 Å are real.
- **Consistency.** The most energy a 100 kV electron can transfer to a C at rest is 20.06 eV, below pristine E_d ≈ 21 eV,
  so only thermal motion lets the beam displace pristine C. Susi's 100 kV cross-section gives ≈ 0.3 b per pristine C,
  about 30× less than the ≈ 10 b per C next to Si. Pristine knock-ons are rare but not absent (44 expected in our movie,
  none seen, most likely refilled; §6), so the Si sites change far faster than the lattice.

![disp](si_disp.png)

## 6. What was validated against what

| result | independent check |
|---|---|
| localisation error 0.082 Å | C-C bond sd (0.125 vs 0.117 Å from noise alone) |
| finder bias | abTEM simulation of the MACE structure |
| image-fit method | abTEM image and synthetic data with known truth |
| projected Si-C 1.62 Å | MACE-MP-0 (1.58 Å); even vs odd frames |
| VFF transfer | MACE on 4-fold and edge Si (not in the fit) |
| E_d 16–17 eV | kick MD with MACE-MP-0, GFN2-xTB, DFT (PBE) and a DFT-trained MACE: the last three lie inside the movie's band (`RESULTS.md`, threshold ladder) |

## 7. Open items of 14 Dec: status on 17 Dec

| # | Item | Status |
|---|---|---|
| 1 | MACE MD thresholds, pristine and C next to Si | **Done, and extended.** MACE-MP-0: pristine 18.3–18.8 eV, C next to Si 14.4–14.8 (+z) and 16.1–16.6 eV (−z), about 2 eV too soft. Also 20 kick directions, GFN2-xTB, DFT and two fine-tuned MACE models. The DFT-trained model predicts 0.18 jumps per frame with nothing fitted (observed 0.19). |
| 2 | Bond-order Si–C law; test on edge Si | **Partly.** The wrong buckling of 2-fold and 4-fold Si is fixed by a coordination-dependent planarity term (k = 2.47 and 3.94 eV/Å²), not by a bond-order form. Bond breaking is described by the fine-tuned MACE model, not by the simple force field. The edge-Si image fit was done but does not test the law: about half of the "edge" Si have extra intensity at the third site, and edge Si project 0.17 Å shorter than the one edge model. |
| 3 | Literature check | **Mostly done.** Susi 2014 read in full (dose definition, mechanism); Meyer 2012 used for the pristine threshold and its velocity model; in addition Susi 2016 (data refitted), Tripathi 2018 and Chirita 2022. Ramasse 2013 checked on its abstract (3-fold Si sp3-like, i.e. out of plane). A tilt-series measurement (Hofer et al., arXiv:1809.08946) gives a 3D Si–C of 1.68 ± 0.07 Å: the DFT-trained MACE (1.76 Å) is closest, the image-fitted force field (1.85 Å) is 2.4σ too long. |
| 4 | Error model for the ambiguous 0.5–1.1 Å moves | **Done.** A synthetic movie with known exchange jumps, through the unchanged tracking, recovers the jump rate (0.148 vs 0.149 true), every jump within 6° of its bond, and no 0.5–1.1 Å moves. So the tracking and the direction analysis are sound, and the real movie's small moves and unaligned jumps are properties of the sample, not of the analysis. Follow-up: two real frame pairs (34, 39) are badly registered and explain the edge-Si miss of the held-out test; and jumps are mostly recorded in frame pairs where the surrounding lattice matches poorly. A rate estimate from the time lag (real jumps persist, single-frame artefacts do not) gives **0.16 per frame (0.14–0.19)** instead of 0.19, with a spurious part of about 0.04; two other estimates agree. The no-fit prediction (0.18) stays inside this range. |

Still open: a bond-order law that also breaks bonds, local registration on the image instead of the finder coordinates, and the
items listed under "what we do not claim" in the summary (Si height, exact dose, jump mechanism, a dynamical model
of electronic excitation, edge and 4-fold Si dynamics).

## Code map (`ff22/`)
- Data and noise: `common.py`, `jitter.py`, `data_obs.py`
- Models: `relax_models.py` (MACE) → `models/`; `mace_set.py`, `vff.py`, `fit_mace.py`, `forward.py`
- Bias and image fit: `bias_sim.py`, `finders.py`, `patches.py`, `imgmodel.py`, `fit_exp.py`, `synth_control.py`,
  `fit_si_r0.py`, `plot_final.py`
- Dynamics: `track.py`, `si_events.py`, `event_montage.py`, `si_refine.py`, `mf.py`, `dynamics.py`, `md_threshold.py`
- Detailed log: `RESULTS.md`
