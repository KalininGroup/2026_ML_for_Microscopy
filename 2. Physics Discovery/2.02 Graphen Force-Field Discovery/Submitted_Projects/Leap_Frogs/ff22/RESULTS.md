# Challenge 2.2: first results (2026-12-14)
Scripts: common.py, jitter.py, data_strain.py, relax_models.py (MACE-MP-0 medium, float64), model_strain.py. Models: models/*.extxyz.
Scale: 0.1587 Å/px (FFT). The data scale is calibrated on graphene, so we compare ratios to C-C (data 1.437 Å, MACE 1.4265 Å).

## 1. The bond-length histogram holds no thermal information
- Pixel dwell (µs) >> vibration period (ps), so each centroid is a time-averaged position. Thermal motion only broadens the peak.
- Frame-to-frame jitter of matched C atoms, after removing an affine fit and the local smooth distortion:
  sigma_loc ≈ 0.082 Å per coordinate, so noise alone gives a bond sd ≈ 0.117 Å.
- Observed C-C sd is 0.125 Å, which leaves ≈ 0.04 Å of real static disorder or strain.
  Boltzmann inversion of g(r) would therefore fit noise. We fit equilibrium geometry (forward model) instead.

## 2. Substitutional Si: data vs MACE. SUPERSEDED, see section 4 (finder bias)
| quantity | data | MACE Si_sub3 |
|---|---|---|
| projected Si-C / C-C (3-fold Si) | 1.106 (frames 0-39), 1.094 (40-49) | 1.109 |
| 3-fold Si-C mean, GMM main comp. (Å, data scale) | 1.594 ± 0.109 (68 %) | 1.594 |
| C-C strain, bonds 0-2 Å from Si | −2.0 ± 0.7 % | −3.2 % |
| C-C strain, bonds 2-3 Å from Si | +1.6 ± 0.3 % | +1.3 % |
| C-C strain, beyond 4 Å | ~0 (±0.4, frame-dependent up to 1 %) | < 0.15 % |
MACE gives a 3D Si-C of 1.80 Å and a Si height of +0.86 Å. A flat 3-fold Si would project at ≈ 1.80 Å (ratio 1.26), which the data rule out.
So the 2D projection already measures the out-of-plane buckling: h ≈ sqrt(1.80² − 1.59²) ≈ 0.85 Å.
No population at the flat 4-fold divacancy value (MACE 1.90 Å, ratio 1.33).
Error bars are naive SE. Frames are correlated (same atoms repeat), so the real uncertainty is larger; bootstrap over Si identities is to do.

## 3. Edge Si (≤2 C neighbours, 54 % of Si instances)
Main component 1.75 Å vs MACE flat edge Si 1.85 Å, so edge Si is shorter than this one edge model. Edge geometry and
reconstruction are not explored yet (one model only).

## Next
1. Interpretable force field: Keating-type VFF (C-C and Si-C stretch, angle bend, out-of-plane term), C-C from graphene
   literature/MACE, Si-C r0 and stiffness fitted to the data (projected ratio + strain profile). Prediction tests on held-out
   frames and on the DV4 / edge geometries and energies vs MACE (and DFT spot checks) = independent validation.
2. Bootstrap over Si identities for honest error bars; track Si across frames (hops, beam-driven).
3. Cross-check sigma_loc with abTEM images + same peak finder (optional now that jitter gives it from data).

## 4. Atom-finder bias near Si invalidates direct use of the given coordinates (update, same day)
- With topological shells (C1-C2 = bonds of Si's neighbours; data_obs.py, block bootstrap over 5-frame blocks), train frames give:
  ratio 1.106 ± 0.009, C1-C2 strain +2.5 ± 0.4 %. MACE predicts −3.2 % for C1-C2, the opposite sign.
- abTEM HAADF of MACE Si_sub3 (100 kV, 30 mrad, 80-200 mrad, source 0.45 Å, 0.159 Å/px; bias_sim.py) plus centroid finders
  (finders.py) on the noise-free image:

  | finder | ratio Si-C/C-C | C1-C2 strain |
  |---|---|---|
  | truth | 1.110 | −3.2 % |
  | centroid w = 1/2/3 px | 1.063 / 1.050 / 1.022 | −0.1 / +0.2 / +1.6 % |
  | joint multi-Gaussian | 1.077 | +3.4 % |

  The bright Si tail (peak about 4x C) pulls C1 toward Si. That shortens Si-C and stretches C1-C2, the same sign as the data.
- Consequence: the observables near Si depend on the (unknown, DL-based) finder. The data ratio 1.106 does not prove the
  0.86 Å buckling. With a centroid-like bias of about −0.06 the true ratio would be about 1.17 (h ≈ 0.7 Å), but this is finder-dependent.
- Fix: fit in image space. Average aligned experimental patches around 3-fold Si over all frames and compare with simulated
  images (MACE buckled, flat, VFF family). Calibrate probe and source on the pristine lattice. No finder in the loop.
- Far-field strain bins (> 3.5 Å) are hardly affected by the bias (< 0.3 %).

## 5. VFF built (vff.py, torch autograd, forces checked by finite differences)
- Keating form: Morse bonds (CC, SiC), (cos θ − cos θ0)² angles, out-of-plane h² for 3-fold C. Topology fixed.
- C-C terms force-matched to MACE (pristine, rattles ≤ 0.08 Å + ±1.5/3 % strains): force RMSE 0.31 eV/Å of 1.50 RMS,
  energy 12 meV/atom. r0 1.423 Å, Morse D 2.31 eV, a 2.31 1/Å (k = 24.7 eV/Å²), kθ 5.57 eV, k_oop 5.14 eV/Å².
- MACE-VFF Si terms (reference only): r0 1.918 Å, k 10.7 eV/Å², θ0 115°. Relaxed: Si-C 1.85 Å, h 0.89 Å (MACE 1.80, 0.86).
  It misses the MACE C1-C2 strain (−4.1 vs −3.2 %).
- Fitting the Si terms to data waits for the image-space observables.

## 6. Image-space fit of 3-fold Si and the data-informed Si-C law (imgmodel.py, fit_exp.py, synth_control.py, fit_si_r0.py)
- Data: 38 embedded 3-fold Si (24 frames) cut as rotated, Si-centred 12×12 Å patches (patches.py), averaged.
- Model: incoherent HAADF, aberration-free probe (100 kV, 30 mrad) ⊗ Gaussian; free Si and C amplitudes, separate widths
  for Si and C (averaging on Si blurs the neighbours more), background; fit disc r < 4.5 Å (3.0 Å as a check).
  Geometry family = VFF Si_sub3 relaxed with r0_SiC 1.50-2.20 Å (buckled), plus a flat-constrained family.
- Checks: on the noise-free abTEM image of MACE Si_sub3 the fit returns d_proj 1.578 Å (truth 1.582).
  Synthetic data at experimental N and noise: MACE truth 1.582 → 1.589 ± 0.013; flat truth 1.599 → 1.606 ± 0.013.
- Result: projected Si-C = **1.62 ± 0.05 Å** (bootstrap over instances; r_fit 3.0/4.5 Å and a looser Si selection give
  1.616-1.634). Ratio to C-C 1.14. MACE 1.582 is within 1σ. The finder-based value (1.106 × C-C ≈ 1.57 Å) is short, as
  the bias analysis (section 4) predicted.
  Even/odd frames: 1.68 ± 0.08 vs 1.58 ± 0.06 (consistent). Frames 40-49 hold only 2 instances: no usable test split.
- Buckling is NOT determined. The flat family fits slightly better, but synthetic MACE (buckled) data also prefer it in
  71 % of resamples: a single projection cannot separate h. h ≈ 0.9 Å follows only from assuming the VFF/MACE angle terms.
- Experimental contrast: Si/C amplitude about 15-22 with Si width 0.31 Å vs C 0.48 Å (Z^1.7 predicts about 4 at equal width).
  Integrated Si/C about 8. Not understood; it does not move d_proj (widths and amplitudes are free).
- Si-C law: Morse D 4.06 eV, a 1.147 1/Å (k 10.7 eV/Å²), θ0 115°, kθ 2.75 eV from MACE force matching; r0_SiC fitted to the
  image: **r0 = 1.91 (1.77-2.09) Å**. Relaxed Si_sub3: Si-C 3D 1.85 Å, h 0.88 Å (MACE 1.80, 0.86).
  So data and MACE agree within error; the data constrain r0 only to ±0.15 Å.
  Read r0 with care: the image fixes only the *projected* Si-C (1.62 Å); r0 and the Si height lie on a ridge
  (3D length ≈ √(1.62² + h²)), and the point on the ridge (h ≈ 0.9 Å) is set by the MACE-fitted angle terms (θ0, kθ), not by
  the data. r0 is a parameter of the strained defect, not the equilibrium length of a free Si-C bond.
- Transfer (structures never used in the Si fit), VFF vs MACE:

  | structure | Si-C 3D VFF | Si-C 3D MACE | height VFF | height MACE |
  |---|---|---|---|---|
  | Si_DV4 (4-fold) | 1.94 | 1.90 | −0.45 | 0.00 |
  | Si_edge2 (2-fold) | 1.87 | 1.83 | −0.91 | 0.01 |
  | flat − buckled Si_sub3 energy | 1.67 eV | 1.04 eV | | |

  Bond lengths transfer to 2 %; the out-of-plane behaviour does not: a single θ0 for Si wrongly buckles 4-fold and 2-fold Si.
  A coordination-dependent angle term is needed for those.
- Far-field strain bins do not help: train frames give +0.1 to +0.8 %, test frames −0.3 to −1.1 %, while every VFF/MACE
  model gives |strain| < 0.6 %. Frame-to-frame scale changes (scan distortion) dominate them.
- Figure: final_laws.png (U(r), F(r) for C-C and Si-C with the 68 % band; χ² vs projected Si-C).

## 7. Beam-driven Si dynamics (track.py, si_refine.py, mf.py, dynamics.py; 2026-12-14, in progress)
- Frames registered to frame 0 (composed affine maps), then locally (median shift of C atoms 2.2-8 Å around each Si).
  Si positions refined by a Gaussian fit on the raw image. Global affine alone is not enough (C median displacement 0.33 Å).
- Per-frame Si displacement (si_disp.png): embedded 3-fold Si stay < 0.5 Å in 62 % of frames.

  | Si type | n | jump 1.1-2.9 Å | jump or loss > 1.1 Å | any move > 0.5 Å (upper bound) |
  |---|---|---|---|---|
  | 3-fold embedded | 239 | 0.15 (0.13-0.17) | 0.19 (0.16-0.22) | 0.38 |
  | 4-fold | 57 | 0.19 | 0.26 | 0.53 |
  | edge | 304 | 0.24 | 0.39 | 0.59 |

  (68 % block bootstrap over 5-frame blocks). 0.5-1.1 Å moves are ambiguous (registration tail vs real).
- Dose (Valleti 2021 methods: Nion UltraSTEM 200, 100 kV, 20 pA, 33.5 s/frame, 4.2e9 e/frame) on our 8.13 nm FOV:
  6.3e5 e/Å² per frame.
- Cross-section per 3-fold Si: 26-34 b. McKinley-Feshbach (100 kV, C, thermal 300 K classical) with knock-on of one of the
  3 C neighbours: **E_d(C next to Si) ≈ 16.4-17.1 eV** (13.6 eV if all > 0.5 Å moves are real).
  E_max(C, 100 kV) = 20.06 eV < pristine E_d ≈ 21 eV: pristine lattice stable, Si sites active, as observed.
- Noise reference (c_noise.py, c_noise.npz; 2026-12-15): the same pipeline on pristine-like C (3 C neighbours, > 5 Å from
  any Si; n = 7173 over 48 frame pairs) gives σ = 0.30 Å per coordinate, median displacement 0.33 Å, 23.6 % > 0.5 Å and
  0.33 % > 1.1 Å. So the 0.5-1.1 Å band is mostly registration/localisation noise, and the 1.1 Å jump cut leaks < 1 %.
  C is dimmer than Si, so this is an upper bound for the Si noise. si_refine.py refactor checked: si_disp.pkl identical.

## 7a. MACE-MP-0 displacement thresholds (md_threshold.py, 2026-12-15)
NVE, 160 atoms, 0.25 fs, 120 fs, float32, 0 K start; bisection to 0.44 eV. Kick along the beam axis (θ = 0).

| case | threshold (eV) | outcome above threshold |
|---|---|---|
| pristine C, +z | 18.31-18.75 | C sputtered (laptop CPU) |
| C next to 3-fold Si, +z (toward the Si bulge) | 14.38-14.82 | C sputtered; Si relaxes into the vacancy, 4-fold SiC4 (Curta) |
| C next to 3-fold Si, −z | 16.12-16.56 | rearranged: Si flips to −z, C stays bonded (bond inversion) (Curta) |

- MACE puts pristine graphene at 18.3-18.75 eV, ~2.6 eV below the experimental 21.1 eV (Meyer 2012). Taken at face value,
  MACE would let 100 kV electrons (E_max 20.06 eV, 22.1 eV with +2 v_rms) sputter pristine graphene, which is not seen.
  So MACE-MP-0 thresholds are low by ~2.6 eV here. A constant shift (rough calibration, assumes the same error at
  the Si site; to be checked by DFT) gives +z ≈ 17.2 eV, −z ≈ 18.9 eV.
- Image-derived E_d (16.4-17.1 eV) sits between the raw MACE si_nb values and close to the shifted +z value.
  Angle-resolved E_d(θ, φ) and the resulting jump probability: see below.

### Angle-resolved thresholds (Curta GPU array 27025074, 21 tasks, 0.5–5 min each on one GPU; ed_angle.py)
θ = tilt from the surface normal; φ = 0 toward the Si, 90 sideways, 180 away. Raw MACE values (eV).

| side | θ | toward Si (φ 0) | sideways (φ 90) | away (φ 180) | E_max cos²θ |
|---|---|---|---|---|---|
| +z | 0 | 14.38-14.82 | | | 20.06 |
| +z | 10 | 15.55-15.97 | 11.36-11.78 | 13.46-13.88 | 19.45 |
| +z | 20 | 17.72-18.08 | 11.24-11.60 | 14.12-14.48 | 17.71 |
| +z | 30 | > 16.57 (nothing) | 11.21-11.48 | 14.43-14.70 | 15.04 |
| −z | 0 | 16.12-16.56 | | | 20.06 |
| −z | 10 | 16.39-16.81 | 14.71-15.13 | 16.39-16.81 | 19.45 |
| −z | 20 | 16.28-16.64 | 14.12-14.48 | 16.28-16.64 | 17.71 |
| −z | 30 | 15.77-16.04 | 14.16-14.43 | 16.04-16.30 | 15.04 |

- Sideways kicks (perpendicular to the C–Si line) are the easiest: ~11.2-11.8 eV for +z, ~14.1-15.1 eV for −z.
- Predicted jump-or-loss probability per frame of a 3-fold Si (McKinley–Feshbach, 300 K, 3 C neighbours, +z/−z 50/50,
  dose 6.33e5 e/Å² per frame):

| thresholds | straight kicks only | angle-resolved |
|---|---|---|
| raw MACE | 0.256 (σ_C 15.6 b) | 0.337 (21.6 b) |
| MACE + 2.57 eV (pristine calibration, EOFFSET=2.57) | 0.105 (5.8 b) | **0.165** (9.5 b) |
| observed, jump or loss > 1.1 Å | 0.192 (0.162-0.223) | |
| observed, clear jump 1.1-2.9 Å | 0.151 (0.127-0.174) | |

- Raw MACE over-predicts (too soft). With the shift taken from pristine graphene alone and tilted kicks, the prediction
  (0.165) lies inside the observed 68 % range: an independent check of the calibrated thresholds, not a fit.
- Straight kicks alone under-predict (0.105), so tilted (mainly sideways) kicks carry a large part of the cross-section.
- Caveats: one MD run per direction (no thermal seeds), 10 directions per side, interpolated in θ and φ; the constant shift
  is an assumption that DFT should check.

### Convergence check: 200 fs + relaxed end state (Curta array 27025230, `TFS=200 QUENCH=1`)

Same 21 bisections, MD run for 200 fs instead of 120 fs, and the end state relaxed (FIRE) before it is classified, so a
run caught mid-motion is not counted as an event. Files: `curta_out/md_thr_*_T200_q.json`, `ed_angle_si_nb_T200_q*.json`.

- Pristine unchanged (18.31–18.75 eV), so the +2.57 eV shift stays. 13 of 20 Si directions unchanged.
- One large change: +z, θ = 10°, sideways 11.36–11.78 → 13.88–14.30 eV (+2.5 eV; the 120 fs run was caught mid-motion
  and relaxes back). +z θ = 20° sideways +0.7 eV; θ = 30° sideways unchanged (11.21–11.48 eV).
- Six directions drop by 0.36–0.81 eV (+z straight −0.44, +z θ = 10° toward −0.42, +z away θ = 20°/30° −0.72/−0.81,
  −z θ = 20° toward −0.36).

| thresholds | kicks | p predicted, 120 fs | p predicted, 200 fs + relax |
|---|---|---|---|
| MACE raw | straight only | 0.256 | 0.273 |
| MACE raw | angle-resolved | 0.337 | 0.346 |
| MACE + 2.57 eV | straight only | 0.105 | 0.119 |
| **MACE + 2.57 eV** | **angle-resolved** | **0.165** | **0.170** |

The prediction is converged in MD length: 0.170 vs observed 0.192 (0.162–0.223).

### Inverse step: the movie measures the MACE error at the Si site (bayes_offset.py, 2026-12-15)

Published work goes forward (DFT threshold → predicted rate → compare). Here the threshold correction at the Si site is
the unknown and the movie is the measurement: E_d(θ, φ, side) = MACE + δ_Si, same cross-section model as above,
binomial likelihood of the observed jumps (n deflated by the block-bootstrap design effect), dose uncertain by 20 %
(log-normal, marginalised), flat prior on δ_Si. Reference: δ_C = 21.1 − 18.53 = 2.57 eV (sd 0.25 eV assumed).
Files: `bayes_offset.json`, `bayes_offset.png`. σ(δ) checked against ed_angle.py (9.5 b at +2.57 eV, 21.6 b raw).

| MD set | event definition | δ_Si median [68 %] [95 %] (eV) | Δ = δ_Si − δ_C [95 %] | P(Δ < 0) |
|---|---|---|---|---|
| 120 fs | jump or loss > 1.1 Å | 2.04 [1.27, 2.73] [0.45, 3.33] | −0.52 [−2.17, +0.86] | 0.76 |
| 120 fs | clear jump 1.1–2.9 Å | 2.75 [2.08, 3.35] [1.36, 3.87] | +0.18 [−1.28, +1.42] | 0.40 |
| 200 fs + relax | jump or loss > 1.1 Å | 2.13 [1.37, 2.79] [0.55, 3.34] | −0.44 [−2.08, +0.88] | 0.73 |
| 200 fs + relax | clear jump 1.1–2.9 Å | 2.80 [2.16, 3.35] [1.46, 3.82] | +0.23 [−1.18, +1.37] | 0.36 |

- The movie alone puts the correction at the Si site at 2.0–2.8 eV (±0.7 eV, 68 %), the same as the pristine correction
  (2.57 eV). A constant offset is consistent with the data; δ_C = 2.57 eV lies inside every 68 % interval of δ_Si.
- Error budget: the 20 % dose uncertainty (~0.4 eV) and counting of ~46 events (~0.35 eV) contribute about equally. A
  measured beam current would tighten δ_Si by about a third.
- Link to DFT: the CP2K kicks (dft_threshold.py) give the true MACE error at the Si, δ_DFT. Then ε = δ_DFT − δ_Si is the
  extra lowering of E_d by non-knock-on effects (electronic excitation; Chirita et al. PRB 2022 needed a strong one for
  N dopants). Without DFT, assuming δ_true = δ_C: ε < ~2.1 eV (95 %, jump or loss), i.e. a weak bound.

### External check at 60 kV (kv60_check.py, phonon_vz.py; 2026-12-15)
Susi et al. PRL 113, 115501 (2014) measured Si jumps at 60 kV: σ = 0.389 b per Si (95 %: 0.244–0.629; 38 events,
scanning, Si-centred dose). At 60 kV E_max(C) = 11.6 eV, below every threshold, so the rate is set by the out-of-plane
vibration velocity of the C next to Si and is exponentially sensitive to E_d. Velocity spread: MACE finite-difference
Hessian of the 160-atom cells, quantum statistics (zero-point included): T_eff,z = 410 K for the C next to Si
(392 K pristine C; in-plane 675 K) vs 300 K classical in mf.py and 531 K for a Debye model with θ_D = 1287 K.

| thresholds (angle-resolved MACE map, 120 fs) | 60 kV σ per Si (b), T_eff 410 K | 100 kV σ per C (b) |
|---|---|---|
| MACE, no offset | 0.91 (measured 0.39, 0.24–0.63) | 21.6 (movie needs ~11) |
| MACE + 2.04 eV (δ_Si, jump or loss) | 0.0018 | 11.6 |
| MACE + 2.57 eV (pristine offset) | 0.00012 | 9.5 |
| MACE + 2.75 eV (δ_Si, clear jump) | 0.00004 | 8.8 |
| isotropic 14.5 eV (Susi 2014 DFT jump threshold) | 0.0043 | 20.1 |

- No single threshold set fits both voltages in our MF + Gaussian-velocity model: thresholds that give the 60 kV rate
  predict about twice the 100 kV jump rate of our movie; the offset fitted to the movie underpredicts 60 kV by
  10^2–10^4. The 300 K / 531 K vibration models change the 60 kV numbers by up to 10^2 but not this conclusion.
- In the MACE map the 60 kV rate comes from the sideways-tilted +z kick (φ = 90°, E_d ≈ 11.4 eV).
- Why Susi 2014's own theory gives 0.3–0.6 b for a 14.6 eV threshold: their velocity spread is ~3.5× too wide in
  variance. Our mf.py reproduces each paper's published cross-sections from its own threshold when fed that paper's
  velocity model: Susi 2016 (Nat. Commun. 7, 13040; DFT phonon DOS, <v_z^2> = 3.17e5 m^2/s^2 = T_eff 457 K): 100 kV
  12C 0.315 b vs their 0.340, 13C 0.015 vs 0.018. Meyer 2012 (Debye 1287 K, Eq. 10 is the 3D <v^2>, used in
  exp(-v^2/<v^2>) = T_eff 796 K): 100 kV 0.22 b vs ~0.2. Susi 2014 (60 kV 0.494 / 0.022 b) is only approached with
  Meyer's 3D <v^2> taken as the 1D variance (T_eff 1592 K: 0.33 / 0.007 b). So the 2014 theory numbers are inflated;
  the corrected model (Susi 2016, ≈ our MACE phonons: 392 K pristine, 410 K next to Si) is the one to use.
- With the corrected vibrations the measured 0.39 b at 60 kV needs an isotropic jump threshold ≈ 13.0 eV, i.e. Susi's
  DFT value (14.6 eV) is ~1.5 eV too high as well; with the MACE map it needs δ_Si ≈ +0.3 to +0.7 eV (0.29–0.35 b at
  δ = 0.5). Our 100 kV movie gives δ_Si = 2.0 [95 %: 0.45, 3.3] (jump or loss) or 2.75 [1.4, 3.9] (clear jump).
  The two voltages overlap only in the lower tail: a ~1.5 eV (≈ 2σ) tension, not a clear contradiction.
- Side note: E_d = 21.14 eV (pristine) is Susi 2016's fit with their 457 K velocity model. mf.py uses 300 K classical,
  which gives half their 100 kV pristine cross-section for the same E_d. At the Si site (E_d well below E_max at
  100 kV) the vibration model hardly matters: σ_C changes 11.5 → 11.6 b from 300 K to 410 K at δ = 2.04.
- Candidate explanations for the remaining tension: (1) an extra, voltage-dependent lowering of E_d by electronic excitation (ionisation cross-
  section ∝ 1/β², 1.4× larger at 60 kV than at 100 kV); (2) our 100 kV dose is ~2× too high (outside the 20 % prior);
  (3) different event counting (Susi: Si-centred scan dose; ours: 33.5 s frames).

### DFT check of the MACE thresholds (CP2K PBE, dft_threshold.py; Curta array 27027533, final 2026-12-16)
Same 160-atom cell, kick along ±z, 120 fs, 0 K lattice, RKS (spin-restricted), OT. Brackets = last "none" / first event.

| case | DFT E_d (eV) | event at upper edge | MACE-MP-0 (eV) | δ_DFT = DFT − MACE (midpoints) |
|---|---|---|---|---|
| C next to Si, +z (toward Si) | 15.43–15.75 | rearranged | 14.38–14.82 | +1.0 |
| C next to Si, −z | 18.80–19.12 | rearranged (sputter at 20.05) | 16.12–16.56 | +2.6 |
| pristine C, +z | 23.19–23.50 | (not reached at 23.19) | 18.31–18.75 | +4.8 |

- DFT pristine (≥23.2 eV) is ~2 eV above the measured 21.1 eV. Spin restriction is one cause:
  static scan (dft_spin_scan.py; 27029106 RKS, 27029212 UKS), kicked C pulled out rigidly by d:

| d (Å) | ΔE RKS (eV) | ΔE UKS (eV) | UKS − RKS | \|spin\| (μB) |
|---|---|---|---|---|
| 1.5 | 12.21 | 12.27 | +0.05 | 1.2 |
| 2.5 | 16.95 | 16.08 | −0.87 | 2.95 |
| 4.0 | 18.38 | 17.19 | −1.19 | 4.0 |

  UKS SCF not converged at d ≥ 1.5 Å (150 Broyden steps, 15 min cap; 4/5 points before the 1 h limit), so the
  numbers are estimates. Spin correction to the sputter threshold ≈ −1.2 eV → DFT pristine ≈ 22.0–22.3 eV, still
  ~1 eV above experiment (remaining suspects: 0 K lattice, small basis/cell, PBE itself).
- At the Si site (+z, the jump channel) DFT and MACE differ by only ~1 eV, much less than for pristine C (+4.8 eV,
  +3.6 eV after spin). So MACE's error is not a constant offset; it is largest for pristine sputtering.
- Against the movie (δ_Si = 2.0–2.75 eV, inverse step above): DFT's +1.0 eV at the Si would leave ε = δ_DFT − δ_Si
  ≈ −1 to −1.75 eV, i.e. DFT would make the Si site *easier* than the movie says. Given DFT's own +1 eV bias on
  pristine, this is within the systematic error; no evidence for an extra non-knock-on lowering at 100 kV.

### Joint fit of both corrections to the movie (pristine_sputter.py, bayes2d.py; 2026-12-16)
**SUPERSEDED by "Joint fit v2" at the end of this file:** k = 0 measures vacancy survival, not E_d,C (Susi 2016 check).
bayes_offset.py fixed δ_C with the literature 21.1 eV. Here δ_C (pristine) and δ_Si (C next to Si) are both free, fitted
to the movie with one shared dose factor: Si jump rate (as before) + the count of knock-on vacancies in pristine regions.

**Pristine count:** 21,116 pristine-C exposures (C with 3 all-C, 3-fold neighbours, >5 Å from Si, >4 Å from edges, ~440 per
frame). 487 atoms vanish for ≥2 frames, but all in rows or patches that vanish together (finder/registration artifacts);
**isolated single vacancies (3 neighbours still found, nothing else lost within 5 Å): k = 0.** At 21.1 eV our model
gives σ_C = 0.19 b (300 K) / 0.28 b (392 K, MACE phonons), i.e. **25–37 vacancies expected, 0 seen.**
Detection efficiency η of a real vacancy: uniform prior 0.3–1 (marginalised).

| event def. | T_eff (Si/C) | dose prior | δ_Si median [95 %] | δ_C 95 % lower bound → E_d,C | log10 f [95 %] | P(δ_Si < δ_C) |
|---|---|---|---|---|---|---|
| jump or loss | 300/300 K | 20 % | 2.02 [0.41, 3.32] | 3.78 → ≥ 22.3 eV | −0.02 [−0.19, +0.15] | 1.00 |
| jump or loss | 410/392 K | 20 % | 2.03 [0.41, 3.35] | 4.09 → ≥ 22.6 eV | −0.02 [−0.19, +0.15] | 1.00 |
| jump or loss | 410/392 K | free | 1.65 [<−0.9, 4.5] | 4.01 → ≥ 22.5 eV | −0.08 [−0.46, +0.44] | 1.00 |
| clear jump | 410/392 K | 20 % | 2.74 [1.33, 3.90] | 4.09 → ≥ 22.6 eV | −0.02 [−0.19, +0.15] | 1.00 |

(δ_C has only a lower bound: once σ_C ≈ 0 any larger value fits. Plot: bayes2d.png.)

- **A constant MACE offset is rejected by the movie alone** (P(δ_Si < δ_C) ≈ 1, even with the dose left free): the C
  next to Si needs ~2 eV, pristine C needs ≥ 4 eV. The earlier "constant offset is consistent" (bayes_offset.py) only
  held because δ_C was taken from the literature (2.57 eV).
- **DFT lands inside:** DFT δ_Si = +1.0 (+z) / +2.6 (−z), mean 1.8 eV — inside [0.4, 3.3]; DFT δ_C = +4.8 (RKS),
  ≈ +3.6 with the spin estimate — at or above the movie's lower bound (3.8–4.1). Same pattern, independently.
- **Bound on non-knock-on lowering at 100 kV:** ε = δ_DFT − δ_Si ≈ −0.2 eV [95 %: −1.5, +1.4]. Electronic
  excitation lowers the Si-site threshold by < ~1.4 eV (95 %), unlike the strong effect Chirita 2022 needed for N.
- **Caveat, the key assumption:** k = 0 means E_d,C ≥ 22.3 eV *or* knock-on vacancies vanish before the next frame
  (healed by mobile adatoms/contamination: the sample has many Si and edges) *or* η < 0.3. Meyer 2012 / Susi 2016 saw
  vacancies in clean graphene at 100 kV (~0.2 b). So the honest statement is: in this sample, pristine sputtering is
  ≥ 25× suppressed relative to the clean-graphene literature, and DFT (23.2 eV, ~22.1 with spin) is consistent with it.
  The Si-site result (δ_Si, ε) does not depend on this caveat when the dose prior is used.

### Idea 2 feasibility: 3D Si orientation from jump timing (2026-12-16)
At δ = 2 eV, T_eff 410 K: +z side σ = 15.6 b (p = 0.26 per frame), −z side 7.9 b (p = 0.14). Telling the two apart
for one Si needs ~65–75 frames as a 3-fold Si with fixed orientation (expected log-likelihood ratio 3). The movie has
49 frames and ~4.9 3-fold Si per frame that change kind often (98 3f jumps total); the orientation may also flip at a
jump. → Not feasible per Si on this movie; at most a population-level two-rate mixture. Parked.

### Idea 3: planning the next experiment (design.py; 2026-12-16)
**SUPERSEDED by "design.py v2" at the end of this file** (δ_C now from Susi 2016).
Joint posterior of bayes2d.py (jump or loss, T_eff 410/392 K, dose 20 %) pushed through the same forward model at
50–120 kV (velocity grid ±7σ for the thermal tail). Same e/Å² per frame as the movie. Plot: design.png.

**Selectivity (Si jumps vs lattice damage), posterior 5–95 %:**

| kV | Si jump σ per Si (b), median [5, 95 %] | frames per jump | pristine σ_C, 95 % upper (b) | Si jumps per pristine knock-on, per atom (5 % lower bound) |
|---|---|---|---|---|
| 60 | 0.002 [0.00001, 0.17] | ~7×10⁴ | 0 | no pristine damage |
| 70 | 0.72 [0.04, 5.0] | 221 | 0 | no pristine damage |
| 80 | 7.2 [2.1, 18] | 22 | 3×10⁻¹³ | > 10⁹ |
| 90 | 20 [9.8, 37] | 8.5 | 1×10⁻⁶ | > 10⁷ |
| 100 | 35 [22, 53] | 5.0 | 0.006 | > 6000 |
| 110 | 48 [34, 65] | 3.9 | 0.39 | > 117 |
| 120 | 56 [44, 72] | 3.4 | 2.4 | > 22 |

- With ~90 pristine C per 3-fold Si in this field (440 / 4.9 per frame), pristine damage stays well below one vacancy
  per Si jump up to 100 kV (≥ 66 jumps per vacancy, 95 %); at 110 kV it becomes comparable (≥ 1.3) and at 120 kV it can
  dominate (≥ 0.25). **Best window for moving Si without damaging the lattice: 90–100 kV** (5–9 frames per jump).
  Below 80 kV the jumps become rare quickly (22 → 221 → 7×10⁴ frames per jump at 80/70/60 kV).
- Not included: damage at the Si site itself (Si loss, sputtering of the neighbouring C). The MACE map lumps it into
  "jump or loss", so this table is about the lattice away from the dopant.

**Which new movie narrows the error bars most** (preposterior, 400 simulated movies per point; same numbers of 3-fold
Si-frames and pristine C-frames as now; now: sd δ_Si = 0.75 eV, 5 % bound δ_C = 4.30 eV):

| new movie | best kV for δ_Si → expected sd (eV) | 100 kV | δ_C: 5 % bound at 110 / 120 kV |
|---|---|---|---|
| repeat (49 frames) | 80 kV → 0.42 | 0.53 | 5.55 / 5.81 |
| 4× frames | 80 kV → 0.30 | 0.48 | 5.83 / 5.85 |
| repeat, beam current measured to 5 % | 80–90 kV → 0.37–0.38 | 0.42 | 5.58 / 5.97 |

- **For the Si-site correction: record at 80 kV**, not 100 kV. There the jump rate is steep in E_d (one eV changes the
  rate several-fold), and there are still enough jumps (one per ~22 frames). A second voltage also breaks the
  degeneracy between threshold and dose, which is why measuring the beam current helps less at 80 kV than at 100 kV.
- **For pristine C: a short 110–120 kV movie.** It lifts the lower bound on δ_C by ~1.3–1.5 eV (E_d,C ≳ 24 eV), or,
  if vacancies appear, turns it into a measurement. It is also the cleanest test of the healing caveat: the posterior
  predicts up to 2.4 b at 120 kV, so seeing no vacancies at 120 kV would point to healing, not a high threshold.
- **The 60 kV tension.** The model gives 0.002 b per Si at 60 kV, while Susi 2014 measured 0.39 b. A 70 kV movie
  (model 0.04–5 b, 90 %) would test this directly and in the same sample.
- This extends Tripathi 2018 (voltage choice for Si manipulation) with posterior bands from a learned force field
  corrected by the movie, and turns it into a concrete recipe for an automated microscope: 80 kV to pin δ_Si,
  90–100 kV to move Si without damage, and a short 120 kV check for pristine C. All of this assumes the forward model
  (MF + Gaussian vibrations, MACE angular map + constant shift) holds across voltages; the 60 kV tension says to check
  this first.

## Check of the "0 pristine vacancies" result against Susi 2016 raw data (2026-12-16)
Data: Susi et al., Nat. Commun. 7, 13040 (2016), figshare collection 10.6084/m9.figshare.c.3311946, set "12C graphene,
100 kV" (78 MAADF series, 598 frames, 512×512 float TIFF without metadata; ~3 s per frame, from file time stamps;
each series stops after the first knock-on vacancy). Stored in `external/susi2016/12C_100kV/` (not in git; licence not
stated on figshare, so we cite it and do not redistribute it).
- What a knock-on vacancy looks like there: in most series it grows within 1–2 frames into a dark multi-atom hole.
  Largest dark blob (smoothed image < reference median − 4 sd, reference = 3rd-last frame): > 2000 px (0.8 % of the
  frame) in 36 % of the series in the 2nd-last frame and in 60 % in the last frame; median 20 954 px (8 %) in the last.
  Many vacancies grow under the beam. (Corrected below: Susi et al. also show vacancies refilled within one 2.2 s
  frame, so growth is not the only outcome.)
- `hole_check.py`: every pristine atom that `pristine_sputter.py` sees lost in t+1 and t+2 (487 atoms, 140 clusters
  that the isolation filter had rejected) was checked in the image. Normalised intensity at the lost position
  (0 = vacuum, 1 = median atom) is 0.31–1.03 (median 0.70); 0 clusters are dark in both frames; crops
  (`hole_check.png`) show in- Consequence (revised after the Susi 2016 model check below): our movie has neither single vacancies nor holes in
  pristine regions, but Susi's measured cross-section predicts ~44, so k = 0 means vacancies are refilled or
  invisible, not that pristine C is hard to knock out.the δ_C bound would tighten slightly (not refit).

## Susi 2016 reproduced, and our thresholds tested on it (`susi2016_check.py`, 2026-12-16)
Data: per-series doses to the first displacement from their Supplementary Data 2 (Mathematica notebook; extracted to
`susi2016_doses.json`; N per set = their Supplementary Table 1). The raw TIFFs carry no dose metadata, so doses could not
be recomputed from the frames themselves. Area per atom 0.0255 nm² as in their notebook; exact exponential-waiting CIs.
- **Measured cross-sections reproduced** (ours vs paper, mb): 12C 85/90/95/100 kV 1.16/10.9/55.5/330 vs
  1.2/10.9/56.6/328; 13C 90/95/100 kV 1.92/2.0/12.9 vs 2.0/2.1/13.3 (≤ 4 %; they fitted binned Poisson counts).
- **Their theory reproduced** with our mf.py and their <v_z²> (3.17e5 / 2.86e5 m²/s², T_eff 457 K) at 21.14 eV: 100 kV
  325 vs 340 mb (12C), 14.1 vs 18.3 (13C); the low-voltage tail is lower in ours (95 kV 50 vs 59, 85 kV 0.08 vs 0.2):
  small differences in the E_max(v) formula matter there.
- **Fitted threshold** (maximum likelihood, 7 sets): their v² 20.97 [20.93, 21.01] eV; with a constant non-knock-on
  background σ_bg 21.16 [21.10, 21.22] eV, matching their 21.14 (their variance-weighted fit is dominated by the large
  cross-sections). With our MACE phonons (T_eff 392 K): 20.75 alone, **20.95 [20.90, 21.01] eV with background**.
- **A non-knock-on floor is needed:** σ_bg = 1.4–1.5 [1.1, 1.9] mb, likelihood gain 92–119 for one parameter.
  12C 85 kV and 13C 90 kV are 7× and 60–100× above pure knock-on (13C 90 and 95 kV have the same σ ≈ 2 mb). So about
  1–2 mb of pristine-C loss per atom is not knock-on (e.g. beam-induced chemical etching).
- **Our thresholds on these data** (obs/pred at 12C 100 kV, their v² / MACE v²): MACE-MP-0 18.53 eV 0.10 / 0.11 (10×
  too much damage); CP2K PBE RKS 23.35 eV 86 / 185; PBE + spin correction 22.15 eV 5.7 / 8.6; Susi's GPAW PBE 21.88 eV
  3.4 / 4.8. So DFT overestimates E_d,C by ~1.0–1.2 eV after the spin correction (Susi: all functionals < 1 eV high).
- **δ_C from Susi's data: 20.95 − 18.53 = +2.4 eV** (MACE v², with background; ±0.05 statistical, ~±0.2 from the
  velocity model). Our movie gives δ_Si = +2.0 [0.4, 3.35]. **A common MACE offset of ~+2 eV for both sites is
  consistent**; the earlier "δ_Si < δ_C, constant offset rejected" came only from the pristine k = 0.
- **Our movie vs Susi:** their 12C 100 kV σ (natural C ≈ 12C) predicts 44 [34, 56] pristine knock-ons in our 21 116
  pristine C-frames at 6.33e5 e/Å² per frame; we see 0 (`pristine_sputter.py`) and no holes (`hole_check.py`). So σ_eff
  < 22 mb (95 %): < 9 % of knock-on vacancies survive two 33.5 s frames. Susi's Fig. 1 shows a vacancy refilled within
  one 2.2 s frame and they attribute their low 100 kV HRTEM point to refilling; with long frames and a contaminated,
  Si-doped sample, refilling by surface C adatoms is the likely cause. The alternative, a dose overestimated by > 11×,
  would also shift δ_Si. **Consequence:** the pristine k = 0 bound (δ_C ≥ 4.1) in bayes2d.py / design.py measures
  vacancy survival, not E_d,C; it should be replaced by the Susi-derived δ_C ≈ +2.4 (done: "Joint fit v2" below).

## Joint fit v2: δ_C from Susi 2016, pristine count as a visibility bound (bayes2d.py v2, design.py v2; 2026-12-16)
**What changed.** δ_C is no longer fitted to our movie's k = 0. It comes from Susi's dose data (7 sets, 344 events),
fitted inside bayes2d.py with the same MACE threshold map + δ_C, the same velocity model as for our movie (13C v² scaled
by Susi's 2.86/3.17) and a free non-knock-on background (0–5 mb, marginalised). The likelihood is then smoothed with
a Gaussian of sd 0.2 eV for the velocity-model systematic. Our pristine k = 0 now enters as Poisson with mean
ε·n_C·σ_C·D·f, where ε = visible fraction of knock-on vacancies (detection × survival over two frames), prior uniform
on [0, 1]. ε replaces the old η.

| event def. | T_eff (Si/C) | dose prior | δ_Si median [95 %] | δ_C median [95 %] | δ_Si − δ_C median [95 %] | P(δ_Si < δ_C) | ε visible, 95 % upper |
|---|---|---|---|---|---|---|---|
| jump or loss | 300/300 K | 20 % | 1.94 [0.31, 3.26] | 2.15 [1.75, 2.56] | −0.24 [−1.92, +1.15] | 0.60 | 6.3 % |
| jump or loss | 410/392 K | 20 % | 1.95 [0.31, 3.29] | 2.45 [2.05, 2.86] | −0.53 [−2.22, +0.87] | 0.74 | 7.7 % |
| jump or loss | 410/392 K | free | 0.80 [−0.97, 4.28] | 2.45 [2.05, 2.86] | −1.68 [−3.54, +1.84] | 0.78 | 12.8 % |
| clear jump | 410/392 K | 20 % | 2.67 [1.24, 3.85] | 2.45 [2.05, 2.86] | +0.19 [−1.30, +1.44] | 0.37 | 7.7 % |

(δ_Si lower edge −0.97 = grid edge. log10 f = −0.03 [−0.20, +0.14] with the dose prior. Plot: bayes2d.png.)

- **A constant MACE offset is now consistent** (δ_Si − δ_C contains 0 in every run). MACE-MP-0 underestimates both
  thresholds by about the same amount: **≈ +2.0 to +2.5 eV**, i.e. E_d,C = 18.53 + 2.45 = 20.98 eV for pristine C.
  The old "P(δ_Si < δ_C) = 1" came from reading k = 0 as a threshold, which the Susi check ruled out.
- **DFT:** δ_C(DFT) = +4.8 (RKS) / ≈ +3.6 (spin estimate) lies 1.2–2.4 eV above the Susi-anchored 2.45 [2.05, 2.86];
  δ_Si(DFT) = +1.8 lies inside [0.3, 3.3]. Our CP2K PBE pristine threshold is too high; the Si-site one is not
  rejected. (Same for Susi's own GPAW PBE 21.88 eV: 0.9 eV above their fitted 21.1 with their v².)
- **Pristine vacancies in our movie:** at most 7.7 % (95 %, dose prior) of knock-on vacancies are visible two frames
  later. Refilling by surface C adatoms (contaminated, Si-rich sample; 33.5 s frames) is the likely reason.
- The Si-site result barely moves from v1 (2.03 → 1.95 median): it is fixed by the Si jump rate and the dose prior.

### design.py v2
Same forward model, prior = joint posterior v2 (jump or loss, 410/392 K, dose 20 %). A new movie's pristine count
carries no δ_C information (visibility ε), so the preposterior only tracks sd(δ_Si) (now 0.76 eV; sd(δ_C) is 0.21 eV
from Susi). Plot: design.png.

| kV | frames per Si jump | pristine σ_C median [5, 95 %] (b) | Si jumps per pristine knock-on, median [5 %] |
|---|---|---|---|
| 70 | 221 | ~0 | 7e8 [6e7] |
| 80 | 22 | 1e-7 [2e-8, 9e-7] | 6e7 [7e6] |
| 90 | 8.5 | 0.002 [0.0008, 0.007] | 9e3 [3e3] |
| 100 | 5.0 | 0.31 [0.19, 0.56] | 113 [56] |
| 110 | 3.9 | 2.6 [2.1, 3.3] | 19 [13] |
| 120 | 3.4 | 5.6 [5.1, 6.4] | 10 [8] |

Expected sd(δ_Si) after a new movie (now 0.76 eV): repeat movie 0.42 at 80 kV; 4× frames 0.30 at 80 kV (0.31 at 70 kV);
repeat with the beam current measured to 5 %: 0.37 at 80–90 kV. 100 kV (this movie's voltage) gives 0.53.
**Recommendation unchanged:** 80 kV, more frames, beam current measured; pristine damage is negligible below 90 kV
(> 10³ Si jumps per pristine knock-on). δ_C needs no new experiment; Susi's data already pin it to ±0.2 eV.


## Coordination-dependent Si: 2-, 3-, 4-fold (coord_study.py, multipeak.py, vff.py; 2026-12-16)
**Models (MACE-MP-0, each relaxed from a flat start and from Si lifted +0.7 Å):**

| Si | Si-C 3D (Å) | C-Si-C | Si height | projected Si-C |
|---|---|---|---|---|
| 2-fold (Si_edge2, hole edge) | 1.81 / 1.86 | 90.7° | flat from both starts | 1.83 |
| 3-fold (Si_sub3) | 1.80 | 99.5° | ±0.85 Å from both starts | 1.59 |
| 4-fold (Si_DV4, divacancy) | 1.90 | 87/93/180° | flat from both starts | 1.90 |

MACE energy vs Si height (Si z held, far sheet z held, rest relaxed; E(h) − E(0), eV; h = 0, 0.4, 0.8, 1.2 Å):
4-fold 0, +0.03, +0.14, +0.41; 2-fold 0, +0.02, +0.10, +0.23; 3-fold 0, −0.55, −0.76, −0.94.
So 2- and 4-fold Si are flat minima, 3-fold Si buckles (soft: only 0.03 eV at 0.4 Å for 4-fold).
**GFN2-xTB check** (relaxed from the +0.7 Å start, coord_gfn2.json): 4-fold flat (h_nb 0.003 Å, Si-C 1.92), 2-fold flat
(0.035 Å, 1.83/1.96), 3-fold buckled (0.73 Å, Si-C 1.79, C-Si-C 104°). Same picture as MACE from an independent method.

**Images: per-instance joint multi-peak fit** (multipeak.py). Si and all C within 2 Å get free positions and are fitted
together on the raw frame (Gaussian peaks, shared widths, free amplitudes, background, disc 3 Å). This removes the
centroid bias. Synthetic test (MACE structures rendered with the Airy⊗Gauss probe, data-like amplitudes Si 0.25, C 0.06,
noise 0.053, finder-like start with 0.05 Å bias): recovered mean projected Si-C 1.573 / 1.884 / 1.817 for 3- / 4- / 2-fold
(truth 1.582 / 1.902 / 1.832), per-instance sd 0.07-0.10 Å.

| finder CN | n (fit keeps the CN) | data median projected Si-C [68 % block bootstrap] | flat/buckled MACE, same fit on synthetic |
|---|---|---|---|
| 3 | 205 of 264 | 1.586 [1.571, 1.591] | 1.573 |
| 2 | 140 of 189 | 1.646 [1.615, 1.667] | 1.817 |
| 4 | 27 of 73 | 1.543 [1.43, 1.58] | 1.884 |

- The 3-fold value agrees with the template fit (1.62 ± 0.05) and with MACE: calibration check passed.
- **No planar SiC4 in the data.** For 4-fold, no instance has all four fitted Si-C in 1.75-2.10 Å. The evidence is the
  distance, not the lost neighbours: on synthetic flat SiC4 the fit also returns fewer C in 48 % of cases (cn_confusion.py),
  but the mean Si-C stays 1.90 Å whatever CN it returns, while the data's finder-4 Si give 1.54 (fit CN 4) / 1.52 Å
  (fit CN 3). The finder's 4-fold class is mostly not SiC4 (likely 3-fold Si next to an extra atom or contamination).
  Planar SiC4 is reported in the literature for other samples (verify refs before citing).
- **Edge Si projects 0.17 Å shorter than the one MACE edge model.** A buckled edge Si (h ≈ 0.8 Å) or other edge shapes would
  do this; one edge model cannot tell.
- Caveat: real per-instance scatter is larger than in the synthetic test (the shortest fitted Si-C of an instance is often
  1.1-1.4 Å, unphysical: a C peak slides under the Si). Only medians are used.

**Force field: coordination-dependent Si term.**
- Old VFF (one Si angle term): 4-fold Si buckles to 0.46 Å, 2-fold to 0.92 Å; MACE keeps both flat.
- An angle-only fix fails (negative result, coord_vff_angle.json): fitted to MACE forces on rattled DV4/edge2 the 4-fold
  angle stiffness goes to 0 and the buckling stays. Small rattles do not probe the buckling mode; the drive is the long
  Si-C bond compressed in the plane.
- Fix: planarity term ½ k (z_Si − mean z_ref)² for 2-fold (ref = first + second shell) and 4-fold Si (ref = first shell),
  plus angle terms at the MACE angles (4-fold: cis pairs only). k fitted to the MACE height scans:
  **k_Si4 = 3.94, k_Si2 = 2.47 eV/Å²** (params_mace.json "coord_vff").
  - 4-fold scan: VFF 0, +0.03, +0.15, +0.41 vs MACE 0, +0.03, +0.14, +0.41 eV.
  - Relaxed: 4-fold flat, Si-C 1.91 (MACE 1.90); 2-fold flat, Si-C 1.89/1.90 (MACE 1.81/1.86); 3-fold unchanged.
  - Left: the 2-fold scan still dips (−0.08 / −0.13 eV at 0.4 / 0.8 Å, MACE +0.02 / +0.10). 2-coordinated edge C have no
    out-of-plane term, so the edge itself bends; the free relaxation still ends flat. The term is z-based (sheet in xy):
    fine for relaxations and small-amplitude MD, not for rotated sheets.
- The 3-fold buckling energy stays too large in the VFF (−1.55 vs −0.94 eV at 1.2 Å), as before (section 6).

## Fine-tuned MACE and xTB vs DFT (Curta 27031393 train, 27031618/9 validation, 27031515 xTB; 2026-12-16)
Fine-tune: MACE-MP-0 medium on ~370 CP2K PBE frames from knock-on trajectories (Si-site −z, pristine +z, Langevin);
the Si-site **+z** trajectories are held out. Final validation RMSE 1.6 meV/atom, 71 meV/Å.

Thresholds (straight kicks, eV):

| case | MACE-MP-0 | fine-tuned | DFT (PBE) |
|---|---|---|---|
| pristine +z | 18.31-18.75 | 23.5-24 | 23.19-23.50 |
| C next to Si, +z (held out) | 14.38-14.82 | 14.5-15 | 15.43-15.75 |
| C next to Si, −z | 16.12-16.56 | 18.5-19 | 18.80-19.12 |

Frame errors vs DFT (xtb_frames.py; dE rms = energy along the trajectory relative to its first frame, eV;
F act = force RMSE on atoms with |F_DFT| > 1 eV/Å):

| method | pristine kick dE / F act | Si-site +z dE / F act | Si-site −z dE / F act | Langevin F |
|---|---|---|---|---|
| MACE-MP-0 | 2.66 / 0.53 | 1.34 / 0.61 | 2.09 / 0.57 | 0.45 |
| fine-tuned | 0.08 / 0.09 | 0.46 / 0.45 (held out) | 0.43 / 0.09 | 0.06 |
| GFN2 (T_el 500 K) | 0.72 / 0.26 | 0.62 / 0.73 | 0.85 / 1.22 | 0.20 |
| GFN2 (T_el 3000 K) | 0.43 / 0.31 | 0.45 / 0.73 | 1.07 / 1.24 | 0.21 |
| GFN1 | 1.10 / 0.23 | 0.56 / 0.49 | 0.82 / 0.57 | 0.18 |

- The fine-tune fixes what it was trained on (pristine and Si-site −z now within ~0.5 eV of DFT) but does **not** transfer
  to the held-out Si-site +z kick (threshold 14.5-15 vs DFT 15.4-15.8; force error on active atoms 0.45 eV/Å vs 0.09 in
  training-type trajectories). ~370 frames from three trajectory types are not enough to generalise across kick directions;
  the DFT thresholds themselves stay the reference. (The frame table mixes training and validation frames for the trained
  groups; only the +z group is a clean test.)
- xTB is better than MACE-MP-0 on energies along kicks but worse on forces near Si (GFN2 F act 0.7-1.2 eV/Å).
  Smearing (T_el 3000 K) helps the pristine energy profile, not the Si site. xTB Si-site kick thresholds (27031515_24-31): +z no event at 14.5 eV, rearranged at 15.5 and 16.5 (17.5 timed out at 2 h), so 14.5-15.5, the same as DFT 15.4-15.8; −z no event at 17.5 and 18.5, sputter at 19.5 (rerun 27031932, 2.2 h) and 20.5 eV, so 18.5-19.5, the same as DFT 18.8-19.1.

## Robustness checks after an external critique (bayes2d.py, cn_confusion.py, relabel_jumps.py; 2026-12-16)
**1. Dose vs Si-site correction** (bayes2d.py "dose_ridge", plot bayes_dose.png; T_eff 410/392 K). δ_Si given a fixed
movie dose factor f (true / nominal 6.33e5 e/Å² per frame):

| f | 0.50 | 0.67 | 0.78 | 0.90 | 1.05 | 1.22 | 1.42 | 1.65 |
|---|---|---|---|---|---|---|---|---|
| δ_Si, jump or loss (eV) | −0.13 | 0.86 | 1.34 | 1.79 | 2.22 | 2.61 | 2.98 | 3.32 |
| δ_Si, clear jump (eV) | 0.76 | 1.71 | 2.13 | 2.53 | 2.91 | 3.25 | 3.58 | 3.89 |

- About **2.3 eV per factor 2 in dose** near f = 1. δ_Si = 0 needs the true dose at ~0.5× nominal (jump or loss) or
  ~0.4× (clear jump). With the dose left free, δ_Si = 0.80 [95 %: < −0.97 (grid edge), 4.28] eV: the movie alone does
  not exclude a zero correction. **The quoted δ_Si = 1.95 [0.31, 3.29] eV rests on the 20 % dose prior** (beam current
  20 pA and 33.5 s/frame from Valleti 2021, not measured by us). DFT (δ_Si ≈ 1.0 / 2.6 for +z / −z) corresponds to
  f ≈ 0.7-1.2, i.e. consistent with the nominal dose. (The dose-free posterior of f peaks near 0.5, but that comes from the pristine k = 0 term, which
  favours low dose, and the δ_Si grid edge at −1 eV; it is not a dose measurement.)
- Wording for the summary: the movie gives an **effective 100 kV threshold** for the C next to Si (MACE 14.6 + δ_Si),
  conditional on the nominal dose; it is not validated at 60 kV (section "External check at 60 kV": no single threshold
  set fits both voltages in our model).

**2. Coordination labels: confusion matrix** (cn_confusion.py; 200 synthetic renderings per class, data-like amplitudes and
noise, finder-like starts; fitted CN = C within 2.15 Å after the multi-peak fit):

| true structure | fitted CN 1 / 2 / 3 / 4 | mean projected Si-C (Å) |
|---|---|---|
| 3-fold Si_sub3 | 0 / 0 / 200 / 0 | 1.57 |
| flat 4-fold Si_DV4 | 2 / 14 / 81 / 103 | 1.90 (fit CN 4), 1.90 (fit CN 3) |
| 2-fold edge Si_edge2 | 12 / 188 / 0 / 0 | 1.82 |
| 3-fold, one C missing from the start list | 1 / 199 / 0 / 0 | - |

- 3-fold is labelled reliably. Flat 4-fold loses a C in half the cases, but keeps its distance (see coordination section:
  data finder-4 Si give 1.52-1.54 Å, so the "no planar SiC4" conclusion holds on distance).
- **The fit cannot recover a C the finder lost**: a 3-fold Si with a missing C looks 2-fold. Test: add a candidate C at
  the empty third site (1.6 Å, opposite the two bonds), refit, Δχ² in noise units. Synthetic true edge: median −12,
  95th percentile 0.3 (threshold); 3-fold with a lost C: median +21.5, 100 % above threshold.
- **Data, finder-2 ("edge") Si:** 161 testable of 189; Δχ² median 3.0; **60 % above threshold** (58 % after correcting
  for the 5 % false-alarm rate). The data distribution is broad (24 of 161 above +40, beyond the lost-C synthetic range),
  so the third site holds extra intensity, a lost C or another atom/contamination, in about half of the "edge" Si. This
  also explains why "edge" Si project short (1.65 Å vs 1.82 for the flat edge model).

**3. Jump statistics with fit-based labels** (relabel_jumps.py; same events as dynamics.py; only Si that have a fit):

| labels | 3-fold n | 3-fold p clear jump [68 %] | 3-fold p jump or loss | edge p clear jump |
|---|---|---|---|---|
| finder (as used, all Si; dynamics.json) | 239 | 0.151 | 0.192 | - |
| finder (Si with a fit) | 181 | 0.133 [0.107, 0.156] | 0.171 | 0.241 |
| fitted CN | 226 | 0.137 [0.117, 0.156] | 0.195 | 0.254 |
| fitted CN + lost-C Si as 3-fold | 298 | 0.144 [0.128, 0.160] | 0.225 | 0.308 |

- **The clear-jump rate of 3-fold Si does not depend on the labels** (0.133-0.151). "Jump or loss" rises to 0.225 when
  lost-C Si are counted as 3-fold (≈ −0.6 eV on δ_Si, inside its 95 % interval). The Bayes inputs stand; the clear-jump
  definition is the label-robust one.
- The remaining "edge" Si (no extra intensity at the third site) are the most mobile class (clear jump 0.31 per frame).

## Threshold ladder, strain-field test, held-out dynamics (ladder.py, strain_buckle.py, dynamics_heldout.py; 2026-12-16)

**Threshold ladder (`ladder.png`).** All thresholds on one axis: pristine C (+z), C next to 3-fold Si (+z, −z); MACE-MP-0,
fine-tuned MACE, GFN2-xTB, DFT (PBE, spin-restricted), and experiment (pristine: Susi 2016 data refitted, 20.95 eV;
Si site: MACE + δ_Si from this movie, 1.95 [0.31, 3.29] eV, 20 % dose prior). Message: MACE-MP-0 is ~2.5 eV too soft at
pristine C; DFT and the fine-tune are ~2.3 eV too stiff there (PBE, no spin, static lattice); at the Si site DFT, the
fine-tune and xTB all lie inside the movie's band, and MACE-MP-0 sits at its lower edge.

**A7, strain field as a buckling probe: dropped.** Planar (Si held at h = 0) vs buckled (free, h ≈ 0.85 Å) Si_sub3.
- MACE, as relaxed: the buckled Si pulls all shells in: first shell −0.096 Å (projected), 2nd −0.048, 3rd −0.053,
  4th-6th −0.03 Å.
- But the first-shell projected Si-C is what we measure, and a planar Si with a shorter Si-C gives the same first shell.
  VFF with r0_SiC tuned so that planar and buckled both give the measured 1.59 (or 1.62) Å: the outer shells then differ
  by −0.035 (−0.044) Å at 2.63 Å, −0.041 (−0.051) Å at 3.81 Å, −0.03 Å at 4.3 Å.
- That is the size of the scale-calibration error (±0.7 % = ±0.018 Å at 2.6 Å, ±0.027 Å at 3.8 Å) and needs a shell
  average over many Si-frames at σ ≈ 0.08 Å, plus a calibration known better than 0.5 %. The probe would rest on the
  calibration, not on physics. Not pursued; the projected first-shell distance stays the buckling evidence.

**A4, held-out dynamics.** Class rates (finder labels, same events as si_refine.py) estimated on frame pairs 0-23,
predicted for frame pairs 24-48 (block bootstrap of the training half + binomial spread of the test half, 90 % band).

| class | quantity | train p | test n | observed | predicted [90 %] |
|---|---|---|---|---|---|
| 3f | jump | 0.146 | 95 | 15 | 13.9 [7, 22] |
| 3f | lost | 0.049 | 95 | 3 | 4.6 [1, 10] |
| 3f | → edge / → 4f+ | 0.204 / 0.124 | 92 | 22 / 6 | 18.8 / 11.4 |
| edge | jump | 0.184 | 157 | **47** | 28.8 [19, 39] |
| edge | lost | 0.197 | 157 | **14** | 31.0 [22, 41] |
| edge | → 3f / → 4f+ | 0.229 / 0.076 | 143 | 35 / 6 | 32.7 / 10.9 |
| 4f+ | jump / lost | 0.167 / 0.056 | 21 | 5 / 2 | 3.5 / 1.2 |
| 4f+ | → 3f / → edge | 0.471 / 0.235 | 19 | 9 / 8 | 8.9 / 4.5 |

- 10 of 12 inside the band. **The 3-fold rates, the ones the force field is fitted to, transfer from the first to the
  second half** (jump 15 vs 13.9; jump or loss 18 vs 18.5).
- The two misses are one effect: edge Si "jump or loss" is stable (61 observed vs 59.8 predicted, p 0.389 vs 0.381),
  but in the second half more edge events end at a Si within 2.9 Å (jump) and fewer leave no Si nearby (loss). Possibly a
  change in the surroundings (more Si near edges late in the movie, so a lost Si is more often matched to a neighbour),
  not a change in the per-atom rate (not tested). Edge Si are not used in the fit.
- **The structure is not stationary**: the edge fraction of Si rises from 0.41 (frames 0-9) to 0.56 (frames 40-49),
  3-fold falls from 0.40 to 0.28 (the beam opens holes, and Si ends up at their edges). Rates per class are stable;
  populations are not, so a prediction of the late movie needs the class transitions, not one mean rate.

## Markov forecast of the Si class mix (markov_forecast.py; 2026-12-16) — null result
Per-frame transition matrix between Si classes (3f, 3f next to an open site, edge, 4f+), fitted on frame pairs 0-23
(Si that stay or jump; dynamics_events.json from dynamics_heldout.py), applied from the mix of frames 20-24 to forecast
frames 25-49. Weighted RMSE of the class fractions: Markov 0.19, persistence (mix of frame 24 kept) 0.14, training mean
0.13. The chain mixes within ~1 frame (about 40 % of Si change class between frames, mostly labelling noise at the
2.0 Å neighbour cut) and relaxes to 3f 0.43 / edge 0.33, while the movie drifts slowly to 3f 0.28 / edge 0.56.
So the class drift is not a first-order Markov process of the Si labels; it follows the slow growth of holes, which this
model does not contain. Not used further; the held-out rate test (per class) stands.

## Model dependence of the rate prediction (Curta 27031931, fine-tuned MACE angle map; 2026-12-16)
Same 20-direction kick map (θ = 0, 10, 20, 30°; φ = 0, 90, 180°; both beam sides; 120 fs) with the MACE model
fine-tuned on DFT (curta_out/md_thr_ft_si_nb_*.json), pushed through ed_angle.py like the MACE map. Predicted
p(jump or loss) per frame per 3-fold Si; observed 0.192 (68 %: 0.162-0.223).

| thresholds | calibration | predicted p |
|---|---|---|
| MACE-MP-0 | none | 0.337 |
| MACE-MP-0 | + 2.57 eV (pristine 21.1) | 0.165 |
| MACE-MP-0 | + 2.42 eV (pristine 20.95, Susi refit) | 0.174 |
| MACE-MP-0 | × 1.131 (20.95 / 18.53) | 0.209 |
| **MACE fine-tuned on DFT** | **none** | **0.226** |
| MACE fine-tuned on DFT | − 2.8 eV (pristine 20.95) | 0.438 |
| MACE fine-tuned on DFT | × 0.882 (20.95 / 23.75) | 0.367 |

- The uniform pristine calibration works for MACE-MP-0 only. Applied to the fine-tuned (DFT-quality) model it
  overpredicts the rate 2×, because that model's pristine error (+2.8 eV) does not carry over to the Si site.
- The fine-tuned model **without any calibration** predicts 0.226, at the upper edge of the observed range: a
  DFT-quality potential gets the Si jump rate within ~20 % with no parameter fitted to the movie.
- So the claim "pristine-calibrated MACE predicts the rate, an independent check" is weakened to "MACE-consistent".
  The model-robust statement is: MACE (calibrated) and the fine-tuned model (raw) give 0.165-0.226 vs 0.192 observed.
  The pristine thresholds of DFT and the fine-tune (2.3-2.8 eV too high) are a pristine-specific error.

## 60 kV: can a wider velocity spread remove the tension? (2026-12-16) — no
The energy transfer depends on the atom's velocity along the recoil direction, and in-plane vibrations are hotter
(675 K) than out-of-plane (410 K). Upper bound: the whole velocity model at 675 K. With the movie's δ_Si = 2.04 eV the
60 kV σ rises from 0.0018 to 0.021 b per Si, still 18× below the measured 0.39 b; 476 K (30° tilt mix) gives 0.004 b.
The 60 kV value is met at δ ≈ +0.5 eV (0.29-0.38 b), which needs 18.9 b per C at 100 kV, i.e. the movie's dose would
be ≈ 0.6× nominal (≈ 12 pA instead of 20 pA). Remaining explanations: a lower true dose, or electronic excitation.

## Literature cross-checks for the 60 kV tension (2026-12-16; deep-research report, key numbers checked in the source)
- **Tripathi et al., Nano Lett. 18, 5319 (2018), doi:10.1021/acs.nanolett.8b02406 (arXiv:1712.08755), checked:** fitting
  their 55/60 kV Si dose-per-event data with DFPT phonons (Bose-Einstein, 300 K; pristine C <v_z^2> ≈ 3.2e5 m^2/s^2)
  gives **13.04 eV for the Si-C exchange** (DFT 14.8 eV) and 14.44 eV for knock-on (DFT 16.9 eV). Our independent
  reanalysis of the Susi 2014 60 kV cross-section with MACE phonons needs an isotropic threshold ≈ 13.0 eV (section
  "External check at 60 kV"). So low-voltage data sit ~1.8 eV below DFT in both analyses, while our 100 kV movie
  (16.4-17.1 eV; raw DFT and fine-tuned MACE thresholds inside the movie band) does not.
- **Chirita et al., PRB 105, 235419 (2022), doi:10.1103/PhysRevB.105.235419 (arXiv:2111.14498), abstract checked:**
  a full 3D vibration model reproduces pristine graphene with the out-of-plane approximation, but cannot explain the
  measured rates at impurity sites; the authors point to stronger inelastic effects at defects than in pristine graphene.
- Wider velocity spread does not close the gap (section above: 675 K upper bound still 18× short).
- Reading: the 60 kV / 100 kV difference is the known low-voltage excess at dopant sites, most likely an inelastic
  (electronic-excitation) channel that matters where the elastic route is tail-limited (60 kV) and is negligible
  where it is not (100 kV). Not modelled here; dft_excite_scan.py gives a static bound (Curta 27032017).

## Electronic excitation, static bound (dft_excite_scan.py, excite_plot.py; Curta 27032017; 2026-12-16)
CP2K PBE (same settings as the DFT kicks, spin-restricted, Fermi-Dirac smearing), kicked C pulled out rigidly along +z
(rest frozen); energy at d = 6 Å above the start, i.e. a static escape energy (not a kick threshold):

| electronic state | pristine C (eV) | C next to 3-fold Si (eV) |
|---|---|---|
| ground state, T_el 500 K | 18.47 | 14.29 |
| 2 electrons removed (holes spread over the 160-atom cell) | 17.85 (−0.63) | 13.91 (−0.38) |
| hot electrons, T_el 5000 K | 15.92 (−2.56) | 12.45 (−1.84) |
| hot electrons, T_el 10 000 K | 13.08 (−5.40) | 10.24 (−4.05) |

- Delocalised holes change little (≈ −0.2 to −0.3 eV per hole): in a metal a single hole spreads out and does not weaken
  one bond. A hot electron gas lowers the escape energy by 2-5 eV (free energy at fixed T_el; partly electronic entropy
  of the dangling-bond states). Both excited states are held for the whole path, whereas in graphene they relax within
  femtoseconds, so these are bounds on the size of the effect, not a predicted lowering.
- The 60 kV excess (≈ 1.5-1.8 eV at the Si site, previous section) lies between the two limits: a transient, partly
  localised excitation at the Si site of this size is plausible, a delocalised hole is not enough. Quantifying it needs
  constrained or time-dependent DFT (Ehrenfest), out of scope here. Figure: excite_scan.png.

## Localised excitation, linear-response TDDFT (dft_tddft_flake.py, tddft_plot.py; Curta 27037233; 2026-12-17)
CP2K TDDFPT, 20 lowest singlets, on H-terminated 52-atom flakes (C51SiH18 / C52H18), with the kicked C pulled out
rigidly along +z (rest frozen), PBE and PBE0 (ADMM). Escape on state n = ΔE0(d) + [ω_n(d) − ω_n(0)], with roots in
adiabatic order and no state tracking. 4 of the 24 points have an unconverged SCF and are dropped
(si/PBE d = 2, 3.5; pristine/PBE d = 0, 3.5; pristine/PBE0 d = 3.5).

| d (Å) | Si site PBE0: ground-state rise (eV) | Si site PBE0: largest lowering by excitation (eV) | Si site PBE: lowering | pristine PBE0: rise / lowering |
|---|---|---|---|---|
| 1.0 | 6.72 | −0.65 | −0.51 | 7.59 / −1.03 |
| 1.5 | 9.43 | −0.75 | −0.68 | 13.01 / −1.28 |
| 2.0 | 10.79 | −1.11 | – | 16.51 / −1.17 |
| 2.5 | 11.73 | −1.14 | −1.24 | 18.78 / −1.73 |
| 3.5 | 14.38 | −1.39 | – | – |

- The ground state is about 5–7 eV softer at the Si site than at pristine C, as in the periodic scan.
- A held low-lying excitation lowers the escape by at most about 1.1–1.4 eV at the Si site. PBE and PBE0 agree to
  ±0.15 eV. This is the same size as the 60 kV excess (≈ 1.5–1.8 eV) and inside the hot-electron bounds above. The
  median root lowers the escape by only about 0.5–0.7 eV.
- Caveats:
  (1) PBE0 has ω1 ≤ 0 at d = 0 for both flakes. The closed-shell reference is unstable (open-shell character of the
  flake edges), so the lowest PBE0 roots at d = 0 are not reliable. PBE has no such instability and gives the same
  lowering.
  (2) The 20 roots end at about 3.5 eV. They are π/edge excitations; σ→σ* bond excitations and plasmons (5–15 eV) are
  not included.
  (3) The scan stops at 3.5 Å, and the curves have not levelled off, so this is not the full escape energy.
  (4) Static: the excitation is held along the whole path, with no lifetime.
- Reading: a localised low-energy excitation at the Si site of the 60 kV size is plausible. This supports the
  inelastic explanation but does not prove it. Figure: tddft_scan.png; numbers: tddft_scan.json.

## 60 kV vs a spread of the threshold (kv60_spread.py; 2026-12-16)
Every threshold of the MACE angle map shifted by δ + ε, ε ~ N(0, s_E) (Gauss-Hermite, 5 nodes), T_eff,z 410 K.
(A first run was discarded: kv60_check.py also read the fine-tuned md_thr_ft_* files once they were in curta_out; its
file filter is now MACE-MP-0 only. Earlier 60 kV results predate those files and are unaffected.)

| s_E (eV) | δ (eV) | 60 kV σ per Si (b; measured 0.39, 0.24-0.63) | 100 kV σ per C (b; movie ≈ 11.3) |
|---|---|---|---|
| 0 | 0.5 / 1.0 / 2.04 | 0.29 / 0.073 / 0.0018 | 18.8 / 16.3 / 11.6 |
| 0.5 | 1.0 / 2.04 | 0.16 / 0.0086 | 16.4 / 11.7 |
| 1.0 | 1.0 / 2.04 | 0.60 / 0.084 | 16.7 / 12.0 |

- A threshold spread raises the tail-limited 60 kV rate strongly and leaves 100 kV almost unchanged. With s_E = 1.0 eV
  (upper end of the 0.5-1.0 eV reported for pristine graphene from finite-temperature lattice configurations) the
  60 kV gap at the movie's δ_Si shrinks from ≈ 220× to ≈ 5× (≈ 0.3-0.5 eV left for an inelastic channel); with 0.5 eV
  it stays ≈ 45×. So the size of the spread at the Si site decides how much of the 60 kV tension is elastic.
- Not yet measured for the Si site: thresholds from 300 K lattice snapshots (positions only, zero velocities, so the
  vibration velocity is not counted twice) would give s_E directly.

## Held-out DFT-MD kicks at the rate-dominating tilted directions (Curta 27032064, 27033725; 2026-12-16)
Single CP2K PBE kicks (dft_threshold.py THETA/PHI, 120 fs) of the C next to Si, +z side; end states relaxed with the
fine-tuned v1 model (dft_val_quench.py) because the 120 fs labels are unreliable for tilted kicks (C still with 2
bonds and Si with 4 at 120 fs, but both relax back to the start basin):

| direction | E (eV) | label at 120 fs | relaxed end state | v1 threshold | MACE-MP-0 threshold |
|---|---|---|---|---|---|
| θ 30°, φ 90° | 13.75 | rearranged (dxy 0.84 Å) | start basin (C 3, Si 3 bonds) | 14.16-14.43 | 11.21-11.48 |
| θ 30°, φ 90° | 14.75 | none | start basin | | |
| θ 10°, φ 180° | 13.50 | none | start basin | 13.88-14.30 | 13.46-13.88 |
| θ 10°, φ 180° | 14.75 | none | start basin | | |

- DFT has no event up to 14.75 eV in both directions, where v1 predicts one: v1 is too soft exactly in the directions
  that carry the 100 kV rate (consistent with its 0.45 eV/Å force error on held-out +z kicks), so its raw rate
  prediction 0.226 is an overestimate. At θ = 30° a C at rest can receive at most 15.05 eV at 100 kV.
- Bracketing runs (27033725), end states relaxed the same way:

| direction | E (eV) | label at 120 fs | relaxed end state |
|---|---|---|---|
| θ 30°, φ 90° | 15.50 | none | start basin |
| θ 30°, φ 90° | 16.50 | none | start basin |
| θ 10°, φ 180° | 15.75 | rearranged (dxy 2.7 Å) | C moved 1.76 Å to a new site, 3 bonds again (event) |
| θ 10°, φ 180° | 16.75 | rearranged | same new configuration (event) |

- **DFT thresholds: θ 10°/φ 180° 14.75-15.75 eV (v1 13.88-14.30, MACE-MP-0 13.46-13.88); θ 30°/φ 90° > 16.5 eV
  (v1 14.16-14.43, MACE-MP-0 11.21-11.48).** The sideways-tilted +z kick, MACE-MP-0's easiest channel (≈ 11.3 eV,
  which dominates its 100 kV rate and all of its 60 kV rate), does not exist at this energy in DFT: there it needs more
  than 16.5 eV, above the 15.05 eV a 100 kV electron can give a C at rest at 30°. So the agreement of the shifted
  MACE-MP-0 map with the movie (0.165-0.209) rests partly on a wrong channel; the 60 kV and spread analyses built on the
  MACE map inherit this. The v2 map (these directions held out of its training) is the test that decides.

## Threshold spread at the Si site from 300 K lattice snapshots (md_spread.py; Curta 27033112; 2026-12-16)
MACE-MP-0, md_threshold.py SNAP=0..7 (positions from independent 800 fs Langevin runs at 300 K, velocities zero so the
vibration velocity is not counted twice; it is in the MF averaging), RES = 0.1 eV, 8 snapshots per direction:

| direction | 0 K (eV) | snapshots mean ± sd (eV) | range (eV) |
|---|---|---|---|
| +z, straight | 14.60 | 13.64 ± 0.58 | 12.90-14.71 |
| +z, θ 20°, φ 90° (dominant direction) | 11.42 | 11.71 ± 1.26 | 9.04-13.03 |
| −z, θ 30°, φ 90° | 14.29 | 14.48 ± 1.29 | 13.05-16.80 |

- Pooled sd 1.09 eV: at the upper end of the 0.5-1.0 eV reported for pristine graphene, larger in the tilted directions.
  With 8 snapshots each sd is uncertain by about ±25 %. Means move by −1.0 to +0.3 eV (not used: 0 K stays E_d).
- The 60 kV test with this spread: kv60_joint.py (below).

## 60 kV vs 100 kV with the measured spread (kv60_joint.py; 2026-12-16)
MACE angle map + δ + ε, ε ~ N(0, 1.09 eV) (pooled Si-site spread above), T_eff,z 410 K:

| δ (eV) | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|
| 60 kV σ per Si (b) | 1.54 | 0.74 | 0.32 | 0.13 | 0.048 | 0.016 |
| 100 kV σ per C (b) | 19.4 | 16.8 | 14.4 | 12.2 | 10.2 | 8.5 |

- δ needed: **60 kV 1.39 eV (95 %: 1.10-1.65)**, **100 kV movie 2.23 eV (68 %: 1.81-2.69)**. Without the spread the
  60 kV data needed 0.3-0.7 eV. The gap between the voltages shrinks from ≈ 1.5-1.8 eV to ≈ 0.8 eV, the size of the
  dose systematic of the movie (±30 % current moves δ_Si by about −0.9 / +0.6 eV) and of the movie's own 95 % range
  (0.31-3.29 in the joint fit).
- So the thermal (configurational) spread of the Si-site threshold explains most of the 60 kV excess; an inelastic
  channel is no longer needed to reconcile the two data sets, though a small one (≲ 0.8 eV, inside the static
  bound of dft_excite_scan.py) is not excluded. Caveats: spread from MACE-MP-0, 8 snapshots per direction, pooled
  over three directions and applied uniformly; Tripathi's 13.04 eV fit has no spread term either.

## Probe-free 55 vs 60 kV test of the threshold spread (kv55_ratio.py; 2026-12-16)
Tripathi et al. 2018: (8.9 ± 0.9) × 10^8 electrons per Si jump at 60 kV, (8.8 ± 1.0) × 10^9 at 55 kV (stationary probe),
so σ(60)/σ(55) = 9.9 ± 1.5, independent of probe size and current. Model: MACE map + δ + ε, ε ~ N(0, s_E), 410 K:

| s_E (eV) | δ = 1.0 | δ = 1.39 | δ = 2.0 |
|---|---|---|---|
| 0 | 45 | 99 | ∞ (55 kV σ = 0) |
| 0.5 | 17 | 26 | 53 |
| 1.09 | 4.9 | 5.6 | 7.1 |

- Without a spread the rate falls 5-10× too steeply between 60 and 55 kV; the measured ratio sits between s_E 0.5 and
  1.09 eV, i.e. it asks for ≈ 0.8-0.9 eV, consistent with the 1.09 ± ~0.27 eV measured from snapshots. An independent,
  probe-free confirmation that a ≈ 1 eV threshold spread is needed (still on the MACE-MP-0 map; repeat with v2).

## Fine-tune v2: active learning over all kick directions (Curta 27032369 SP, 27034711 collect, 27034712 train; 2026-12-16)
736 frames from v1-model kick trajectories (every Si-site direction just below and above its v1 threshold, pristine at
22.5/24.5 eV), recomputed with CP2K PBE (721 converged); training 802 + validation 89 frames (v1 set + v2 set). Held out:
three whole +z directions (straight, 30°/90°, 10°/180°) plus the straight +z DFT-MD trajectories (203 frames).
ft_v2_eval.py (energy rms along each trajectory relative to its first frame, eV / force RMSE on atoms with |F_DFT| > 1 eV/Å
/ force RMSE all atoms, eV/Å):

| held-out group | n | v1 | v2 |
|---|---|---|---|
| DFT-MD straight +z kicks | 111 | 0.45 / 0.45 / 0.14 | 0.39 / 0.18 / 0.07 |
| v1-MD straight +z | 31 | 0.74 / 0.39 / 0.13 | 0.67 / 0.13 / 0.06 |
| v1-MD tilt 10°, φ 180° | 30 | 0.62 / 0.37 / 0.12 | 0.34 / 0.12 / 0.05 |
| v1-MD tilt 30°, φ 90° | 31 | 0.84 / 0.57 / 0.19 | 0.74 / 0.31 / 0.11 |

- v2 cuts the force error on held-out directions 2-3×; energies along the kicks improve less (≈ 10-45 %). The sideways
  30° direction stays the hardest (0.31 eV/Å, 0.74 eV), the one where DFT says v1 is ≈ 2 eV too soft.
- v2 thresholds (27035517), its spread (27035718) and 4-fold map (27035717) are running; they decide the no-fit rate.
- Decision (team, 2026-12-16): no fine-tune round 3. If v2's thresholds miss the held-out DFT brackets, the summary
  states it as a limitation (v2's training frames come from v1 kicks, which were too soft in the sideways directions).

## Fine-tune v2 thresholds, spread and no-fit rate (Curta 27035517, 27035718; 2026-12-16)
v2 threshold map (curta_out/md_thr_ft2_*.json) against the held-out DFT kicks (eV):

| direction | DFT | v1 | v2 |
|---|---|---|---|
| +z straight | 15.43-15.75 | 14.50-15.00 | 14.50-15.00 |
| +z 10°/180° | 14.75-15.75 | 13.88-14.30 | 13.88-14.30 |
| +z 30°/90° | > 16.5 | 14.16-14.43 | 16.04-16.30 |
| −z straight | 18.80-19.12 | 18.50-19.00 | 19.00-19.50 |
| pristine +z | 23.19-23.5 | 23.5-24.0 | 23.0-23.5 |

- v2 removes the false sideways channel (30°/90°: 16.0-16.3, near DFT's > 16.5) but stays ≈ 0.8-1 eV too soft in the
  straight and 10°/180° +z kicks, and two tilts not checked by DFT became softer (20°/180° 14.12-14.48, 30°/180°
  14.16-14.43 vs v1 16.28-16.64 / > 16.57). Limitation, no round 3 (team decision): v2's training frames come from v1
  kicks, so regions v1 never visited near the true thresholds are thin.
- **No-fit rate: v2 map, raw, 0.170 per frame** (angle-resolved; straight kicks only 0.182) vs observed 0.192
  (0.162-0.223). Given the ≈ 1 eV softness in two +z directions this is, if anything, an upper estimate.
- v2 threshold spread from 300 K snapshots (md_spread_ft2.json): sd 0.64 (+z straight), 1.49 (+z 20°/90°), 0.70 (−z
  30°/90°), pooled 1.02 eV, the same as MACE-MP-0's 1.09 eV: the spread is not a model artefact.
- PBE0 (truncated Coulomb) first-order shift at the turning point: +1.56 eV (+z, PBE0 ≈ 16.99-17.31, inside the movie
  band 14.91-17.89) and +1.78 eV (−z, PBE0 ≈ 20.58-20.90, above the band 16.65-19.63); pristine turning point not
  converged. The hybrid makes the Si-site bond stiffer, not closer to the movie overall.

## No-fit prediction at three voltages with fine-tune v2 (kv_nofit.py; 2026-12-16)
v2 map + v2 spread (1.02 eV) + MACE phonons (410 K), no offset, nothing fitted to any of the data below:

| | no spread | spread 1.02 eV | measured |
|---|---|---|---|
| 100 kV, jump or loss per 3-fold Si per frame (this movie) | 0.172 | **0.183** | 0.192 (0.162-0.223) |
| σ(60 kV)/σ(55 kV), stationary probe (Tripathi 2018) | ∞ (55 kV: 0) | **9.8** | 9.9 ± 1.5 |
| 60 kV σ per Si (Susi 2014) | 0.0007 b | 0.055 b | 0.389 b (0.244-0.629) |

- The DFT-trained model with its own thermal threshold spread reproduces the 100 kV movie rate and the probe-free
  energy dependence between 55 and 60 kV without any fitted parameter. The absolute 60 kV cross-section stays ≈ 7×
  (≥ 4.4× at the 95 % bound) low, ≈ 1 eV of threshold: Susi 2014's Si-centred dose definition, or a small inelastic
  contribution (inside the static excitation bounds). Caveat: v2 is ≈ 1 eV too soft in two +z directions (held-out DFT).

## One model for both observables: geometry of fine-tune v2 (relax_v2.py; 2026-12-17)
v2 was trained on DFT kick trajectories only (no relaxed-geometry target). Relaxed with v2 (cells rescaled to v2's own
graphene lattice constant); projected Si-C scaled by 1.42 / (model C-C), since the image scale is set on graphene:

| structure | quantity | MACE-MP-0 | fine-tune v2 | image fit (§6) |
|---|---|---|---|---|
| graphene | C-C (Å) | 1.4265 | 1.4239 | (scale) |
| 3-fold Si | projected Si-C, scaled (Å) | 1.575 | **1.606** | **1.62 ± 0.05** (variants 1.616-1.634) |
| 3-fold Si | Si-C 3D / Si height (Å) | 1.803 / 0.86 | 1.756 / 0.70 | not measurable (one projection) |
| 4-fold Si | Si-C (Å), flat | 1.893 | 1.886 | - |
| 2-fold edge Si | Si-C (Å), flat | 1.823 | 1.821 | - |

- The model that predicts the jump rate with nothing fitted (0.183 vs 0.192) also gives the image-fitted projected bond
  length (1.606 vs 1.62 ± 0.05), again with nothing fitted. MACE-MP-0 (1.575) is also inside 1σ, so the image does not
  separate the two models; the statement is consistency, not discrimination.
- v2's Si sits lower (0.70 vs 0.86 Å) with a shorter 3D bond; the top view cannot test this.

## Susi 2014 dose definition re-read (arXiv:1407.4274, text checked; 2026-12-17) — does not close the 60 kV gap
- Their cross-section is 1 / (mean event dose): 2.57e8 e/Å² (95 %: 1.59-4.09) -> 0.389 b (0.244-0.629), 38 jumps. The
  dose is the fluence at the neighbouring C atoms: the scan frame is centred on the Si, and the varying dose on the C
  neighbours is included by a Monte Carlo integration. An event is a jump of the Si through any neighbour. So 0.389 b is
  per Si (all three C together), the quantity we compare with (3 × σ per C = 0.055 b). No factor from the definition.
- Without their three high-dose outliers they get 1.63e8 e/Å² -> 0.613 b (0.423-0.893). Against that value our gap is
  11× instead of 7×.
- Their own theory numbers (0.494 b at 14.625 eV; FD mode 0.666 b at 14.375 eV) are per C atom with the wide Debye
  velocity model (see "External check at 60 kV"), and are compared directly with the per-Si measurement.
- Dose rate: 2.2e7 e/Å²/s (88 ms frames, small Si-centred scan), about 1000× this movie's 1.9e4 e/Å²/s.
- Mechanism in their DFT-MD (15.0-16.25 eV, straight kicks): the C is ejected, curves over the Si and lands on the
  other side while the Si relaxes into the vacated site, i.e. the Si moves by one lattice site towards the kicked C.
  They note that jumps also occur in non-hexagonal surroundings.

## Forecast: Si-jump cross-section vs beam voltage, 45-120 kV (kv_forecast.py; 2026-12-17)
Same no-fit model as kv_nofit.py (v2 map, v2 spread 1.02 eV ± 25 %, 410 K), σ(V, offset) tabulated on a 0.5 eV offset
grid and averaged over the spread (log-linear interpolation). It reproduces kv_nofit.py at 55/60/100 kV (0.0054 /
0.055 / 31.9 b per Si; ratio 10.1 vs 9.8 from the direct calculation). Figure: kv_forecast.png (kv_forecast_paper.pdf).

| kV | 50 | 55 | 60 | 65 | 70 | 80 | 90 | 100 | 110 | 120 |
|---|---|---|---|---|---|---|---|---|---|---|
| σ per Si (b), with spread | 0.0002 | 0.0054 | 0.055 | 0.33 | 1.2 | 6.0 | 15.8 | 31.9 | 47 | 57 |
| band (spread ± 25 %) | 7e-6-0.002 | 0.0007-0.025 | 0.017-0.14 | 0.18-0.56 | 0.90-1.6 | 5.5-6.8 | 14.7-17.1 | 31.1-32.9 | 47-48 | 57 |
| no spread | 0 | 0 | 0.0007 | 0.039 | 0.47 | 5.0 | 13.3 | 29.9 | 47 | 56 |
| with spread, all thresholds + 1 eV | 0 | 0.0002 | 0.0055 | 0.052 | 0.30 | 2.7 | 8.8 | 20.1 | 35 | 46 |

- Testable forecast: at 80 kV a 3-fold Si should jump about 5× less often per electron than at 100 kV (6.0 vs 31.9 b),
  at 70 kV about 26× less. Above ≈ 80 kV the spread hardly matters; below 70 kV it sets the rate.
- Measured: movie 33.7 b (27.9-39.9) at 100 kV; Susi 2014 0.389 b at 60 kV (7× above the curve, outside the band).
- Sensitivity: if v2's ≈ 1 eV softness (seen in two held-out DFT directions) held for all directions, the 100 kV value
  would drop to 20 b (0.12 per frame), below the movie's 68 % range. So the 100 kV agreement is not robust to a uniform
  1 eV error of the model.

## Jump vectors of 3-fold Si vs the exchange mechanism (jump_vectors.py, kick_end/; 2026-12-17) — length agrees, direction does not
**Model.** v2 kicks just above threshold in its two softest +z directions, 400 fs, then relaxed (QUENCH=1):

| kick | E (eV) | relaxed end state | Si moved in-plane (Å) | C moved in-plane (Å) |
|---|---|---|---|---|
| straight +z | 15.5 | Si and C both 3-bonded again (exchange) | 1.39 | 1.83 |
| θ 10°, φ 180° | 14.8 | exchange | 1.52 | 1.74 |
| θ 20°, φ 90° | 15.5 (below v2's 17.0-17.4) | start basin, no event | 0.13 | 0.13 |

So v2 gives the Si-C exchange of Susi 2014: the Si moves by one lattice site, 1.4-1.5 Å, onto the site of the kicked C
(direction from the mechanism; only the length was extracted here). Prediction for the movie: jump length ≈ projected
Si-C, jump direction along one of the three Si-C bonds (folded angle a = 0°; a uniform in 0-60° if there is no relation).

**Movie** (3-fold embedded Si, same events as dynamics_heldout.py; angle to the nearest Si-C bond of frame t):

| move | n | median length (Å) | a < 15° / 15-45° / > 45° | mean a (uniform: 30°) | lands < 0.6 Å from a neighbour's site |
|---|---|---|---|---|---|
| 0.5-1.1 Å (ambiguous) | 45 | 0.76 | 10 / 24 / 11 | 31.5° | 13 % |
| jump 1.1-1.9 Å | 27 | 1.35 | 5 / 13 / 9 | 34.6° | 26 % |
| jump 1.9-2.9 Å | 9 | 2.30 | 2 / 4 / 3 | 26.9° | 11 % |
| jump 1.1-1.9 Å, regular sites only (bond gaps within 25° of 120°) | 14 | - | 3 / 9 / 2 | 26.6° | 29 % |

- The jump length fits one lattice step (1.35 Å vs 1.4-1.5 Å). The direction does not: jumps are not aligned with the
  bonds (5 of 27 within 15°; 6.75 expected for random directions). A pure exchange on an intact lattice is excluded.
- The "3-fold embedded" sites are distorted: the median deviation of the bond directions from 120° is 23°. In this
  hole-rich sample most Si do not sit in a clean hexagonal lattice, and 33.5 s per frame can hide several steps.
- Consequence: the movie supports a rate (and so a threshold) for "a C next to Si is displaced", but not the specific
  end state. The mechanism stays an assumption taken from DFT-MD (Susi 2014, our kicks), not a result of the movie.
- Validated later on a synthetic movie (section "Synthetic movie through the tracking"): true exchange jumps come out
  within 6° of a bond, so the missing alignment is not an artefact of the analysis.

## 4-fold Si: no-fit rate from the v2 map (kv_si4.py; Curta 27035717; 2026-12-17) — prediction, not a test
v2 thresholds of a C next to the flat 4-fold Si (SiC4): 15.5-16.0 eV straight, down to 13.1-13.4 eV at θ 30°/φ 90°
(120 fs, not relaxed). Both beam sides are equivalent (flat site), 4 neighbours: σ = 22.7 b per C, **p = 0.44 per frame**
(0.44 with the 3-fold spread), 2.4× the 3-fold rate (0.18).
- The finder's 4f+ class shows jump or loss 0.26 (n = 57) and any move > 0.5 Å 0.53, but it is mostly not planar SiC4
  (coordination section), so the data cannot test this number.
- Likely an upper estimate: the event label for a flat Si includes "Si leaves the plane by > 0.8 Å" at 120 fs, and the
  out-of-plane mode of 4-fold Si is soft (0.03 eV at 0.4 Å); end states were not relaxed.
- MACE-MP-0's 4-fold map is unusable: every direction ends at the bisection floor (8.0 eV).

## Synthetic movie through the tracking (synth_movie.py, si_pair_check.py; 2026-12-17)
Known truth: flat graphene lattice over the real field of view, 20 substitutional Si, each making exchange steps
(1.42 Å along a bond) with probability 0.15 per frame; per-frame drift and affine distortion, coordinate noise
0.082 Å, 2 % missing atoms, image noise as in the real frames. Pushed through track.py and jump_vectors.py unchanged.

| run | Si-frames | true jump fraction | measured (> 1.1 Å) | true one-step jumps found as 1.1-1.9 Å | their angle to the bond | moves 0.5-1.1 Å | false jumps of Si that stayed |
|---|---|---|---|---|---|---|---|
| P 0.15, seed 0 | 922 | 0.149 | 0.148 | 131 of 132 | all < 15° (median 2.7°, 90 %: 6.0°) | 0 | 0 |
| P 0.15, seed 1 | 919 | 0.143 | 0.174 | 126 of 127 | all < 15° (median 2.5°) | 0 | 29, all 1.9-2.9 Å |
| P 0 (control) | 915 | 0 | 0 | - | - | 0 | 0 |

- **The tracking and the direction analysis work**: on a clean lattice every exchange jump is found with the right
  length (median 1.43 Å) and within 6° of a bond. So the missing bond alignment in the real movie (5 of 27 within 15°)
  is not an artefact of tracking or localisation; it is a property of the sample (distorted sites, other mechanisms,
  several steps per frame) or of something the synthetic movie lacks.
- **The real movie's small moves are not localisation noise of this kind.** Synthetic Si that stay move by 0.06 Å
  (median; 95 %: 0.13 Å) and none moves 0.5-1.1 Å. Real 3-fold Si that stay (< 0.5 Å) move by 0.24 Å (95 %: 0.46 Å)
  and 19 % of all Si-frames fall in 0.5-1.1 Å. The real scatter is about 4× larger than coordinate noise, drift and
  image noise explain, as for the lattice C (c_noise.py: 0.30 Å per coordinate). Its origin is open: local scan
  distortion, contamination, or real sub-lattice motion. The 1.1 Å jump cut stays justified by the C reference.
- **Artefact in seed 1: a registration slip by one lattice vector** (first read as a Si-pair effect; corrected, see the
  next section). The 29 false jumps sit in two frame pairs, are all 2.4-2.5 Å long and point the same way.
- Not in the synthetic movie: holes, edges, contamination, finder bias next to Si, Si out-of-plane relaxation, and
  Si pairs by design (they arise only by diffusion).

## Literature: 3D structure of the Si dopant (2026-12-17)
- Ramasse et al., Nano Lett. 13, 4989 (2013), doi:10.1021/nl304187e, abstract only (no open full text found): EELS
  fine structure with ab initio calculations shows an sp3-like configuration for the trivalent (3-fold) Si and a
  different hybridisation for the tetravalent (4-fold) Si. Consistent with our models: 3-fold Si buckled, 4-fold flat.
  No bond lengths taken from it.
- Hofer et al., "Direct visualization of the 3D structure of silicon impurities in graphene", arXiv:1809.08946, text
  checked: tilt-series reconstruction gives a 3D Si-C bond of 1.68 Å, printed as "1.68±7 Å" (read as ± 0.07 Å),
  against their DFT value 1.74 Å; they also see the Si out of plane and a slight buckling of the sheet around it.
- Against our 3D Si-C: fine-tune v2 1.756 Å, MACE-MP-0 1.803 Å, image-fitted force field 1.85 Å. v2 is closest to
  both their measurement (+1.1σ) and their DFT; the force field's 1.85 Å is 2.4σ above the measurement.
- Their 3D length with our projected length (1.62 ± 0.05 Å) gives a Si height of 0.44 Å, 68 % range 0-0.70 Å
  (h² = 0.20 ± 0.29 Å²). v2's 0.70 Å is at the edge of that range; MACE-MP-0 (0.86) and the force field (0.88) are
  outside it. This is the first external handle on the height, which our top view cannot give; the error is large.

## Where the false jumps and the extra scatter come from (si_env_check.py, si_scatter_check.py, si_pair_check.py; 2026-12-17)

**1. The synthetic artefact is a lattice-vector slip of the registration, not a Si-pair effect.** In seed 1 all false
jumps are in frame pairs 31 and 34: 16 of 17 and 18 of 20 Si "move" by the same 2.46 Å vector; partners are 4-15 Å
away and every blob fit is fine. A perfect lattice maps onto itself under a lattice vector, so the frame-to-frame
match (track.py) can lock one period off after a large drift step (2.0 and 1.0 Å there); the carbon lattice then still
matches and only the Si stand out.
- Real movie: no such slip. In no frame pair do more than 2 Si share a 2.2-2.7 Å vector (holes, edges and Si break
  the periodicity).
- But two real frame pairs are badly registered: **t = 34 and t = 39**. There only 23 % and 28 % of the C atoms around
  a Si find a partner within 0.4 Å after the local shift (typical 70 %), 10 of 16 and 11 of 13 Si "jump", and at
  t = 39 the moves share a direction (largest drift step of the movie, 1.9 Å).
  - 3-fold sample: 2 of its jumps are in these pairs; without them p = 0.193 (unchanged).
  - **Edge Si: 13 of the 47 jumps of the held-out half are in these two pairs.** Without them 34, inside the predicted
    band (28.8, 90 %: 19-39). This explains the edge-jump miss of the held-out test (section A4).
- Si pairs (si_pair_check.py, previous section): 39 % of 3-fold Si-frames have another Si within 3.5 Å; isolated Si
  give 0.178. Not the cause of anything above.

**2. The measured jump rate depends on how well-defined the surrounding lattice is.** Local match m = fraction of the C
atoms within 8 Å of the Si with a partner within 0.4 Å in the next frame (rigid lattice with 0.08 Å noise: > 0.95;
synthetic movie 0.97; real median 0.72). 3-fold embedded Si, jump or loss, 68 % binomial:

| local match | same frame pair as the event: n, p | frame pair before the event: n, p | moves 0.5-1.1 Å (same pair) |
|---|---|---|---|
| < 0.5 | 40, 0.43 (0.34-0.52) | 32, 0.28 (0.20-0.38) | 0.30 |
| 0.5-0.7 | 72, 0.21 (0.16-0.27) | 67, 0.22 (0.17-0.29) | 0.17 |
| 0.7-0.85 | 77, 0.14 (0.10-0.19) | 88, 0.15 (0.11-0.20) | 0.23 |
| ≥ 0.85 | 50, 0.06 (0.03-0.11) | 47, 0.19 (0.13-0.27) | 0.06 |
| ≥ 0.7 | 127, **0.110** (0.082-0.145) | 135, **0.163** (0.130-0.201) | |
| ≥ 0.8 | 81, 0.062 (0.035-0.101) | 73, 0.178 (0.132-0.234) | |

- Match of the event's own frame pair: the rate falls from 0.43 to 0.06. Match of the pair before (it cannot be lowered
  by the event itself): only a weak trend, 0.16-0.18 for Si in a well-defined lattice. So Si in good surroundings
  do jump at about the overall rate, but **when a jump is recorded, the surrounding lattice usually fails to match in
  that same frame pair.** A single Si-C exchange moves 2 of about 40 atoms and cannot do that. Either the jump is part
  of a larger rearrangement, or that frame pair is locally distorted and the jump is not reliable. The data cannot
  separate the two.
- Consequence for the model test. The model predicts single exchanges in an intact lattice. The rate of jumps that
  are cleanly seen as such is 0.11 (0.08-0.15); the rate of "something happens at the Si" is 0.19. In thresholds of
  the fine-tuned model (kv_forecast table, with spread): 0.192 needs −0.1 eV, 0.163 +0.3 eV, 0.110 +1.2 eV, 0.062
  +2.3 eV. **So this split alone fixes the model's threshold only to about −0.1 … +1.2 eV** (narrowed by the lag
  analysis in the next section, which shows that the 0.11 is biased low); the range
  includes the ≈ 1 eV by which DFT says the model is too soft in two directions. The "0.18 predicted vs 0.19 observed"
  agreement is one end of this range.
- Jump directions in clean frame pairs (same-pair match): ≥ 0.8: 3 one-step jumps, all within 15° of a bond; ≥ 0.7:
  8 jumps, 4 / 4 / 0 (< 15° / 15-45° / > 45°; random: 2 / 4 / 2). All 27: 5 / 13 / 9. Few events, but where the lattice
  is well-defined the jumps do tend to follow the bonds, as the exchange mechanism predicts.
- The 0.5-1.1 Å moves follow the same pattern (0.30 in badly matched pairs, 0.06 in the best): mostly unreliable
  local registration, not Si motion.

**3. The 0.2-0.3 Å scatter of Si that stay** (149 stays; si_scatter_check.py):
- Not the blob fit: the given finder coordinates scatter the same (median 0.22 Å vs 0.24 Å).
- It hardly depends on the local match (0.20-0.28 Å in all bins).
- Successive displacements of the same Si are anticorrelated, −0.26 (row) and −0.30 (column), n = 61 (pure position
  noise: −0.5; random walk or per-pair error: 0). Split of the per-axis variance (0.19 Å)²: position noise of the Si
  ≈ 0.10 Å per coordinate per frame, plus ≈ 0.13 Å per frame pair that is not position noise.
- The per-pair part is not the registration's statistical error (median of about 40 C shifts: ≈ 0.02 Å). It is
  somewhat larger along the fast scan axis (sd 0.21 vs 0.18 Å), which points to scan distortion on the scale of a
  few Å; real sub-Å motion of the Si is not excluded.
- Synthetic Si: 0.06 Å median. The synthetic image noise (white, 0.066) is too benign: real Si positions are about
  3× noisier than a Gaussian blob in white noise gives.

## Fix: jump rate from the time lag (si_lag_check.py; 2026-12-17)
Idea: a real jump persists, so the fraction of Si no longer at their site grows with the number of frames skipped; a
distorted frame, a missed Si or a bad local registration adds the same spurious fraction at every lag. For every
3-fold embedded Si in frame t the site is carried directly to frame t + k (k = 1-4, local shift from the C atoms),
"displaced" = no Si within 1.1 Å. Model: P_k = ε + (1 − ε) × (walk on the honeycomb lattice with jump probability p
per frame, including returns); ε = spurious fraction. Bootstrap over blocks of 4 start frames.

| lag k (frames) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| n | 239 | 230 | 219 | 211 |
| displaced, movie | 0.192 | 0.304 | 0.429 | 0.474 |
| model at the best fit | 0.192 | 0.312 | 0.409 | 0.487 |

- **Best fit: p = 0.162 per frame (68 %: 0.135-0.193), spurious ε = 0.04 (0-0.075).** Without a spurious part:
  p = 0.180. The displaced fraction grows with the lag as persistent jumps do, so most recorded jumps are real and
  not single-frame artefacts.
- Two independent estimates agree: frame pairs in the best third by global quality (matched fraction of all atoms,
  no selection on the Si's own surroundings) give 0.163 (n = 98; middle third 0.195, worst third 0.237); Si whose
  surroundings matched well in the frame pair before give 0.163 (previous section).
- So the 0.11 of "cleanly seen" jumps was biased low: real jumps come with a poor local match in their own frame pair
  (possibly because a jump during the 33.5 s scan disturbs that frame), and selecting on that match removes them.
- **Corrected rate: 0.16 (0.14-0.19) instead of 0.19 (0.16-0.22).** In thresholds of the fine-tuned model: +0.3 eV
  (−0.1 … +0.7 eV). The no-fit prediction 0.183 stays inside the 68 % range.
- Validation on synthetic movies (true p 0.149 / 0.143):
  - clean run (seed 0): P_k = 0.148, 0.259, 0.352, 0.417; fit p = 0.137 (0.130-0.142), ε = 0.015. Slightly low
    (−0.01): p and ε trade off; without ε 0.145.
  - run with lattice-vector registration slips (seed 1): fit p = 0.202, ε = 0. **The method fails there**: a slip is
    carried along at every lag, so it looks like a persistent jump. The frame-quality split catches it (worst third
    0.25, others 0.13-0.15). The real 3-fold sample has no such slips (2 events in the bad pairs 34 and 39).
- Limits: the local match falls with the lag (median 0.73, 0.61, 0.54, 0.50), so the spurious part may grow with k,
  which would make p too high; ε and p are correlated; the walk model assumes independent steps on an intact lattice.
- Not done (the proper fix): local registration on the image itself (patch cross-correlation with the Si masked)
  instead of on the finder coordinates, and dropping or re-registering frame pairs 34 and 39 for the edge statistics.

## Beam-driven MD (teammate's runs) against the analytic prediction (beam_md_check.py; 2026-12-17)
Runs: beam_md.py, fine-tune v2, 100 kV, 4 seeds × 50 frames, 640 atoms with 5 Si, impacts on the C neighbours of Si
drawn from McKinley-Feshbach above 12 eV, 300 fs NVE + 200 fs cooling per round (report, raw trajectories and analysis:
`beam_md_results/`, branch `beam-md-results`). Teammate's result, reproduced here with an independent matching:
embedded 3-fold Si make a clear jump (> 1.1 Å) in 6.5 % of frames (here 7.1 %), against 15.1 % in the movie.

Why this differs from the analytic 0.18 (kv_nofit.py), which uses the same model:

| embedded 3-fold Si, per frame | beam MD | movie |
|---|---|---|
| at least one impact above the 0 K threshold map (from the logged T, θ) | 0.146 | (analytic: 0.172 without spread, 0.183 with) |
| Si moves > 1.1 Å (jump; MD has no "lost") | 0.071 | 0.151 jump + 0.042 lost |
| Si moves 0.5-1.1 Å | 0.080 | 0.188 |
| Si moves > 0.5 Å in total | 0.151 | 0.38 |

- **The event rate agrees, the observable does not.** The MD has an impact above the threshold map in 0.146 of the
  Si-frames (analytic 0.17; the MD uses classical 300 K velocities and drops 11 % of the impacts). But the analytic
  number counts each such impact as one observed "jump or loss", and in the MD it is not:

| what the impacts on the Si's neighbours did (n) | Si jump > 1.1 Å | Si moves 0.5-1.1 Å | no visible change |
|---|---|---|---|
| no impact (279) | 0.00 | 0.00 | 0.93 |
| impacts, all below the 0 K map threshold (100) | 0.09 | 0.10 | 0.72 |
| an impact above the map threshold (72) | 0.19 | 0.35 | 0.35 |
| a neighbour C sputtered (41) | 0.07 | 0.54 | 0.24 |

- Only about 1 in 5 threshold events moves the Si by more than 1.1 Å within the 0.5 ps simulated. The most common
  outcome is a shift of 0.5-1.1 Å: when the neighbour is sputtered the Si relaxes into the vacancy (half a bond,
  0.71 Å, towards a 4-fold site). A third of the events leave nothing visible, and 9 % of the sub-threshold impacts
  still cause a jump (thermal lattice; the threshold spread).
- **So "0.18 predicted vs 0.19 observed" compared two different things.** On the same observable the model gives 0.07
  jumps per frame in the MD against 0.15 (clear jump) or 0.16 (lag estimate of jump or loss) in the movie: 2.1-2.3×
  too few. The MD's 0.5-1.1 Å moves are also 2.3× too few (0.08 vs 0.19), with a similar ratio of small moves to jumps
  (1.1 vs 1.2). That gives the movie's 0.5-1.1 Å band a physical reading (Si shifting into a neighbouring vacancy),
  next to the registration noise found above.
- Reading: the analytic 0.18 is an upper limit for this model (every threshold event ends as a visible jump or loss),
  the MD's 0.07 a lower limit (only what happens within 0.5 ps, no refilling of vacancies, no slow relaxation of
  Si-C4 + C adatom back to Si-C3, which Susi 2014 expect to turn part of these events into jumps). The movie's
  0.15-0.16 lies between them. With DFT saying v2 is still ≈ 1 eV too soft in two directions, and the 60 kV rate 7×
  too low, elastic knock-on with a DFT-level model tends to under-predict the Si dynamics at both voltages.
- Limits of the MD (see the teammate's report): 11 % of the impacts dropped after an atom removal; damage accumulates
  because nothing refills vacancies (jump rate 0.082 in frames 1-25, 0.052 in 26-50); small cell; only neighbours of
  Si are hit; four seeds, correlated frames, no confidence interval. XY coordination flickers thermally (4 % of
  Si-frames without any impact change it), so the class changes are not used.

## Beam-driven MD started from the movie's first frame (film_start.py, beam_film_check.py; Curta 27043202; 2026-12-17)

Same simulation as above (fine-tune v2, 100 kV, 50 frames), but the start is taken from the movie instead of 5 random Si
in a perfect sheet. Four repeats on Curta (scavenger GPU, 2.1-2.9 h each; two were preempted and continued from their
last frame), same start, different impacts. Movie of repeat 2: `video/beam_md/beam_md_film_s2.mp4` (the others: `FILM_MAP=film_start_map.npz python beam_md_viz.py beam_film/<run>.extxyz`).

- **Start (`film_start.py`, `film_start.png`):** the 640-site periodic cell (39.5 × 42.8 Å) is laid over a region of
  frame 1 (centre row 215, column 161, rotated 18.4°). The film lattice is distorted over 40 Å, so film atoms are placed
  on lattice sites with a locally fitted map (511 atoms on a site, rms 0.20 Å). Each site takes what the film shows:
  5 Si, 561 C, 74 vacant sites (two holes). 59 sites without a found atom but a bright image were filled with C, mostly
  at the left edge where the film lattice does not match. Only the occupancy comes from the film, positions are the
  ideal lattice; the relaxation (113 FIRE steps) leaves four Si 3-fold and one 2-fold at a hole edge.
- **Clear jumps (1.1-2.9 Å) per Si per frame, simulation, 4 repeats pooled.** The 95 % interval resamples whole Si
  tracks (cluster bootstrap, 4000 draws), so the correlation along a track is allowed for:

  | Si class | n Si-frames | tracks | jump | 95 % interval | lost (> 2.9 Å) | 0.5-1.1 Å |
  |---|---|---|---|---|---|---|
  | all | 946 | 29 | 0.107 | 0.089-0.126 | 0.010 | 0.117 |
  | embedded 3-fold | 337 | 22 | 0.086 | 0.053-0.122 | 0.000 | 0.101 |
  | hole edge and other | 609 | 27 | 0.118 | 0.100-0.140 | 0.015 | 0.126 |

  Per repeat (all Si): 0.112, 0.128, 0.080, 0.105.
- **Same region of the movie** (finder coordinates registered to frame 1, Si inside the region):

  | Si class | n Si-frames | tracks | jump | 95 % interval | lost (> 2.9 Å) | 0.5-1.1 Å |
  |---|---|---|---|---|---|---|
  | all | 186 | 48 | 0.172 | 0.123-0.236 | 0.183 (0.126-0.278) | 0.204 |
  | embedded 3-fold | 72 | 16 | 0.111 | 0.046-0.189 | 0.014 | 0.194 |
  | hole edge and other | 114 | 45 | 0.211 | 0.142-0.274 | 0.289 (0.213-0.385) | 0.211 |

- **Embedded 3-fold Si:** 0.086 (0.053-0.122) in the simulation against 0.111 (0.046-0.189) in the same region of
  the movie: the intervals overlap, the movie's is wide (72 Si-frames in 16 tracks). Against the whole movie (0.151)
  the simulation is 1.8× low, against 2.2× for the random start (0.065-0.071). The track bootstrap gives nearly the
  same intervals as the Wilson interval on independent Si-frames (0.061-0.121 and 0.057-0.204), so the correlation
  along a track matters little here.
- **Hole edges:** the simulation moves edge Si more often than embedded Si (0.118 vs 0.086), as the movie does, but the
  movie's edge Si jump 1.8× more often and are lost 20× more often (0.289 vs 0.015).
- **The movie's losses are real, not label noise (`si_lost_check.py`).** For each of the 34 lost Si-frames of the
  region the next frame's image was asked directly: is there an atom of Si brightness within 2.9 Å of the old position
  (image smoothed with 0.45 Å, threshold halfway between the C and the Si level; 0.4 % of C atoms lie above it, 2.4 %
  of Si below)? 28 have none, 3 have one at 1.1-2.9 Å (a jump the finder mislabelled), 3 are out of view. Control: 140
  of the 142 Si the finder kept in view show a Si-bright atom. Corrected rates for all Si of the region: jump 0.191,
  lost 0.153, 0.5-1.1 Å 0.208 (n = 183). So about one Si in seven leaves its 2.9 Å surroundings per frame, mostly at
  hole edges, and others appear (5-9 Si in the region in frames 1-19, 1-4 afterwards). The simulation has almost
  none of this (0.010): each impact is followed for 0.5 ps only, so nothing that happens during the 33 s of a frame
  without an impact (diffusion of Si along a hole edge, atoms arriving or leaving) is in it.
- **Holes grow about 4× faster in the movie:** found atoms in the region fall from 568 to 457 (first and last five
  frames), the simulation loses 23-33 of 566. The simulation only hits C neighbours of Si, so hole edges without Si do
  not evolve, and nothing in it removes or adds atoms otherwise (no chemical etching, no adatoms).
- Limits: one region of the movie, five Si; ideal-lattice start with 59 filled sites; periodic cell cuts the lower hole;
  the region drifts partly out of the field of view late in the movie; kicks only on C next to Si; 0.5 ps per impact.

## Beam-driven MD with impacts on hole-edge C (beam_md.py EDGE=1, beam_film_check.py RUN=edge; Curta 27045280, 27046464; 2026-12-17/18)

Same start from the movie's first frame, but the beam now also hits every C atom with fewer than 3 bonds (hole edges),
not only the C next to a Si; impacts waiting after a sputter are kept (renumbered) instead of dropped, and impacts of one
round are at least 5 Å apart. Same cross-section rule as before (McKinley-Feshbach, transfers above 12 eV). 25 frames,
4 repeats; repeat 1 stopped at frame 16 (out of memory, 8 GB; the other three used 1 GB) and was continued from there
with 16 GB (it then used 1 GB), so all four have 25 frames.
Compared with the first 25 frames of the movie in the same region, and with the runs without edge impacts cut to 25
frames. Movie: `video/beam_md/beam_md_film_edge_s3.mp4`.

| First 25 frames | Simulation, Si neighbours only | Simulation, with hole-edge impacts | Movie, same region |
|---|---|---|---|
| atoms lost per frame | 0.58 (0.44-0.76 per repeat) | 4.6 (3.7-5.5 per repeat) | 3.6 (fit to the found atoms, 589 → 493) |
| candidate C per frame | 11-16 | 40 → 50-67 | |
| jump 1.1-2.9 Å, hole-edge Si | 0.110 (0.077-0.144) | 0.164 (0.121-0.208) | 0.190 (0.113-0.272) |
| jump 1.1-2.9 Å, embedded 3-fold Si | 0.090 (0.058-0.127) | 0.077 (0.036-0.126) | 0.136 (0.059-0.233) |
| jump 1.1-2.9 Å, all Si | 0.102 (0.080-0.124) | 0.132 (0.099-0.169) | 0.168 (0.112-0.244) |
| 0.5-1.1 Å moves, all Si | 0.124 | 0.226 | 0.196 |
| lost (> 2.9 Å), all Si | 0.000 | 0.022 (0.011-0.038) | 0.147 (0.091-0.238) |

(Intervals: 95 %, bootstrap over Si tracks. Si-frames: 500, 500 and 143.)

- **Hole growth is reproduced by knock-on at the hole edges alone.** Without edge impacts the simulation loses 0.6
  atoms per frame, 6× fewer than the movie; with them 4.6, against 3.6 in the movie (1.3× more). No chemical etching
  is needed to explain the rate. The movie's number is the slope of the found atoms in the region, which also falls
  when atoms are missed by the finder or the region drifts out of view, so it is an upper estimate of the real loss.
- **Edge Si now jump nearly as often as in the movie** (0.16 vs 0.19 per frame, inside the movie's interval; 0.11
  without edge impacts), and the small
  0.5-1.1 Å moves also reach the movie's level (0.23 vs 0.20). A Si at a hole edge moves mostly because its
  surroundings are rebuilt by impacts on edge C, not because its own C neighbours are hit.
- **Embedded Si are unchanged** (0.077 vs 0.090 without edge impacts, intervals overlap), as expected: their
  neighbours are 3-fold C and were hit before as well. They stay below the movie (0.136 in these 25 frames,
  0.151 in the whole movie); the factor ≈ 2 found above remains.
- **Lost Si remain 7× too rare** (0.022 vs 0.147). The movie's losses are real (previous section), so this is what
  the 0.5 ps per impact cannot give: Si moving more than 2.9 Å within one 33 s frame, or leaving and arriving.
- Limits: transfers below 12 eV are not simulated, and 1-fold C or chains may have thresholds below that (more loss,
  not less); the v2 model was fine-tuned on Si sites, not on hole edges, and nothing here checks its edge thresholds
  against DFT; the simulation slightly overshoots the loss, which fits a model that is too soft (v2 is ≈ 1 eV soft
  at the Si site); 25 frames, one region; the memory blow-up of repeat 1 is not explained.
