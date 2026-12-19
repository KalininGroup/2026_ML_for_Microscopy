# ReIndexED: resolving the a ≈ c indexing ambiguity in serial electron diffraction

**Team:** Wilmer Gaspar Espinoza, Adewunmi Olaniyi\
**Challenge:** 1.1, Resolving Indexing Ambiguity in Electron Diffraction Patterns (NanoMEGAS)\
**Code:** https://github.com/WilmerGaspar/ReIndexED (MIT) · full-data outputs in `results/`\
**Builds on:** ideas from Spectral Identifier (https://github.com/WilmerGaspar/spectral-identifier-v1, MIT), an earlier open-source project by Wilmer Gaspar Espinoza, Adewunmi Olaniyi, Pushpender Kumar and Eugenio Bustamante: the chance-corrected reliability score, correlation (centred cosine) scoring of intensities, and the Ramanujan theta completeness check, re-implemented here for electron diffraction.

## Problem

Aspirin (P2₁/c, a = 11.429 Å, b = 6.597 Å, c = 11.395 Å, β = 95.75°) has a and c within 0.3 %. Every frame can be indexed in two ways, h = (h,k,l) or T h = (l,−k,h). Up to 1 Å⁻¹ the two labellings place spots within 0.5 px of each other, so geometry cannot tell them apart. Merging frames with inconsistent labels mixes I(h) and I(T h), whose correlation is only about 0.36.

## Approach

One command (`reindexed run frames/`) turns raw frames into a SHELX HKLF 4 file and a per-frame report, in about 1 s per frame. Eight layers:

1. **Quality Gate**: spot finding on the counting detector, beam centre from Friedel pairs, empty or saturated frames dropped.
2. **Pseudo-Symmetry Detector**: integer matrices with MᵀG\*M ≈ G\*. The exact ones give the lattice holohedry 2/m; the near one gives T (metric distortion 0.0026). T is derived from the cell, not hard-coded.
3. **Geometric Indexing**: TRIAD candidates from spot pairs, least-squares refinement with a 1° precession excitation model, and a chance-corrected score against random orientations.
4. **Signal Enhancement**: Poisson maximum-likelihood profile fitting at every predicted reflection, with an unbiased spot width and a self-calibrated camera scale.
5. **Ambiguity Resolution**: Wilson-normalised amplitudes; EM in which each frame takes the labelling that correlates better with the leave-one-out merge of all other frames. Every decision carries a margin and a bootstrap stability; unstable frames are left out.
6. **Physics-aware Merging**: Lorentz factor for precession, reflections cut by the precession cone removed, zone-axis (dynamical) frames down-weighted, Huber-robust scaling.
7. **Acquisition feedback**: the data turned into advice for the microscope operator, each item with a significance check.
8. **Validity Layer and Claude agent**: CC½ per shell, completeness, a theta-series check of the reflection list, glide-absence check of the global labelling, per-frame flags. An optional Claude agent reads the report through tools, re-runs weak frames and writes a review.

## Results on the 664 real frames

- 589 frames pass the Quality Gate; **573 index** (median rms 0.98 px). All 573 get an A/B decision (median bootstrap stability 0.97); 29 unstable ones are left out with the reason.
- **544 frames merge to 2457 unique reflections**: 129 027 observations, multiplicity 52, **completeness 100 % to 0.73 Å**, theta check exact to 8 × 10⁻¹¹.
- CC½ 0.68 overall; 0.73 to 1.5 Å, 0.45 at 1.5–1.2 Å, near 0.1 beyond 1.2 Å, where the 1° precession data are weak.

**Physical check: the space-group absences come out right, although the per-frame decisions never see the space group.**

- 0k0 with odd k (2₁ axis): mean I 10, against 443 for even k ((0 2 0) = 941, (0 4 0) = 813).
- h0l with h even, l odd (c glide): mean I **19**, against **276** for their T images. T swaps these two classes, so random A/B decisions would make them equal. They differ 15×, and the absent class is as weak as h0l reflections absent under either labelling (22): no leakage from mislabelled frames is detectable.

**The global labelling.** Flipping every frame at once keeps the intensities consistent, so only geometry or symmetry can say which axis is a. The measured pattern ellipticity (0.59 %) is twice the 0.30 % a/c difference, and the geometric χ² picked the wrong setting. The c-glide absences decide it (61 of 94 h0l pairs, Wilcoxon z = 4.3). This one global bit is the only use of a space-group rule.

**Simulated data with a known answer** (random orientations, counting noise, real detector geometry, corr(I(h), I(T h)) ≈ 0.35, 50–80 % dynamical noise, P2₁/c absences): 93–99 % of frames labelled correctly across data sets, and the glide check recovers the global labelling in every run (z = 7.5–8.4); without absences it rightly stays undecided.

## Feedback to the microscope (664 frames)

- **3.0× more usable reflections** (40 vs 13 per frame with I/σ > 3) from the same electrons; weak reflections reach summation-integration precision with **about 44 % of the dose** (2.3×), less damage to a beam-sensitive organic crystal.
- **Ellipticity 0.59 ± 0.08 % at 108°** (significant): projector astigmatism to correct. Camera constant +0.06 ± 0.09 % (correct).
- The direct beam moves up to 97 px between frames: the descan does not fully compensate the beam shift.
- **Strong preferred orientation** (Bingham p = 8 × 10⁻¹⁸): the crystals lie flat; tilting the stage would fill the missing wedge.
- A 1.5° precession would sweep 2.4× the reflections per frame (271 → 639), double the reflections two frames share (18 → 41), and reach 0.49 Å instead of 0.73 Å.

## Physical significance

The decision uses the physics of the measurement: counting statistics, precession geometry, the Lorentz factor and resolution-dependent normalisation. Every number carries its uncertainty, every frame its margin, stability and flags, and the symmetry absences confirm the result independently.

## Limitations and next steps

- Elliptical distortion is measured but not yet corrected in indexing; dynamical scattering is down-weighted, not modelled.
- Weak high-resolution data at 1° precession; a larger precession angle is the first fix.
- Next: correct the ellipticity in indexing, compare with an independent structure solution, and add a dynamical-refinement check.
