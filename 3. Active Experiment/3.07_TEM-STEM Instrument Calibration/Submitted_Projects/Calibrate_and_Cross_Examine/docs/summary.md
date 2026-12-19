# Calibrate, then cross-examine

## Reading a microscope from half a megabyte of images, and saying honestly what those images cannot tell

**Challenge 3.7, TEM/STEM Instrument Calibration. Machine Learning for Microscopy Hackathon 3.**\
Code, data and results: <https://github.com/tammy357/microscopy-challenge-3.7>\
Try it in your browser: <https://tammy357.github.io/microscopy-challenge-3.9/court/#calib>

### Why

A digital twin is only as good as its match to one real instrument, and an agent trained on a twin inherits every mismatch. So a
calibration should say three things: the parameters, how well each is known, and which ones the data cannot pin down at all. Our
companion entry for 3.9 audited the physics of the same twin, TEM-view; here we use that audit to ask what a calibration with it gets
wrong.

### Track A: the mystery instrument

We fit every acquisition by simulation at the level of single pixels: TEM-view renders the same acquisition with trial values, and we
minimise the Poisson deviance between the data (about 200 counts per pixel) and the simulation. The data share the twin's
deterministic specimen, so at the right profile only counting noise should remain, and that is what we find: deviance per pixel 1.001
for the focal series and 0.997 for the HAADF image (0.90 for the diffraction pattern, whose many near-empty pixels give less than 1 even
at the true answer). Diffraction gives camLCal, ellip and ellipAng; the HAADF image gives the scan aspect, shear and source size; the
focal series gives CsUnc, the focal spread D and convTEM; and the magnification comes from the TEM and STEM images together, with a
fresh twin for every value (below). Uncertainties come from the curvature of the deviance and are checked on synthetic data.

| | Cs (mm) | convTEM (mrad) | magCal | camLCal | ellip | ellipAng (°) | source (Å) | aspect | shear (°) | D (Å) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| value | 2.32671 | 0.1053 | 0.968706 | 1.04704 | 0.03391 | 24.08 | 0.8623 | 1.03959 | −0.686 | 38.83 |
| ± 1 sd | 0.00009 | 0.0007 | 0.000004 | 0.00002 | 0.00004 | 0.04 | 0.0005 | 0.00002 | 0.001 | 0.18 |

### What the data cannot tell, said before fitting

Before fitting anything we committed four predictions from TEM-view's source code and our audit. All held. (1) **Cc and dE cannot be
told apart**: TEM-view uses them only through the focal spread, its STEM probe ignores chromatic blur (finding 4 of our audit), and
diffraction never uses them. Two profiles with the same focal spread give images that differ by exactly zero; on mystery-A the deviance
is identical to 17 significant figures along the curve from dE 0.3 to 1.2 eV, while moving Cc by 5 % across it costs about 450. (2) The
other nine are identifiable. (3) The magnification reaches the TEM images, more strongly than we expected (below). (4) Thickness does
not confound the source size in this twin (the HAADF image changes by one part in ten million from 5 to 40 nm), though on a real
microscope it would. For Cc and dE we submit the point on the curve with the best expected score if they were drawn uniformly from the
allowed ranges (Cc 1.894 mm, dE 0.495 eV); 68 % of the probability lies between Cc 1.29 and 2.01 mm. Staying on the curve keeps the
profile a working twin of the instrument.

### A trap in the twin, found by our own synthetic test

Our first answer recovered magCal and scanAspect on synthetic instruments with errors of up to 4e-4, and on one of them the misfit
at the true answer was lower than at ours. The cause is in TEM-view: it caches each projected potential under a key that rounds the
pixel size to 1e-4 Å, so in one session an image at a new magnification reuses the potential of an earlier one within about 1.1e-4.
**The same settings give a different image depending on what was simulated before.** Across magnification the misfit then jumps and
freezes, with a floor about 1e-4 wide that contains the truth, and a local optimiser stops on whichever step edge it meets. With a fresh process for
every value it is a smooth parabola with its minimum at the truth. Our final pipeline does that, and the focal series then pins magCal
to 4 parts per million, the same from TEM alone as from both image types. Ordinary use never meets this; calibration does. For TEM-view
the fix is one line, and it is drafted as an issue.

![The TEM misfit against magnification: one long-lived TEM-view process (dashed) and a fresh one for every value (solid).](cache.png){width=58%}

### How well does it work?

Six synthetic mystery instruments, drawn at random from the allowed ranges, were fitted blind and scored with the organisers'
`score_profile.py`, each by the first and by the final version. The nine identifiable parameters now score a mean of 98.2 (97.1 before)
and a median of 99.7; the magnification comes back within 5e-6 of the truth (up to 3.6e-4 before). convTEM is the weakest of the nine
(median 91), because it reaches the images only through a weak coherence envelope, and its reported uncertainty says so. The
uncertainties are honest: over 54 identifiable values the error divided by our standard deviation has a root-mean-square of 0.96, with
36 within one standard deviation and all within two. Cc and dE are a lottery (median scores 22 and 13), as they must be. We expect mystery-A to score about 85. A calibration certificate, written in the form ISO/IEC 17025 asks for (not an accredited one), gives every value with its expanded uncertainty (k = 2), its uncertainty budget, its traceability to the reference lattices, the results before and after our adjustment and the known biases on a real instrument; the submitted profile carries TEM-view's own calibration records, so TEM-view marks those values as measured from data.

### Track B on real data: the organisers' own graphene video

For real data we used the HAADF-STEM video of Si-doped graphene shipped for challenge 2.2 (Nion UltraSTEM 200, 100 kV, 30 mrad,
HAADF from 80 mrad; Kalinin, Dyck, Jesse and Ziatdinov, *Sci. Adv.* 2021), with graphene's 1.42 Å bonds as the ruler. The frames cover
8.1 nm, not the 16 nm they are labelled with; the scan distortion (aspect 0.963 ± 0.007, shear −0.77 ± 0.44°) changes from frame to
frame by more than the challenge's tolerances, partly because of drift during each 33.5 s frame; a carbon column is 0.807 ± 0.019 Å
wide; and Si is 3.2 times as bright as C (Z exponent 1.38 ± 0.04, 842 Si atoms). Measured the same way, TEM-view's own Si-doped graphene
cannot be as sharp at any source size (0.86 Å at the smallest), its Si is too bright (exponent 1.71 to 1.74), and it cannot run at 100 kV
or set its detector independently of the convergence angle. What a profile can hold is in `trackb-graphene.profile.json`. Our code checks the literature behind track B through Valency MCP Bond. That check found that the challenge 2.2 README credits the dataset's paper to the wrong authors, and the literature offers a reason the real exponent is low: Treacy (2011) traced the low dark-field exponents measured for light atoms to inelastic scattering into the detector.

### Cross-examination (track B, by simulation)

Our repaired twin from the 3.9 audit, with six pieces of missing physics put back, stood in for a microscope. It recorded the same
acquisitions with a known profile, and the same code calibrated them with TEM-view as shipped. The geometry came back within 2 % of
the tolerance, and Cs within an eighth of it. But the focal spread came back 93.5 Å instead of 38.8 Å, the illumination angle fell to
its lower limit, and the source size rose from 0.86 to 1.09 Å. One fix at a time pins each error on one finding of the audit: atoms
that gain weight at coarse pixels (finding 1) inflate the focal spread, and a probe without chromatic blur (finding 4) inflates the
source size. The misfit gives it away: deviance per pixel 2.35 for TEM and 1.23 for STEM. So with this twin, trust the geometry and
check the coherence. All four problems are drafted for TEM-view's issue tracker.

### Limits and reproducing

Track A's data come from the same twin, so the model is exact; the cross-examination's "reality" is our repaired twin and covers only
the six documented gaps. The Cc/dE choice rests on a uniform prior. dVV and dII were kept at the profile's defaults.
`sh scripts/get_twin.sh && python -m calib37.run mystery` fits mystery-A in about ten minutes, and a Colab notebook runs it all.
Claude (Opus 5.5) wrote the code and text and ran the fits; the team chose the approach, checked the results and decided what to claim.
