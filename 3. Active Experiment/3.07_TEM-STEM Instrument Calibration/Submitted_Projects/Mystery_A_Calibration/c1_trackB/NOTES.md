# 3.7 Track B: real data (judged)

**Rule (organisers' README, challenge 01):** "Fit a profile to real data from a microscope you have access to, or to an open dataset with known settings. Then report what the twin cannot reproduce, with evidence: where the fitted simulation and the data disagree, and why you think so." Judged on physical insight, fit quality and honest uncertainties, and specific, reproducible discrepancies. Submit profile JSON, notebook, short report. No scorer.

## Data (`c1_trackB_realdata/`, from the user's own session)
- `crystal/0197 - Camera Ceta 480 mm.emd`: Si single crystal, SAED. `polycrystal/0200 ...emd`: MnTe polycrystal (few grains, spotty). Specimen names given by the user; the files do not record them.
- From the EMD metadata: FEI Titan, 300 kV, Schottky (extractor 4.3 kV), nominal camera length 478 mm, SA aperture 40 um, Ceta binned 8x to 512 px, Velox calibration 0.0090095 1/A per px, 2 frames x 52.6 ms, stage alpha -10.6 deg, beta -2.0 deg (Velox stores radians). Acquired 5 min apart.
- Only `camLCal`, `ellip`, `ellipAng` can be fitted from diffraction. No through-focus series or HAADF image was available, so the other 8 parameters are preset (`cryo300`) values, not fits.

## Commands (repo root; PYTHONPATH/TEMVIEW_ROOT as in README for twin_check and the notebook)
`python c1_trackB/load_emd.py; python c1_trackB/si_fit.py; python c1_trackB/twin_check.py; python c1_trackB/mnte_check.py; python c1_trackB/compare.py; python c1_trackB/make_profile.py` or `python c1_trackB/run_notebook.py` (builds and executes `trackB.ipynb`). About 1 min in total. Outputs: `trackB.profile.json`, `trackB_uncertainty.json`, `si_direct.json`, `twin_check.json`, `mnte_check.json`, `compare.json`, `fig_compare.png`.

## Method
- Spots: local maxima of the background-subtracted pattern, sub-pixel centroids. Centre from Friedel pairs (92 of 92 Si spots pair up).
- Indexing: scan 11 low-index zones x camLCal 0.90-1.10 x in-plane rotation on the 30 strongest spots (fcc positions, so double-diffraction spots count). Si [011] wins clearly: 16 matches vs 6 for the next zone.
- Fit: least squares (soft-L1) of 62 indexed spots to p = c + (camLCal / k_nom) M(e, ang) R(theta) g, where M is the twin's projector distortion exactly as in `TEM-view/js/sim.js` `resampleDiff` (stretch 1 + e/2 along ellipAng, squeeze 1 - e/2 across). Centre and theta are nuisance parameters.
- Equivalence to a twin fit: render twin Si [011] at 300 kV / 478 mm with three known profiles and run the same fit on the twin image. Recovered within 0.0007 (camLCal), 0.0011 (ellip), 1.2 deg (angle), on twin pixels 2x coarser than the real ones. That maximum error is carried as a method uncertainty.

## Result: fitted profile (`trackB.profile.json`)
| parameter | value | total sd | bootstrap (300, seed 0) | frame 1 vs 2 | method (twin round trip) |
|---|---|---|---|---|---|
| camLCal | **1.0196** | 0.0007 | 0.00015 | 0.00005 | 0.0007 |
| ellip | **0.0150** (1.50 %) | 0.0012 | 0.0003 | 0.00001 | 0.0011 |
| ellipAng | **46.0 deg** | 1.4 deg | 0.6 | 0.5 | 1.2 |

Fit residual 0.19 px RMS over 62 spots (frame 2: 0.19 px, same 62). camLCal is relative to the Velox calibration at 480 mm: at this specimen, the true camera length is 2.0 % longer than Velox assumes.

## What the twin cannot reproduce (real vs twin Si [011] at the fitted profile; `compare.json`, `fig_compare.png`)
1. **No double diffraction.** Real: 16 of 62 indexed spots are diamond-forbidden (002, 222, 442, 600, 622 types) and carry **28 %** of the indexed intensity; the 002 pair is among the brightest spots. Twin: **0** forbidden spots. Why: in [011], 002 = 111 + 1-11 (two strong allowed beams), so multiple scattering fills it in any crystal thicker than a fraction of the extinction distance; the twin's diffraction is kinematic per reflection (two-beam excitation-error factor, sim.js ~l.591), so a zero structure factor stays zero. Note C4 F3: the twin's Si [011] "correctly" has no 200; real Si does.
2. **High-order intensities far too weak.** Rank order of the 13 families agrees (Spearman 0.98), but the real/twin ratio grows with g: 0.55 at 111 and 220, ~1 at 331-422, 3.3 at 440, **46-279** for 533, 444, 711, 551 (g > 1.2 1/A). Likely causes: a kinematic model with a steep excitation-error/Debye-Waller damping, while a thick real crystal is dynamical (which flattens the intensity distribution), plus the twin's f_e being low at high s (C4 F1; that explains at most a factor of a few here, not 50-280).
3. **No diffuse background.** Between spots, real background / 111 peak = 2.4 % at g 0.12-0.33 1/A, falling to 0.2 % at 1.5 1/A; twin: 1e-4 at 0.33 and 1e-10 at 1.5 1/A (3 to 7 orders of magnitude lower). Missing: inelastic (plasmon) scattering, thermal diffuse scattering, any amorphous surface/support layer, detector background.
4. **Spot width.** Real spots have rms radius 0.011 1/A (1.2 binned px); twin spots are sub-pixel (0.4 px of 0.018 1/A). The real width mixes the Ceta point-spread at bin 8, beam convergence and crystal size; I cannot separate these from one pattern.
5. **Friedel asymmetry.** Real median |ln I(g)/I(-g)| = 0.053 over 31 pairs (small tilt off the zone, dynamical asymmetry); twin 0.0002. Small, but systematic.
6. **MnTe cannot be simulated at all** (the twin has Au, Si, SrTiO3 only), so the polycrystal could only be used as a calibration check (below), not to fit the twin.

## Does the calibration transfer? (MnTe, 5 min later, same nominal L; `mnte_check.json`)
- Using only low-g spots (d > 1.72 A, where NiAs-type MnTe lines are >= 1.7 % apart) and a 0.5 % window: the best camLCal is **1.0035 / 1.0040** (frames 1 / 2), 17-18 of ~64 spots on a MnTe line vs a chance level of 10 (90th percentile 14). At the Si value 1.0196, only 6-8 spots match, below chance. So the Si calibration does **not** transfer: there is a 1.5 % difference.
- Two explanations I cannot separate from these data: the specimen height (objective excitation) differed, which changes the effective SAED camera length; or the MnTe lattice differs from bulk NiAs MnTe by about 1.5 % (strain, composition or a different phase). Most low-g spots (about 46 of 64) match no MnTe line, which favours a phase or orientation-texture explanation at least in part. Either way, the twin's model of camLCal as one fixed instrument constant does not hold across specimens. I give +-1.5 % as the transfer uncertainty in `trackB_uncertainty.json`.
- The full-range test (0.25 < g < 1.0, 1 % window) looks like agreement (median offset +0.05 %) but is uninformative: at high g the MnTe line list is denser than the window.

## Failure case / limits
- The MnTe evidence is moderate: frame 1's count curve has a second near-maximum up to camLCal 1.08, and only ~27 % of low-g spots are explained by MnTe.
- 30 of 92 detected Si spots are not indexed: all lie at g = 1.54-1.72 1/A, beyond the 1.4 1/A indexing limit, so they are not evidence of a second phase.
- Specimen thickness, exact tilt and Debye-Waller factor are unknown, so discrepancies 1-2 are explained qualitatively, not fitted. A multislice (abTEM) reference at a few thicknesses would make 1-2 quantitative; not done.
- One session, one instrument, two patterns.
