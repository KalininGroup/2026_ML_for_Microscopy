# Microscope Geometry Reconstruction · 2.4

**What does spot size add to the apparent beam displacement?** A calibration engineer fitting a simulated column can use both measurements to estimate the axial position of the gun deflector. This coordinate measures distance from the source. Beam return requires a separate test.

## Closest precedents

- [Pfeifer, Lupini and Hoglund (2026 preprint), §§II.1–II.2](https://arxiv.org/html/2607.29411v2) calibrate a transmission electron microscope model using lens sweeps, beam diameter, intensity and rotation. They show how similar image features can support incorrect calibrations. Their initial model omits steering dipoles.
- [Ishizuka, Ohtsuka and Muto (2022), §2.2](https://journals.iucr.org/j/issues/2022/03/00/jl5035/jl5035.pdf#page=3) calibrate deflectors to compensate probe shift during tilt. [Van Hulst et al. (2025)](https://pure.tue.nl/ws/portalfiles/portal/364681845/Calibration_of_Electron_Microscopes_Through_Deep_Learning_and_Bayesian_Optimization.pdf#page=2) optimize focus and astigmatism using learned image quality and Bayesian optimization. Neither study supplies a comparable [Level 3](https://raw.githubusercontent.com/christophys/MLM3_Challenges/main/titan_column_L3/README.md) score for 52 estimates and uncertainties. These methods were not rerun here.

## What the matched tests establish

A small gain change can mimic an axial shift. The solver learns a radial correction between a central-ray prediction and the observed centroid from displacement and RMS spot radius at four settings, then refits deflector position, gain and rotation. The other 49 estimates stay fixed. All methods share the upstream calibration and cost 102 images or 51 units per practice instrument.

On 32 practice columns, mean scores were 0.951386 for the original solver, 0.960963 for displacement regression and 0.961960 for the full correction. The gain over the best simpler regression was 0.000996 before rounding (95% bootstrap interval 0.000403–0.001531, reselecting the comparator). Removing the extra gun-current term scored 0.961672. The current term’s incremental contribution to position accuracy was inconclusive.

On a separate 40-column panel, the full correction reduced mean absolute axial error from 1.825 to 0.601 mm versus the original solver. Three fits fell back, two other errors exceeded 5 mm and only 22 columns had all 52 true values within the reported ±2 standard deviations.

## Would a better physical model suffice?

Test a finite-beam centroid calculation including clipping against the correction and a Gaussian-process discrepancy fit on the same inputs, training instruments and compute budget. The earlier Gaussian-process comparison used a simplified four-view model. [Brynjarsdóttir and O’Hagan (2014)](https://www.tonyohagan.co.uk/academic/pdf/simmach.pdf#page=1) explain how model discrepancy can mimic parameter changes. Require new columns and report large errors alongside mean scores.

The organizer’s 87-setting reference describes a different experiment. [Practical identifiability](https://pubmed.ncbi.nlm.nih.gov/19505944/) depends on precision and available measurements. Two columns agreeing after rounding can still differ at higher precision. Structural ambiguity would require agreement even in the ideal observations. Withhold high-precision claims without independent corroboration. No hardware or hidden-instrument outcome follows.
