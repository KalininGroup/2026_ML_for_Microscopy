# Two inverse-compressibility panels outside the original four scans

We have seen the official description and the axis inventory for the Yu
et al. data, including the low-field mask coverage, the publication and the
presence of angle fields. The fitting program receives no reported twists.
The targets are public to participants and may be familiar. Previous
Zhang and tunnelling analyses are known. This is a new, numerically locked,
exploratory test of transfer, conditional on the supplied filling coordinate.
A published filling calibration can itself depend on the reported angle.

The Yu et al. files are provided to MIC Hackathon 3 participants by the
Feldman group at Stanford University with the authors' permission.
Authorisation to participate does not give a new open licence. Obtain inputs
from the organisers and ask the authors before sharing the files.
Use locally. Store only derived fit statistics and conclusions in the report.

## Observable and scoring

Use Fig. 1d at 0 T and Extended Data Fig. 4 at 0.05 T, the lowest measured
field in each. Treat the second as a low-field approximation to zero and
check both at 0.05 T. Both panels are at 0.33 K. Use only in_figure rows.
Interpolate each field onto a common 0.001 filling mesh. Require coverage to
±3.5 and no unsupported gap larger than 0.04. Average dμ/dn over each
0.1 interval by the trapezoid rule. Reflect hole intervals onto the electron
side and average the two responses. This assumes particle-hole symmetry.
Fit the two signs separately as a sensitivity. There are 35 folded bins.
Do not use the spacing of the original axis, gate voltages, absolute
magnitude, metadata values or magnetic oscillations to estimate the angle.

For each of 86 model points compute the chemical potential after the same
Hartree correction as ZHANG.md. Take differences divided by 0.1 on the
0.1 mesh. The density-to-filling factor is unknown. Fit an intercept and
a single nonnegative scale for each material. The scale also absorbs unit
conversion. Select the least-squares winner, with ties in ascending
(theta, epsilon, ratio) order. Quote the point estimate and frequencies
from 2,000 resamples of the seven 0.5-wide filling blocks, random seed
2026121721 and PCG64. Include all copies of a block in each resample.
Degree of fit is the residual fraction of variation about the mean.

Use the 6 K independently solved library as the primary forecast (the
lowest temperature of the existing matched pair). Although warmer than
the experiment, it is less vulnerable to under-resolution of the Fermi
window on the standard energy mesh than a nominal 0.33 K calculation.
Use the same convergence, 0.0002 filling screen and eligibility rules as
before. Also report 11.6 K independently solved, the public 11.6 K grid,
and new nominal 0.33 K sweeps with fixed mesh. The latter are a numerical
stress test: kBT is only about 0.028 meV and the standard energy step is
0.25 meV. If fewer than 20 materials qualify for a variant, label that
variant sparse. Assess all three solved temperatures with all eligible
points and on the same restricted rows per candidate. For each main winner
also evaluate the fixed response under each available temperature.

## Controls

Predict seven contiguous half-filling blocks, each once, excluding adjacent
0.1 bins from training. Re-estimate material, slope and intercept from
training bins only. Use three controls: a training mean, direct interpolation
of the measured response at kept positions (constant endpoints), and an
integer-period template from the training means at each of ten phases.
Always use the training mean if a phase is absent. Normalize out-of-fold
squared error by the sum of squares around the full response mean for
reporting only. Primary descriptive target is a reduction of at least 0.02
relative to training-mean loss on both panels. Compare against both stronger
controls whatever the result. Separately, compare the primary full-data
point angle with the published angle after locking the forecast, against
always guessing 1.05 degrees. Report each case and the mean absolute errors.

Include the uncorrected potential and the V-only subtraction as sensitivities
at 6 K. Test the estimator with an exact affine rescaling of each simulated
target, and assert that perturbing test outcomes leaves the fitted forecasts
unchanged. No adjustments of these rules or of the challenge tables after
reading reference angles.
