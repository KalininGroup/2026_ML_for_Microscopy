# Can a chemical-potential calibration tell two devices apart?

Follow-up, 17 December 2026 UTC. This is supplementary research for
MIC Hackathon 3. No change to either competition CSV. All four STM
reference labels and the Zhang result are known. Before this plan we
read the Xiao release note and metadata, including array sizes, ranges
and both angles in the filenames. No numerical array from either
Xiao/Zondiner panel has yet been opened. This is a label-aware transfer
check with a previously specified estimator. It is not a blind test.

J. Xiao et al., Nature 653, 68–75 (2026), DOI 10.1038/s41586-026-10378-x.
U. Zondiner et al., Nature 582, 203–208 (2020), DOI 10.1038/s41586-020-2373-y.
Measurements provided with permission by J. Xiao and S. Ilani, Weizmann
Institute, for this hackathon. Use only locally authorised copies of the
two chemical potential files. No redistribution of the files, values,
plots or reconstructions of the measurements. Publish the code and
aggregate performance statistics. No other Xiao files are needed.

## Primary predictions

Use only mu_meV against the supplied nu coordinate. Specifically exclude
the density n_cm2 and any inference from its ratio to filling. The
conversion to filling may already depend on an external estimate of the
angle. Read each trace in isolation, hide its name and interpolate to
the same 36 points between 0 and 3.5 in increments of 0.1. Reject missing
coverage, nonfinite values or gaps greater than 0.1 on that support.
If needed, take the mean at exactly duplicated coordinates. Centre on
the value at zero. Pass just the resulting 35-vector to the fitter.
Do not use the original number of samples, scan boundaries, temperature,
or file name in estimation.

Apply exactly the Zhang estimator in holdout/response.py on previously
calculated, independently CPU-replayed LMF spectra at 11.6 K. First use the
86 original coordinates; then allow all 60 additional coordinates of
extension/EXPERIMENT.md on the same numerical footing. Use that pre-existing
symmetric expansion as primary, including both ends in full even though
the two labels are already public. The only parameter selection rule is
minimum RMSE in meV for the Hartree-corrected potential relative to zero
filling. No per-trace vertical scaling, lever correction or rotation in the
primary rule. Share no information between the two curves. Keep all source
and coverage failures visible. Exclude candidates on the unchanged criteria
of holdout/response.py.

A positive test requires both errors within 0.02 degrees, strictly lower
mean absolute error than constant 1.05 degrees and lower error on each
of the two panels than the constant. Require a second condition for
predictive support: seven buffered holdouts must beat the best of the
four empirical controls of ZHANG.md by at least 5% in RMSE on each trace.
Report the difference of the two inferred angles in either case. Two
devices cannot support population claims. Also show whether the inferred
angle orders the two devices correctly, as a diagnostic only.

## Sensitivities

Repeat the primary estimator on the old interior-only grids at 6 K and
11.6 K. Independently run all 60 outer points at 6 K with the same solver
and CPU checks as THERMAL.md. Report results on all eligible points and
the coordinate intersection between the two temperatures. The temperature
of each supplied compressibility curve is not separately specified in
the metadata. These are model settings, not measured temperatures.
Repeat on the stricter support of holdout/response.py, the reflected
negative-filling response, the odd part (average of both), and a
nonnegative gain with free intercept. On the primary support draw 2,000
block samples of the seven 0.5 units (seed 912661) with replacement and
report angle frequencies. Never choose a method based on its agreement
with the two named labels. Check leave-block prediction against a literal
fit and exact identity on simulated curves. Sensitivities cannot replace
the primary comparison.
