# A held-aside chemical-potential check

17 December 2026 UTC. This is supplementary research after sealing the challenge CSVs. No change to those forecasts or to work already completed on spectroscopy. Before this plan, we checked the filename, method, dimensions, data range, temperatures, units and availability of the chemical-potential series. The published numerical twist and its note are withheld during selection. This is a local label holdout, never a claim of independent preregistration. The chemical-potential response is from a different technique. Do not equate planar conductance with local tunnelling density of states.

## Prediction before opening the label

Use only the supplied 86 positive-filling LMF IPT solutions at 11.6 K. Use the closest of the challenge-assigned temperatures, 11.46 K, in Zhang Fig. 2c. Temperatures inferred from a colour legend are approximate. Interpolate the measured curve to 0,0.1,...,3.5. Remove the value at zero in both measured and theoretical curves. Use the scalar Hartree convention in the upstream thf.mean_field_terms (lmf) and the capacitive subtraction of Rai et al., arXiv:2309.08529, Supplement, Eq. 97, applied here to the averaged W in LMF. With per-flavour f occupancy n_f, define

    f = 8(n_f-0.5),  c = nu_exact-f
    mu_el = mu_solver - WAV f - V c.

This is a theory convention with no measured capacitance correction fitted to these data. Check it against the c-orbital Hartree term and density matrix in our saved solver states, and state the residuals. Use supplied converged states after a final filling tolerance <0.0002. Apply the same eligibility screen as EXPERIMENT.md (zero, reach ≥3.5, ≥34 points, maximum internal gap 0.3 intersecting the interval, also report ≥38 and 0.2). Interpolate curves linearly to nominal fillings, including across permitted gaps. No extrapolation. Compare by unweighted RMSE in meV on the 35 positive points. The single lowest error, then lexical name on exact ties, gives the primary point forecast of all three parameters. Report top five, profile by angle, margin to a different angle and range of fold estimates. Seal a dated checksum before opening the reference. No refit.

## Falsification

Repeat model selection separately without the tested half-filling interval (five consecutive positive grid points) and its immediately adjacent point on either side. Predict those five points and pool all seven test folds by mean square error. The common zero datum is always available. Baselines fitted on each training split are the mean slope through zero, a cubic through zero, a continuous piecewise linear function through zero with knots at 1, 2 and 3, and a constant (unweighted mean of the training responses). As a model control constrain theta to 1.04 or 1.06, the neighbours of 1.05. A predictive physics win requires pooled RMSE at least 5% below the best of the four empirical baselines. Judge the primary absolute measured twist error separately against a fixed 1.05 degree guess. Neither benchmark can be inferred from fitting loss alone. Report the two independently and retain adverse results. Folds from a single device are dependent.

Report sensitivity before reading the reference to (a) strict eligibility, (b) no subtraction, (c) V times total filling, (d) WAV times total filling, (e) positive gain and additive offset, and (f) each assigned measured temperature against the unchanged 11.6 K grid. The last is a stability diagnostic. Do not use any of these to replace the primary.

## Secondary paired-temperature prediction

After the 172 new sweeps have finished and their states are checked on CPU, pair 6 K and 11.6 K on common eligible materials. Repeat matched, swapped and common-row fits at assigned 5.76 K and 11.46 K on the same support. Predict the warm minus cool anchored chemical potential from the matched difference, its negative, and zero. Primary transfer chooses the same parameters from only the cold curve and evaluates the difference without fitting to the warm response. Report the analogous reverse prediction. Include buffered validation of the difference itself against the four empirical baselines. Do not declare statistical significance across a pair of temperatures. This later comparison is exploratory and cannot retroactively qualify the earlier forecast.
