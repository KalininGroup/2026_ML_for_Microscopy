# What the fits measure

A gate-dependent tunnelling spectrum changes with both the material and the instrument. A change in the horizontal axis can move the apparent reset position. A narrow bias window can hide one of two competing peaks. We first ask if these effects can be separated under a specified simulator. Then we ask whether the same inverse problem is identifiable on the measured devices.

## 1. Cascade observables

The [feature extractor](src/chreal/features.py) bins the filling axis at intervals of 0.1. Within the selected energy window, a Gaussian-smoothed ridge traces the maximum, with a parabolic sub-pixel correction where possible.

| Observable | Principal definition | Failure mode |
| --- | --- | --- |
| Pinned width | Total span of interior bins with the ridge within 4 meV of zero | Removing a stronger side peak from the view can create apparent pinning. |
| Last pinned bin | Last eligible position inside an integer interval | A window with no detected pinned peak has no last bin. |
| Largest switch | Position of the largest change of the selected ridge | Two branches can exchange height without one branch moving that far. |
| Side energy | Strongest interior local maximum beyond 6 meV from zero | A peak at the energy boundary can be truncated. |
| Peak set | One-to-one matching of interior maxima of the same sign within a fixed tolerance | Precision and recall expose unmatched peaks that an error on matched peaks can hide. |

At the common reference setting we compare the approximate iterative perturbation theory (IPT) solver with continuous-time quantum Monte Carlo (CT-QMC). The working material match is conditional. The supplied reference files do not independently establish every model parameter. See [measurements](results/real/features.json), [interior checks](landmarks/interior.py) and [matching](landmarks/peak_sets.py).

## 2. Scored inverse problem

Use all 86 candidate cascades. The instrument profile is unknown. The estimator explores a measured gate map of the form Vg = V₀ + dν + aν², a shifted energy axis, orbital weights and broadening. An initial search over filling indices is followed by local refinement using the forward model. The forward calculation uses the public generator assumptions, including its finite filling support. Access to the correct library is crucial.

For each material and each of four instrument profiles let C be the minimized weighted residual sum, m the smallest of these costs and N the number of pixels. Form a working weight by summing exp[−(C−m)/(2τ)] across profiles, where τ = 100 max(m, 10⁻¹²)/N. The residual inflation permits correlated errors. Normalize the material weights to sum to one. For each permissible prediction, sum weights over the official near-hit region. Small preference terms choose exact matches and shorter grid distances in near ties. The decision rule and uncertainty scale floors are in [posterior.py](src/chid/posterior.py).

The weighted score is (easy near rate + 2 × medium near rate + 3 × hard near rate) / 6 for balanced levels. The original arrays, fitted profile parameters and raw image pixels are never needed by the offline verifier. [Development and stress results](results/metrics.json), [first audit](audit/audit.json), [second audit](audit/confirm.json), [current split inventory](audit/latest_test.json).

### What is independent?

The development set is labelled. Simulation tuning and hold-out use distinct seeds. The audit schedules balance every combination of 86 materials, four instrument profiles and three levels. A second audit changes the seed. Neither audit supplies an independent physical model. We also evaluate a learned predictor, removal of the gate correction, and removal of the true template. The small v1.1 preference adjustment followed the first audit. Both versions gave the same decisions on those 1,032 items. The agreement analysis on the secret split is post hoc and carries no hidden labels.

## 3. Masked real-spectrum fit

Each panel retains columns within 3.5 of nominal neutrality in filling units and biases within ±60 mV or the available range. The candidate measurement operator is less constrained than in the synthetic problem. For one column let P remove the best affine function of bias. With observed y and template t we use

~~~text
r = dot(Py, Pt) / (norm(Py) norm(Pt))
loss = 1 − max(r, 0)²
~~~

This is the fraction of residual variation after fitting a nonnegative amplitude and a linear background, so the scale and offset can vary by gate column. Minimize the mean loss over the retained columns. The instrument settings are shared across columns. A simultaneous device fit shares the material across scans and fits each scan's instrument separately.

| Factor | Choices |
| --- | --- |
| Energy blur and orbital weight | 4 × 3 |
| Bias offset and tip-induced energy slope | 13 × 9 |
| Neutrality offset and gate conversion | 17 × 17 |
| Instruments per material and panel | 405,756 |

The primary estimate averages the selected materials across 2,000 filling-block resamples of width 0.25 using 32 retained configurations per candidate. Its reported scale combines block spread and the leave-one-material-out RMS error in quadrature. The dielectric estimate carries a further solver discrepancy from the matched control. These are heuristic sensitivities. The measured-data compatibility calculation in [rank](results/rank/summary.json) asks whether *any* candidate under either declared nuisance law can explain the residual magnitude. Its rank calibration is conditional on the simulation model and the nuisance laws.

[Estimation protocol](results/real/PREREG_REAL.md) · [Masked fit](results/real/blind_fit.json) · [Published-angle comparison](results/real/measured_comparison.json) · [Sensitivity analysis](results/real/sensitivity.json)

### Which features drive the fit?

We refit the complete material and nuisance grid for all subsets of four regions defined by proximity to integer filling and zero bias. For each subset compare the best material at the full-data winning angle with the best at any other angle. Average marginal changes over all orders of adding regions. The signed Shapley values sum to the full margin. Repeating the fit with each subset matters because new competitors can become optimal. See the [regional definitions](evidence/ATTRIBUTION.md) and [output](results/allocation/summary.json).

A second experiment marks strips around actual peaks. Its fixed background contains all pixels outside the three strips. At each subset the photometric coefficients are refitted using only retained pixels, keeping the full-column energy denominator fixed. In Oh the pinned features change the joint winner. In Wong the survey depends on the side peaks, but the paired estimate is less sensitive. The [peak masks](evidence/PEAKS.md) and [all subset results](results/stripes/summary.json) include changes in all three material parameters and the shifted-mask control. Both attribution studies condition on observed peaks or the known full-data preference. They are explanatory diagnostics.

## 4. A measurement-design benchmark

An observation pair consists of a wide survey and a target at the same or a neighbouring angle. A positive means a step of 0.02° with the other material parameters held fixed. The two outcomes reuse the same draws of the instrumental perturbations. Four fields have identical pixel counts. We vary bias coverage and gate coverage separately.

- Compare a common-gate fit with separate instrument calibrations. Profile both the no-change and the permitted-change hypotheses. A high difference of profiled log scores favours change.
- Repeat on a common filling grid to probe sensitivity to the native simulation grid. Other tests change sampling, curvature and noise. The initial paired comparison has 15 material families. A family groups a dielectric constant and tunnelling ratio, across angles and repeated instrument draws.
- Fit a direct image registration without a material catalogue. Its residual can detect a change but cannot generally identify the cause. The intermediate-angle evaluation uses 11 reserved parameter families. AUC is averaged *within* family before averaging families. Pooled error rates at a fixed cut answer a separate question.

An exact-pixel control retains the original measured pixels while the candidate is refit on each of 196 overlapping windows. It uses a noiseless CT-QMC reference and two matched IPT controls. The 196 decisions are correlated consequences of one spectrum for each source. [Primary protocol](study/PRIMARY_PROTOCOL.md) · [Window protocol](study/MATCHED_CROPS.md) · [Window decisions](results/pairs/windows.json) · [Held-out controls](results/intermediate/confirm_endpoints.json).

## 5. Identifying the parameter that changed

The [single-intervention study](specificity/PROTOCOL.md) tests whether registration still works against changes in dielectric constant and tunnelling ratio. With a fixed viewing budget we compare the paired neural detector, a target-only network, a mismatched survey, learned controls and a physical likelihood search along permitted transitions.

The [mixed study](specificity/MIXED.md) generates all eight combinations of the three binary changes. Training uses 60 points, development 48 intermediate solutions and evaluation 48 newly solved points, with distinct source coordinates across stages. The angular score pools logits for the four combinations with an angle step against the four without. The primary metric averages the three conditional AUCs where another material parameter changes, then averages over families. The [full score table](results/simultaneous/test/results.json) includes false positive and true positive rates. A threshold selected on a mixture can fail on an individual condition.

The follow-up [risk protocol](risk/PLAN.md) explicitly reassigns the first test catalogue to calibration, then freezes a conservative threshold before evaluating two further catalogues. The [change of simulator](risk/FIELDS.md) instead reuses familiar coordinates and changes the equations. Passing one test cannot establish performance on another population.

## 6. Numerical controls

The GPU lattice calculation exploits the two-valley structure of the symmetric model. For the scalar Hartree approximation the projected Green function can be evaluated with small block inversions. We leave the nonlinear update and physical parameters in the upstream solver. Each converged result is checked against an independent CPU calculation at its *saved* self-energy, density and chemical potential. Fixed-input agreement leaves open sensitivity of a full trajectory to precision and initialization.

We report early termination and convergence flags. The supplementary sweeps separately drop a nominal filling when its absolute error reaches 0.0002. For fitting, the basic support rule requires filling zero, coverage to 3.5, at least 34 nonnegative rows and gaps no larger than 0.3 before reaching 3.5. The stricter rule uses 38 rows and 0.2 gaps. Comparisons requiring matched support use only common valid rows. See [boundary study](extension/EXPERIMENT.md), [results](results/solver/boundary.json) and [matched temperatures](results/temperature/thermal_measured.json).

The independent shape test, thermodynamic response, rebinning checks, and opposite directions of numerical continuation all address different possible failures. A reduction in distance to a reference simulation does not establish a correct twist angle. The [reproduction guide](REPRODUCE.md) maps the code to the experiments, and [NOTICE.md](NOTICE.md) gives input sources, modifications, and the limits of the masked estimates.

## A false alarm target at a fixed sensitivity

Three simulated interaction fields and four combinations of competing changes give twelve comparisons. Each uses a negative and a positive example that differ in whether the twist changed. Keep all four instrument drift levels. Average within each family of initial dielectric constant and tunnelling ratio, then average the twelve family rates. Give every family the same weight. Evaluate the original and the uniformly spaced grid separately, under each of two noise levels.

The first scan estimates the probability of HF2. The final score mixes a detector trained on that field with a detector trained on all three. For each of twelve calibration cells compute a family-weighted quantile of negative scores. Group the four HF2 cutoffs together and the eight others together. At inference choose the largest cutoff in the first group when the estimated probability is at least one half. Otherwise choose the largest in the second group. Alarm strictly above that cutoff. Calibration estimates quantiles within the true fields. Inference uses only the measured pair. Mistakes by the field classifier can therefore still affect the false-alarm rate.

[Initial calibration](risk/NOISY.md) used the 96th percentile. A failure on fresh acquisitions motivated a separate [97.5th-percentile test](limit/README.md) with its own fixed policy, new acquisition seed and explicit single-threshold comparison. Rates are conditional on these known simulated fields, these materials and these changes. Applying a different direction of numerical continuation is a separate [transfer study](risk/MIXPATH.md).
