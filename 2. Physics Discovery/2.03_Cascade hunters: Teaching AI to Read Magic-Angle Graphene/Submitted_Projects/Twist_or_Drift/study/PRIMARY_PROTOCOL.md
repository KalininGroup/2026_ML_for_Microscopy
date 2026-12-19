# Survey to zoom, prospective simulation protocol

The initial counterfactual proposal came from Codex. Claude reviewed the design and pointed out that nearest-filling simulation and 13 distinct patterns of missing theory points might reveal the answer. This protocol was specified after inspecting development results (seed 2631711), before generating any confirmation pairs (seed 87038341). Informed choices are listed here. This is a local time-stamped analysis plan within a hackathon, with no external preregistration. The official predictions and the real-panel estimates are already fixed. None of these experiments can change either CSV.

## Question and estimands

Can a small, genuine change in twist angle be separated from an instrumental drift? How should a limited number of spectral samples be distributed? The change is 0.02 degrees, equal to a grid step. The challenge near-hit tolerance would often accept a one-step miss. This is a new, balanced binary task with a distinct endpoint.

A wide survey covers ±40 mV and ±32 V on a 161 by 65 grid. Every target observes 81 by 33 values (2,673 samples). Four fields form a factorial design. The narrow field is ±10 mV with gates from −32 to −16 V. Widening the bias spans ±40 mV. Widening the gate spans ±32 V. Each change keeps sample count fixed and reduces sampling density. All crops for a replicate use exactly the same underlying noisy spectrum. Their time, safety, resolution and experimental cost need not be equal.

For each of 86 library templates, draw independent instrument parameters for the survey and the target. For each of four paired drift regimes, keep the target material fixed or change only theta to a uniformly chosen adjacent available angle, holding epsilon and w0/w1 fixed. At an edge only one direction exists. Independent offset and lever signs are held across severities. Perturbations (V, fractional slope) are (0,0), (0.4,.01), (1,.03), (1.6,.06), relative to survey conditions. Noise innovations, chosen neighbour and instrument parameters are coupled across all eight counterfactuals of a survey. Never pass the truth to ordinary inference. The public generator adds the transport and noise nuisances. The input filling grid can reach a boundary and be clipped in the public renderer. Track boundary counts.

## Rendering and confirmation sample size

Use seed 87038341 and replicate indices starting at zero. Each renderer spans all 86 materials and the four fields. Fit with the same original 86-template library and the same conditional loss engine in all arms.

- Primary, 12 replicates. The public nearest-row forward operator with seven-node inhomogeneity averaging and the template's actual converged filling rows.
- Common, 12 replicates. Retain the 65 filling rows present for every template and use piecewise-linear interpolation between them before Gaussian averaging. This removes template-specific missing-row locations and discrete steps but deliberately blends across sharp resets, sometimes over up to 0.4 filling. It is an adverse stress, not a physical correction.
- Continuous, six replicates. Same linear rendering, keeping each template's own support. This separates the change in rendering from the support restriction.
- Curved, six replicates. Introduce a quadratic gate term of either sign and magnitude 0.08–0.14 V per squared filling in the target only.
- Noise, six replicates. Multiply three target noise terms by 2.5. Other draws unchanged.

This is 28,896 distinct paired conditions before applying the four fields and 115,584 comparisons after cropping. The same parameter grid is deliberately reused. Neither these rows nor the repetitions constitute independent materials.

## Rules and comparisons

For each material c and affine gate g, minimize projected spectral misfit over 12 broadening and mixture settings, 117 bias and tip shifts. Retain the 289 gate-conditional losses. For each hypothesis minimize the sum of log losses, floored at 1e-8, jointly over template pairs. H0 requires identical material. H1 allows only a neighbouring angle at unchanged epsilon and coupling. Positive score = optimum cost under H0 minus optimum under H1. The two surveys may share one optimized affine calibration (shared), or optimize calibration independently (free). This fixed score has no learned parameters. A nominal fixed gate, the best survey calibration locked onto both scans, single-fit angle disagreement, public nominal matcher pair scores and a library-free scan registration serve as controls.

Exploratory alternatives include marginalizing over gates and templates with uniform gate and source weights and uniform neighbour conditional on the source, effective inverse temperature 4, 16 or 64. Also evaluate a release penalty (min of shared and free + lambda per hypothesis), a logistic model of ten fitted costs, and an oracle deletion stress excluding both possible truths for each survey, including from the null fit. Exclude isolated candidates in that stress to preserve a valid neighbouring comparison. Deletion masks never depend on the target binary class. The public matcher is adapted to the observed uniform axes. Its score is the difference of the best summed nominal correlations under the hypotheses. The challenge has no official change-detection baseline. Unaligned and aligned controls remove an affine background in each spectrum.

Use two development replicates per field at seed 2631711, primary renderer only. For each evaluation family, estimate release penalty, logistic weights and cutoffs using the other 14 families. Each fold groups all theta, drift and repeat observations with one (epsilon, w0/w1) pair, regardless of condition. Choose lambda from the fixed grid in decision.py maximizing mean within-family AUC with ties to smaller lambda. Report the 95th percentile of null scores from the training set as a frozen 5% target false-alarm control (higher order statistic, strict inequality). Report the achieved rates on new seeds, plus the raw equal-cost zero cutoff. An optional selective rule abstains in the closed interval between the 95th null and 5th alternative percentiles. Cross-fitting is a performance study. It does not imply the true family is known for a new scan.

## Two co-primary endpoints

1. Free minus shared macro-AUC at the narrow field under primary rendering. A gain of 0.02 is the target effect.
2. Wider bias minus narrow bias macro-AUC with narrow gate, using the free rule on the common-support stress. A gain of 0.05 is the target effect.

The interventions were chosen after looking at development plots for nine sampling designs. Include the development comparison, including the losing designs. Replication requires the estimate to reach the target and the two-sided family-clustered 97.5% interval to exclude zero in the predicted direction. The two intervals implement a Bonferroni adjustment for two endpoints at nominal familywise 5%. The resampling is conditional and approximate with only 15 physics families. Compute AUC within each family, ties at half credit, then average the 15 AUCs equally. Resample the 15 paired family differences with replacement 20,000 times, seed 6202688, and report percentile limits and positive/negative/tied counts. Also report template-based sensitivity, pooled AUC, and a raw threshold breakdown by drift and by endpoint versus interior direction. All other contrasts are descriptive. A third, exploratory target of +0.02 macro-AUC for adaptive versus free will be reported even if missed.

Secondary tests include fresh off-grid material pairs, null changes in a matched total-spectrum QMC/IPT comparison, and data from actual spectra. These involve different physics, few or no independent reference samples, and no known binary outcome for real devices. Keep separate from both endpoints. No retuning or rescoring of the official submission is permitted.
