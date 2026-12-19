# Methods

## Twin generation (`forensics/generate.py`)
* Simulator: TEM-view at commit `54f8bba`, driven headless through the organizer's `temview_kit` (its damage-follows-simulated-time patch applied). Mode `tem`, `realistic=False`; the specimen is reset with `fresh_specimen()` and the beam is blanked for 2 s before frame 1.
* Geometry: field of view = pixel size × 112, simulated at 224², binned 2×2. Frames 2 s apart (`step(40)` of 50 ms) with the beam on throughout, as in the kit, so dose accumulates in every class.
* Nuisance randomization: defocus offset (±12.5 nm crystals and graphene; ±600 nm apoferritin), corrector on with probability 0.7 (off for apoferritin), counts per pixel ×0.6–1.5 of a random public row, stage steps N(0, σ) with σ equal to the RMS step of public logs of that specimen, total excursion ≤ 30 px, log noise 0.02 nm.
* Contrast: the binned clean image is rescaled so frame-1 contrast equals a randomly drawn real frame-1 contrast (shot-noise corrected) of the same specimen ×0.8–1.25. This uses no labels.
* Apoferritin nuisance: with probability 0.95, contrast of frames 3–5 is multiplied by U(1.33, 1.52), as measured label-free in the public inputs.
* Dose regimes: graphene beam series run at 200 kV and at exposure rates between the median and 1.2× the maximum of the public 200 kV rows. Non-beam graphene runs at 80 kV (public 80 kV range, lower half) or at 200 kV well below the public rates. Apoferritin beam series use the upper half of the public rates, and non-beam series the lower half. Crystals and MOF are drawn log-uniformly over 0.8× to 1.2× of the public range. Allowed classes per specimen follow the kit README (MOF is beam only; Au, Si and SrTiO₃ are never beam).
* Instrument mechanisms, one per series, with onset frame drawn uniformly from 2–5:
  - focus step of ±4–20 nm (±150–600 nm for apoferritin);
  - astigmatism A1 of 2–12 nm (80–400 nm for apoferritin) at a random angle;
  - unlogged drift of 1–4 px per interval from onset;
  - 4–29 hot pixels at gain 3–12 that persist;
  - a column gain change of ±12–60% that persists.
* Seeds 11–14: 420 series each, all specimens (apoferritin from these seeds is discarded). Seeds 21–24: 540 apoferritin series with the nuisance. Total 1,836.

## Evidence and features
`engine_v2.measure` (unchanged from v2; see `docs/v2/METHODS_v2.md`) returns, for every pair i<j, a shot-noise-corrected normalized discrepancy after local and wide registration, plus per-frame detector outliers, column deviation and shot-corrected band powers. `features.vector` condenses these into 27 named quantities. `common.rule` adds the v2 decision and reason, with its apoferritin reference recalibrated on twin controls rather than labels.

## Models and evaluation
* Logistic regression (standardized, C = 0.3, balanced class weights). The decision tree uses depth 4 with at least 15 samples per leaf.
* Twin score: stratified five-fold CV. Held-out score: fit on all twin series, then predict the 30 labeled series once.
* Label-inclusion check: the labels would join training only if leave-one-out on the 30 cases beat the twin-only fit. They did not. This check itself uses development outcomes.
* Twin cross-validation folds are grouped by series, and the v2 rule reference is recalibrated inside each training fold. Conformal sets use a separate split: reference and classifier come from the proper-training part, and the threshold is the exact rank ceil((n+1)(1−α)) of the calibration scores.
* Kind and onset are also scored jointly with the origin call (`final.json` → `bonus.joint`).
* Conformal sets: split conformal with the LAC score, using a 70/30 split of twin series and α = 0.05.
* Kind and onset: separate logistic models on twin instrument series, five-fold CV.

## Label-use record (chronological)
1. v2 (earlier): rule thresholds and the apoferritin reference were designed on the 30 development cases. v3 uses the v2 verdict and reason as inputs; the reference is recalibrated on twin controls.
2. Generator v1 (beam blanked between frames, default contrast) gave 21/30 on the development cases. We then checked label-free input statistics (contrast, stage steps, apoferritin jump) and also compared twin and development feature distributions by class, which uses labels. That led to generator v2.
3. The label-inclusion check (above) looked at development outcomes; the labels were not added.
4. The unlabeled test inputs contributed label-free statistics to the generator (`real_input_stats.json`, apoferritin jump).
5. After a first independent audit: corrections to claims, uncertainty export, fold-local calibration and the software fixes. The 60 predictions did not change.
6. After a second independent audit: retrospective alarm replay, a suggested check on every row, narrower wording. The 60 predictions did not change.

The 30-case results are therefore a development evaluation of a twin-fitted model, not an independent test.

## Alarm replay and review checks
* `alarms.py` refits the origin model in 5-fold CV and scores each twin series on growing frame prefixes (frames 1–2, 1–3, …). It reports the first prefix called instrument relative to the true onset, and false alerts on sample and beam series under three policies (first call, two consecutive calls, full series only). This is a retrospective replay on simulated data, not a real-time test.
* `final.py` writes a suggested check on every row. Rivals are the conformal set, a low-margin runner-up and a disagreeing rule verdict, minus the predicted origin. Flagged rows get a pairwise discriminating check; unflagged rows get a check that confirms the predicted origin.

## Known fidelity gap
The injected apoferritin contrast gain matches the size of the released F2→F3 jump. It does not match its spectral shape. The released median change in log(H/L) is +0.83, but our twin gives −0.14 (see `outputs/fidelity.json`). Whether this gap causes the apoferritin errors is unresolved.
