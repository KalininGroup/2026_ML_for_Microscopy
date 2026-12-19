# METRIX-U1 — pre-registration (written before any U1 outer evaluation)

Written: 2026-12-18 ~07:40 ICT, worktree branch `claude/metrix-u1` from frozen `5b8a26e`.
Status of outer data: EXPOSED (v1 outer results and per-ROI labels were seen earlier). Every U1 outer number is
**retrospective / exploratory**, not held-out confirmation. No U1 quantity below is fitted or selected on outer ROIs.

## Fixed before outer run
* Estimator: unchanged v1 Stage-1 fusion `f = 0.5*(bse_low + se_low_cal)`; Stage-2 (if requested) v1 `0.5*(bse_high + se_low_cal)`.
* Image sensitivity: Otsu threshold perturbed by `delta = 0.05` normalised-intensity units (both signs), polarity fixed;
  `u_sens = 0.5*(s_bse + s_se)`, `s_j = half range of fraction over {t-delta, t+delta}`.
* Detector disagreement (fraction units): `u_det = |y_bse - y_se_cal| / 2`.
* Image-only measurement half-width: `u_meas = max(u_sens, u_det)`.
* Shared-bias envelope (training only): inside each outer fold, train on one training specimen and predict the
  other (and vice versa) with the identical v1 recipe; `B = max_k |mean_k(reference - f)|` over the 2 training
  specimens. Same for the Stage-2 estimator (`B_high`).
* Reported interval-like object: `f ± (B + u_meas)`, clipped to [0,1]. Semantics: **non-probabilistic sensitivity +
  training-observed bias envelope**. Under specimen exchangeability its specimen-level rank bound is at most 2/3
  (n = 2 training specimens). Never called a confidence interval.
* Decision at tolerance tau = 5 pp (challenge tolerance, not tuned):
  ACCEPT if `B + u_meas <= tau`; else REQUEST an unacquired view v only if its training-predicted half-width
  `B_v + median_train(u_meas_v) <= tau`; else ABSTAIN with the dominant reason (`shared_bias_envelope` if `B > tau/2`
  else `measurement_sensitivity`).
* Descriptive tolerance sweep tau in {5, 10, 15, 20, 25} pp (no selection).
* Strict sequential access: Stage-1 reads only `bse_low`, `se_low` of the outer ROI. Unrequested views and outer labels
  are never read before the decision (instrumented).
* Falsification criteria (stated in advance): U1's envelope is falsified as a useful bias bound if its retrospective
  inclusion rate on outer ROIs is not higher than the image-only `u_meas` interval, or if any ROI accepted at tau has
  error > tau in a majority of tau settings.
