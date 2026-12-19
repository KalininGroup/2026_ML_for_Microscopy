# Methodology
All metrics work for 2D and 3D masks. Variants of one ROI are scored against each other and against the image.

| Group | Metrics (direction) | Rationale / caveat |
|---|---|---|
| agreement | consensus Dice (+), mean pairwise Dice (+), symmetric boundary distance (-) | Consensus of the other variants; shared systematic errors are invisible. |
| boundary | edge score (+), gradient percentile at boundary (+) | Boundary vs the same boundary shifted +/-2 voxels: does it sit on a gradient maximum? Smoothness alone is never rewarded. |
| structure | small-object fraction (-), hole fraction (-), roughness (-) | Weak, dataset-dependent plausibility cues; **can mislead** (see results). |
| spatial | label speckle (-) | Label noise against 3-neighbourhood majority. |
| anomaly | patch anomaly score (-) | Isolation Forest (default) on patch features, fitted per ROI across variants; LOF/robust/ensemble selectable. |

Scoring: each metric is robust-z-scored against the dataset (median/MAD), clipped at +/-3 and mapped to 0-100;
metrics are averaged within group first (no double counting), groups combined by weights; missing metrics are
skipped and weights renormalised. Rank uncertainty: 500 Dirichlet perturbations of group weights give rank 5-95%
interval and P(best). Explanations: each group's weighted deviation from the ROI's other variants.
Triage categories and ROI review priority are **heuristics** (thresholds 40/60; mean percentile of disagreement,
low best score, rank-interval width, max anomaly) and should be checked against GT before being trusted.

Validation (evaluation-only code): Dice, IoU, precision, recall, boundary F1 (2 px), Hausdorff-95; per-ROI Spearman,
Kendall, pairwise accuracy, regret, top-1 hit; bootstrap CIs over ROIs; single-group, leave-one-group-out and random
baselines; weight-perturbation sensitivity; leave-one-ROI-out weight calibration; disagreement-vs-error AUROC;
anomaly detector comparison against patch error.

## Limitations
- Not run on any real challenge data (download blocked). No claim is made about real performance.
- Dataset-specific features (e.g. vesicle size priors, missing-wedge awareness) are **not implemented**; Feature 4 and
  cross-dataset generalisation (Feature 5) are untested.
- Equal default weights are priors; on synthetic data they were poor (below).
