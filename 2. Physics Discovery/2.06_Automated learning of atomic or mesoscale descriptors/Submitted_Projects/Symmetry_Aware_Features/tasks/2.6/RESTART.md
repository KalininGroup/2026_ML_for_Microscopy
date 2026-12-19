# 2.6 · Learn image descriptors that distinguish physical regimes under changed interactions

Prepared 17 December 2026 for a later T3 launch on **Karla · personal Codex · Astra 6.2 · High reasoning · Fast service**. Fabijan delegated the scope choices below during batch preparation. [Batch instructions](../../shared/FABIJAN_PREPARED_2026-12-17.md)

## Organizer question and inputs

The original problem supplies Ising simulations and a reference notebook. Rama’s task-channel update announces a revised notebook with a spatiotemporal extension. The numbered thread did not supply its exact file link. Recover that revision and identify its input layout before making claims about time.

[Organizer problem pool](../../shared/brief/problems.md) · [Organizer source](https://github.com/pycroscopy/IMC21-Workshop/blob/main/notebooks/13_00_Knowledge_Extraction_FeSeTe.ipynb) · [Supporting release](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/2.%20Physics%20Discovery/2.6_Automated%20learning%20of%20atomic%20or%20mesoscale%20descriptors) · [Task Slack](https://mic-hackathon.slack.com/archives/C0CS806J5GB/p1797357127265149)

## Earlier work and team restrictions

Historical work used a team 32 × 32 generator. On synthetic group C the learned linear rule made 466 errors versus 549 for radial and 368 for an older learned rule. Negative-interaction transfer and middle temperatures remained difficult. A later Slavica run used 24 starts and 80 minutes. None establishes performance on the organizer’s extension. [Prior evidence and code](RESULTS.md)

## Decisions for the worker

Prioritize the spatial benchmark on organizer inputs and organizer-provided simulation code. Pursue the confirmed spatiotemporal extension when its data or documented generator can be identified. Expose unresolved access and preserve historic local scores separately.

Fit a genuinely learned descriptor alongside radial, energy and correlation controls. Group splits by independent seed or realization across temperature and interaction strength, including positive and negative next-neighbor interactions. Measure distinguishability, transfer errors, runtime and sensitivity to rotations and translations. Compare learned invariance with imposed augmentation. Reserve simulator parameters for evaluation labels. For time series, preserve time order within each realization and compare to the spatial-only procedure.

## First review and final deliverable

Show a pair of visually similar regimes that the descriptor separates or confuses, with the matched textbook result, symmetry checks and runtime. Deliver an extractor, pinned generator or manifest, per-regime scores and a separate status/result for the extension.

Load be-delusional and use Hillclimb on the organizer outcome. Compare to the fixed baseline and independently replay frozen outputs on untouched cases where available. If all cases have prior exposure, report it. The first review is a progress update. Continue through the agreed deliverable.
