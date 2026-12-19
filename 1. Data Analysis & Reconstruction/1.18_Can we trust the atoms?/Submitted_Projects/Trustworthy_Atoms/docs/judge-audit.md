# End-to-end judging audit

## What was rerun

The offline fixture and the checksum-verified ParticleLocSeg experimental
source were prepared in fresh directories. Both produced a standalone HTML
report with working relative artifact links. All refined predictions from
the experimental report were rescored through the participant CLI and
reproduced the reported metrics exactly. The MoS₂ low-loss replay matched
the committed per-frame results for both selected detector variants. The
separate figure entry point was also exercised. All 108 tests passed. The
built wheel was installed into a temporary environment and its console
command generated the demo report outside the checkout using existing
dependencies.

| ParticleLocSeg experimental readout | Test views | Pooled F1 | Matched | Unmatched predictions | Missed references | Mean error (px) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 10 | 0.9436 | 677 | 56 | 25 | 0.4103 |
| Gaussian | 10 | 0.9274 | 651 | 51 | 51 | 0.2609 |
| Raw-seeded refinement | 10 | 0.9436 | 677 | 56 | 25 | 0.2808 |

The smaller Gaussian error is measured over its own set of 651 matches.
The raw and refined comparison uses the same 677 reference columns. None
of the ten refined originals fell below F1 0.8. Under artificial
perturbations, 59 of 80 variants did. The stress variants reuse the ten
source images and do not provide 80 independent acquisitions.

## Corrected defects

- Dataset preparation now stages and validates its output before publishing
  the directory. A failed import can be retried without partial output or
  mutation of caller-supplied sample dictionaries.
- Manifest loading rejects duplicate image IDs, reused or missing sample
  files, invalid splits and out-of-bounds sample coordinates before they can
  distort the evaluation. Existing group and path-containment checks remain.
- The prediction evaluator reports invalid CSV headers and incomplete rows
  explicitly. Localization counts now use the same normalized coordinate
  shape as the one-to-one matcher, and malformed coordinate matrices fail
  rather than being silently reinterpreted.
- The stress audit evaluates the unchanged source image for its original
  control. Normalization still applies to the perturbations. The reproduced
  ParticleLocSeg headline metrics and perturbed failure count were unchanged.
- The MoS₂ API enables prerequisite stages itself, consistently with both
  command-line wrappers. The report now links to the baseline comparison
  plot. Pillow is declared as a direct dependency.

## Score

| Criterion | Score | Evidence and remaining gap |
| --- | ---: | --- |
| Scientific question and experimental design | 23/25 | Clear controls and separation of detection and localization. The primary panel contains ten views and uses approximate references. |
| Localization and failure analysis | 17/20 | The paired error reduction reproduces exactly. Stress results and MoS₂ misses expose the detector's limits. |
| Confidence and transfer | 14/20 | Risk–coverage and independent-acquisition experiments make errors visible. A threshold reliable across microscopes and materials has not been demonstrated. |
| Reproducibility and software | 13/20 | CPU CLI, exact rescoring and regression tests pass. Optional research pipelines still depend on external data archives and are only partly covered end to end. |
| Communication and usability | 13/15 | A portable report links overlays and evidence. The headline report and optional experiments still require reading separate documents. |
| **Total** | **80/100** | **Strong hackathon prototype with limited external validation.** |

The core-loss MoS₂ cohort has model-generated labels and was used for rule
selection. Its latest pooled recall is 0.4631. The 97 still-excluded
candidates are a subset of the missed references, not the total missed
count. Evidence for the external acquisition does not establish a recall
gain with an exhaustive expert reference. [MoS₂ audit](mos2-recall.md)
