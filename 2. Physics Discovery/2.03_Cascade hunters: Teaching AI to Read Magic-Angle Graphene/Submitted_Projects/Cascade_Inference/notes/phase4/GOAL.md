Execute Phase 4 of Cascade Hunters as the lead research
agent on the main cascade-inference checkout.

I explicitly authorize a separate real experimental
investigation covering official Tasks 1 and 3.

Read AGENTS.md, README.md, docs/protocol.md, all four
research reports, the Phase 2 audit and report, Phase 3
handoff, official challenge documentation and dataset
documentation, respecting experimental blinding.

Create and commit the Phase 4 research plan before fitting.
As lead, establish any required assignment documentation.

OBJECTIVE

Investigate whether our independently developed inference
methods can explain real experimental electronic cascades
in magic-angle twisted bilayer graphene.

TASK 1 — PHYSICAL COMPARISON

- Compare experimental and theoretical cascade features.
- Investigate pinned-window widths, reset positions,
  branch energies, asymmetry and spectral structure.
- Identify where theory succeeds and fails.
- Compare IPT against available CT-QMC references to
  characterize solver-dependent systematic errors.

TASK 3 — REAL PARAMETER INFERENCE

- Prioritize Wong 2020 and Oh 2021, including their
  same-device consistency comparison.
- Extend to Choi and other compatible experimental
  measurements where scientifically defensible.
- Do not force incompatible measurement modalities
  through an STM inference pipeline.
- Investigate A1 calibration-aware matching, A3 physical
  features and frozen A4 inference where applicable.
- Assess parameter identifiability, competing solutions,
  calibration sensitivity and distribution shift.
- Explain which physical observables drive each fit.
- Assess whether solver bias compromises interpretation
  of inferred dielectric screening.

SCIENTIFIC INTEGRITY

Implement genuine blind experimental inference.

Separate data preparation from fitting. Programmatically
strip source identifiers, measured angles, published fits,
metadata and answer-bearing information before inference.
Do not expose measured angles to your own reasoning
context before freezing the experimental predictions.

Predeclare fitting and preprocessing decisions.
Freeze and hash all experimental predictions before
revealing published angles or device associations.
Only then compare against published measurements.

If prior exposure compromises blinding, disclose it.

Never tune against published values. Report disagreement,
ambiguity and failure honestly. Distinguish model-grid
estimates from experimentally established parameters.
Do not manufacture uncertainty or claim calibrated
confidence without evidence.

Preserve the frozen A4 submission pipeline completely.
Do not rerun blind inference, access the spent holdout,
retrain existing candidates, or change historical results.

DELIVERABLES

- Reproducible experimental analysis code and tests.
- Experimental parameter estimates and limitations.
- Theory-versus-experiment comparison figures.
- Same-device consistency analysis.
- IPT-versus-QMC investigation.
- Scientific report with physical interpretation.
- Three presentation-ready figures where supported.
- A concise presentation slide summary.
- A short experimental paragraph suitable for the
  official submission.
- Clear recommendations for future research.

Respect dataset redistribution restrictions.

Prioritize scientifically defensible results within
75 minutes of wall-clock time. Skip expensive new solver
calculations unless clearly feasible within this budget.

Commit reviewed deliverables locally. Do not push,
publish, submit or modify repository visibility.

Begin immediately and work autonomously until completion
or a genuine scientific or technical blocker.
