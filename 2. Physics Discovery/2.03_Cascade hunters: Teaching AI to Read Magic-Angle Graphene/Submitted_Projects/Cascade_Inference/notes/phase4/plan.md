# Phase 4 lead research plan

The user authorized [this assignment](GOAL.md) on 2026-12-17 at 21:45 UTC. Lead on
`main`, base `ca6fcd3a7e34149b7dd669f27f21a0db5a8ad178`. The lead created a
regular root handoff and archived it verbatim. New work lives only under
`{approaches,configs,notes,results/curated,figures/curated}/phase4` plus ignored
local runs and scratch. No changes to prior pipelines, outputs, pins, data,
evaluation or submission. No publication. Stop by 23:00:07 UTC or earlier at
45 minutes cumulative compute, 30 minutes per prediction job, two logical CPUs,
one job at a time, single-thread BLAS, 6 GiB RAM or 8 GiB additional storage.
Use local env.sh and .venv, no dependencies, new solver runs or retraining.

## Sources and scope

Read the [protocol](../../docs/protocol.md), project README, A1–A4 reports,
[Phase 2 audit](../phase2/audit.md), [confirmation](../phase2/report.md) and
[Phase 3 handoff](../phase3/handoff.md). Use the pinned starter
`8939a6f1ddae4e637b2b1c8d1a9452294f72674d` and dataset
`1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`. Reviewed the public challenge,
submission instructions, dataset card and source documentation with numeric
and device information filtered upstream of display. Defer withheld details
until sealing. The request itself names the Wong–Oh consistency question.
The source names, panel modalities and prior synthetic work, including the
nominal Wong grid and A3's published-in-repo qualitative QMC check, are known.
No measured experimental angle or published parameter fit was consulted.
This is prospective blinding of fits, not a claim of ignorance of the literature.

## Sequence and stopping rules

1. Commit this plan and assignment. Independently prepare the broad local STM
   panels identified by instrument type alone. Use both Wong Fig. 1c scans,
   Oh Fig. 1c and Choi Fig. 4a. Exclude the Oh narrow gap view and Wong AB
   and field panels from parameter fitting because their coverage, site or
   field differs from the intended local zero-field cascade approximation.
   Exclude planar and momentum-selective tunnelling, optical, thermodynamic
   and SET measurements. No alternate forward laws for these probes.
   Load only bias (mV), gate (V) and differential signal by allowlist from
   NPZ, never the metadata-aware loader. Validate shape and monotonic axes,
   sort physically, reject duplicates or nonfinite maps. Write fresh numeric
   arrays in random order with a private association file. Do not display
   any mapping, published calibration, spectrum or metadata. Inspect only
   unlinked ranges, spacings, shapes, signal sign and scale for feasibility,
   and theory formats. No feature extraction or model scores in this step.
2. Commit a numerical addendum after that instrument inventory and **before**
   extracting features, estimating calibration or fitting. Specify support,
   sign handling, gate bounds, sensitivities, feature definitions, objectives,
   ties, tests, controls and reported diagnostics. Use isolated inference
   over one stripped map at a time and fixed theory or frozen products only.
   Use the canonical restricted worker for unchanged candidates where supported.
   The canonical split runner has no real mode. Record the real study separately
   following its outside-runner rules. Run one fixed matrix, zero tuning looks,
   no selection by fit to published values. Preserve failures and log technical
   repairs before proceeding. Use no dev, holdout or official test material.
3. Freeze all experimental parameters, alternatives, diagnostics and exclusions
   together. Record code SHA, pins, input and output digests and run ID in a
   local commit **before** allowing an association or angle comparison.
   No fits, added experimental variants or model choices after disclosure.
   Reveal only to compare results, examine limitations and write up.
4. Compare local, filling-dependent QMC to IPT, including explicit checks
   of projection, phase, strain, temperature, resolution and parameter
   provenance. No identification of a pure solver effect without controlled
   pairs. Make local figures from derived summaries, retain only reviewed
   aggregates, interpretations, citations and reproducible code in Git.
   Preserve maps, individual prediction records and association keys privately.

## Hypotheses

- Relative to fixed gate calibration, A1-style profiling may improve agreement
  but permit competing triples. Check instability to nuisance assumptions,
  structured residuals, and differences between electron and hole sides.
- A3 energies may distinguish interaction scales where reset geometry is
  ambiguous. Test landmark availability and departures from the grid.
  An unresolved landmark is missing evidence. Frozen A4 can make a sharp
  classification far from synthetic training support. Quantify that shift.
- Repeated scans might agree within the grid spacing. Report coordinate
  differences, competing solutions and signed angle discrepancies without
  pooling, retrospective calibration or treating repeats as independent.
- The stated IPT early-reset and narrow-pinning tendency might be detectable
  against QMC. Check both signs, counterexamples and confounding differences.
  Treat even a sharp optimum as a model-grid description. No synthetic
  score, calibrated uncertainty or dielectric measurement follows from it.
