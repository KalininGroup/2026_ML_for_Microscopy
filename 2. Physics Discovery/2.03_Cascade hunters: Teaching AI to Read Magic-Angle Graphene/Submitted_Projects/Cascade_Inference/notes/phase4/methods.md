# Numerical lock for Tasks 1 and 3

2026-12-17 UTC, after the [unlinked support check](log.md), before viewing any
spectrum, fitted value, measured angle or source key. Part of the [plan](plan.md).
The four bias spans include ±36 mV. Gate spans include both ±24 V and a much
shorter ±6 V range, and one scan covers only the negative side in depth.
Under 1% of conductance samples are negative per map. Preserve the given
sample-bias and gate signs, interpret 1 mV as 1 meV, use no current and no
external calibration. The original simulator encodes information about the
Wong instrument, including a nominal 9.5 V per filling and setpoint. Its
published default-prior comments were visible. This is a limitation of
transferring any of these methods. No measured angles, published fits,
metadata-derived filling axes or device identities enter any decision.

## Physical units and primary estimate

- Apply a fixed unit convention before scoring. Use x = gate in V for a
  wide sweep. For a sweep wholly inside ±10 V report a **conditional**
  scenario x = 10 × gate (nominal 0.95 V per filling, chosen by decade,
  no claim of calibration). This uses voltage coverage only to define a
  defensible range of lever arms. No parameter decision from endpoints.
  Stress the assumed scale with x multiplied by 0.8 and 1.2 for every map.
- **Primary P** is an A1 adaptation for different instruments. Work on
  every measured gate in |x| ≤ 24. Interpolate in energy to integer meV
  from −36 to 36, clip negatives, normalize each column to unit mean
  and smooth with a 1.5 meV Gaussian, reflected boundaries. Process IPT
  A_f identically. Use the nearest native filling (lower in a tie).
  No smoothing across jumps in the model. At fixed support maximize global
  Pearson correlation over all 86 triples and x = b + aν + cν². Profile
  each triple over b = −4 to 4 by 0.5, a = 7 to 14 by 0.25,
  c = −0.2 to 0.2 by 0.1. Keep only laws increasing over ±3.7 fillings
  and covering ±24. Include both endpoints. Prefer smallest squared
  distance in units of the three search steps from (0, 9.5, 0) on exact
  ties, then lexicographic material triple and lattice order. No refinement.
  These are scenario limits. They can exclude the correct device.
- Record the whole profile over material, scale profile, top rivals,
  boundaries, and sets within 0.01 and 0.03 correlation of best. These
  two chosen resolutions of the objective are descriptive, without
  probabilistic meaning. Do not average modes. Compare repeated scans by
  parameter differences, intersection of competitive sets and regret
  (loss of correlation at the other scan's triple). Compare measured
  angles only by signed residual, including off-grid measurements. No
  retrospective correction or joint fitting.
- Fixed comparisons on the same energy window are nominal (b = c = 0,
  a = 9.5), affine (c = 0), P with bias shifted ±2 meV (sample at
  E + shift), reversed bias as a sign check, P with 3 meV smoothing,
  P with total A_f + A_c, and the scale stresses above. Also profile
  the negative and positive gates separately excluding zero when a
  side reaches 24. On two-sided maps transfer the chosen material and
  calibration to the opposite half without fitting it again. Report
  both directions. None of these diagnostics can replace P.
- Decompose P's normalized inner product into |E| ≤ 5, 5–20, 20–36 meV
  bands and repeat for its nearest competitor. Report component differences.
  Also report gate-centered correlation (subtract the mean at each energy
  across gate separately in each image) and the correlation of an in-sample
  gate-invariant replication of the observed mean spectrum. These post-fit
  descriptions test whether an apparent match depends on gate variation.
  They do not enter ranking. Check residual RMS and spectral mirror symmetry.

## Frozen comparators and domain shift

Use unchanged sources, committed configs and seed 31 with the canonical
Landlock worker on a physical array payload. If a static current field is
required by transport, send zeros, never a measured current. No shared
preprocessing fit. A1 nominal and extension require coverage of the starter
bias grid (snap within 0.00002 mV of endpoints, otherwise interpolate within
support) and at least one full 30-unit side in x. A3 core needs ±60 mV and
at least one 28-unit side. Label single-sided or scaled applications. A4
direct requires actual ±60 mV and both ±27 units in x. Label application
on the decade-scaled gate separately from native inference. Never reflect
an incomplete experiment, clamp beyond support or fabricate spectral wings.
Run A4 also at x × 0.9 and 1.1 when covered.

For A4, report the raw classification and competitors, training-standardized
PCA reconstruction RMS (orthonormalize the scaled basis), and change in
winner versus runner-up logit margin on replacing each feature block
(2D, near-Fermi, gate-averaged spectrum) by its training mean. These
perturbations do not identify causal features. For A3, retain active
features, fallbacks, family contributions and standardized discrepancies.
Check diagnostics against canonical decisions. Do not convert logits or
distances into experimental error bars.

For a descriptive reference distribution use exactly 60 labeled
`src.synthetic.training` cases [48000, 48060), 20 per level. No fitting,
training or selection. Summarize P correlation, gate-centered correlation,
RMS residual, grid recovery, A4 PCA residual and A3 loss overall and by
level. No uncertainty calibration based on this control. No tuned cutoffs.
An out-of-range diagnostic flags extrapolation relative to these draws.

## Physical readout and QMC

- Report features at **both** nominal and P calibration as diagnostics,
  using only covered points on the same 0.1-filling lattice out to |ν| = 3.
  Linearly interpolate measured energy columns along gate, map theory to
  the nearest available filling. No extrapolation. Compare identical
  supports to P's IPT template. Keep electron and hole sides separate.
  Mirror only energy signs for reporting an outward convention, E' =
  sign(ν) E. Resolve dominant ridges with A3 parabolic interpolation.
  Report pinned fraction (|E| ≤ 4 meV), widths of contiguous pinned runs,
  endpoints and censoring, departure from pinning, censored or missing
  returns, branch energies, jumps, center fraction (|E| ≤ 5), weight
  asymmetry (positive minus negative over total outside ±5), multiple
  spectral maxima (prominence ≥10% of peak, separated by ≥5 meV) and
  mirror correlation if covered. Also check ±3 and ±5 meV pinning.
  Record outward full jump candidates ≥8 meV in absolute value, and A3's
  stricter R1, R2, W1, J1, J2, de70 and related landmarks with its usual
  confirmation and bracket rules on 9.5ν. Do not equate an argmax switch
  to a thermodynamic transition. A3 extraction on ±36 meV is a physical
  diagnostic distinct from its frozen matcher.
- Separately, use QMC group 2 (unstrained symmetric THF) as the primary
  reference. Include groups 1, 3, 5, 6 as distinct model, strain, order
  and temperature challenges. Skip momentum points and fixed-filling
  temperature series. Use the measured negative-filling branch of group 5
  only. Check all available sides, never count a mirrored side as replication.
  Require finite rectangular spectra, nearest native filling within 0.16,
  never extrapolate apart from numerical endpoint tolerance of 0.005.
  Use the above energy/feature pipeline. Compare QMC total to all 86 IPT
  totals and f-only spectra at known filling with no gate fit. Repeat at
  3 meV smoothing and, where covered, ±60 meV with 1.5 meV smoothing.
  Summarize nearest triples, grid ranges, same-θ-and-r changes with ε,
  and signed differences in pinning, departure, return and branch features.
  Report contradictory signs. QMC material parameters are not established
  by the supplied theory notes. Avoid a quantitative solver-only correction.
- Fix experimental outputs before reveal including all sensitivity runs.
  Theory-only comparisons, tests, figure generation from frozen summaries and
  verification may continue after reveal. No later experimental predictions.
  Figures show derived measurements or aggregates only. Do not export raw
  maps, dense spectra, private rows, source keys or fitted products.
