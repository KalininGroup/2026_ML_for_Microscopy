# Phase 4 figures

All three figures are 2560 × 1440 PNGs. These are original plots of
derived spectral features and aggregate comparisons. See the report for
licenses, data credits, and details of the frozen analysis. [Report and data credits](../../../notes/phase4/report.md#review-and-credits) · [Numerical supplement](../../../results/curated/phase4/tables.md)

| Figure | Reading the plot |
| --- | --- |
| [Dominant peak energies](ridges.png) | Four measured scans and their selected IPT f spectra. Peaks are extracted within ±36 meV on up to 30 filling points per sign, after matching the gate law. Square markers identify measured peaks at or near the energy boundary. The shaded ±4 meV band is the diagnostic pinning threshold. Wong high has insufficient positive gate coverage. |
| [Fit agreement and Wong repeat](agreement.png) | Left, best full-map correlations and the gate-centered comparison of the same fits. The bar and marker show the range and median of 60 synthetic training controls. Right, 14 of 86 triples have a correlation loss ≤0.03 on both Wong scans, relative to each scan's own best fit. Three are within 0.01 on both. Each dot profiles gate calibration independently for each scan. The shaded square shows the 0.01 threshold. |
| [QMC pinning and IPT screening](screening.png) | Symmetric unstrained CT-QMC reference at 11.6 K. Left, pinning fractions for both signs and the 86-template IPT total-intensity range on ±36 meV. Right, the maximum correlation over geometries at each ε for two energy windows. Screening grid coverage varies with geometry. The preferred ε shifts with the window and projection. |

Ranges and thresholds are descriptive. The same device contributes both Wong
scans. Negative fillings in the IPT library come from particle–hole mirroring.

## Regeneration

Run `make figures` for the three PNGs from the [tracked plotting subset](../../../results/curated/phase4/README.md).

## Original custody check

The corrected render at `6ae2d0e` used
`runs/p4-f4373d2bbecd4974b95ac592e0e71ea8`. The full study review
uses the ignored private evidence, the pinned local environment and clean
main. The review command verifies the existing seal, source joins, artifact
and predecessor products, and compares the five curated files byte for byte.
It invokes no predictor. [Commands and workspace requirements](../../../notes/phase4/handoff.md#verify-from-the-original-checkout) · [Run ledger](../../../notes/phase4/log.md#resumed-for-final-reporting)
