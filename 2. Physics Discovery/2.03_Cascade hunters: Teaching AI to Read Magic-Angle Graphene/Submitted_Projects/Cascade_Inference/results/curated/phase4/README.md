# Experimental evidence

The [numerical supplement](tables.md) gives the fit diagnostics, branch measurements and solver comparisons. [Provenance](provenance.json) records control quantiles, the fixed-geometry analysis and the original jobs, including failures. Interpret the numbers with the [Phase 4 report](../../../notes/phase4/report.md) and [source credits](../../../notes/phase4/report.md#review-and-credits).

## Reproduce the graphics

With the locked packages installed, run `make figures` at the project root. The [release renderer](../../../release/figures.py) uses [plot_data.json](plot_data.json) and the control quantiles to reproduce the [three original figures](../../../figures/curated/phase4/README.md) without the private records. It compares the new bytes in scratch with the committed PNGs. This checks the plots downstream of the fit.

| Field | Meaning |
| --- | --- |
| `filling` | Absolute fitted filling, 0.1 to 3.0 in steps of 0.1, shared by all available branches |
| `panels` | Best Pearson correlation and gate-centered correlation, plus observed and modeled dominant peak energies in meV in the outward convention. The renderer reverses both axes for holes. Wong high lacks the electron branch. |
| `wong_scatter` | Paired correlations at the 14 plotted grid points in low and high scan order. Each is within 0.03 of both maxima. The plotted losses are differences from each scan's maximum. |
| `screening` | Group 2 total-intensity summaries. Each ε profile takes the best correlation over geometry. The ±36 meV comparison includes pin fractions at 3, 4 and 5 meV for QMC and the IPT minimum, maximum and nearest template. |

[Extraction code](../../../release/plot_sources.py) selects only these quantities from the verified disclosure and completed QMC records in the [review manifest](../../../configs/phase4/review.json). Original records stay private. No full spectra, fit alternatives, assignment key or scored predictions are needed for rendering.
