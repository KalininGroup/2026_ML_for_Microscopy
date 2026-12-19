# What can a holographer trust?

**Start with the [regional decision](ACQUISITION.md).** At four, eight and sixteen exposure pairs, the replay can issue a contrast or decline. At the first two looks, it can also continue. Across 19,200 simulations, Compact spent 398,944 frames versus 460,992 for quadratic forecasting. It issued 8,002 versus 8,016 readings. Each method made two errors above 30 mrad. Of the 62,048 frames saved, [61,784 came from attempts both methods declined](data/matched/comparisons.csv).

**On an existing recording**, check both arms with one signed Fourier origin and aperture. In one magnetite session, two repeatable processing choices gave opposite signs on the same 60 frames. Removing the differential ramp reduced disagreement from 3.147 rad to 0.887 mrad. The true physical sign remains unknown. [Measured comparison and runnable check](reference/README.md)

**A separate secondary test addresses motion.** On 1,600 fresh simulated fields with a rapid change, a 61-coefficient correction recovered 780 complete initial maps against 566 for the simpler linear correction. Both methods used 16 object and 16 reference frames. On 800 stationary fields, straightforward weighting recovered 796 against 786 for the learned correction. Even on changing specimens, 820 of 1,600 corrected maps failed. Simulation truth determines those counts. An analyst cannot identify the successful maps from appearance. [Three separate assessments](RECONSTRUCTION.md)

## Three decisions to keep separate

| Decision | Evidence and action | Where to stop |
|---|---|---|
| Estimate one phase difference | [Test the scalar replay](ACQUISITION.md) on a compatible simulation. At the exact generator default the original information threshold yielded 0/600 reports. A lower threshold restored 600 but tied fixed 16-pair estimators. | In the brighter demonstration the same change reported too soon. Preserve the fixed comparator and charge both frames in every pair. |
| Recover the phase and two gradients at the first exposure | [Compare map estimators](RECONSTRUCTION.md) on the full stack. Keep the weighted image visible alongside the motion correction. | Stationary errors rose beyond the planned limit. The replacement switch also failed. No hardware benefit was established. |
| Decide which pixels to stand behind | [Inspect reporting limits](REPORTING.md) using the maximum error anywhere in a display. | All 24 candidates for a common four-population policy withheld every display. A scalar report never licenses a spatial map. |

The exact-default evidence comes from a [documented continuation](../evidence/recovery/README.md). Its forecasts and timings were sealed before interruption. The digest of the retained grading batches was created afterward.

A quantitative result also needs independent support for the sign, spatial registration, time convention, frequency origin and residual reference error. A magnetic interpretation requires calibration, geometry and separation of electrostatic and magnetic effects. When those assumptions cannot be established, withhold the physical interpretation. [Why an ordinary reference cannot settle this](REFERENCE.md)

## Figures and underlying data

Each image is 1,920 × 1,080. The vector copies scale without changing the plotted data. The first is an exact mathematical construction. Only the reference comparison uses measured recordings. The other four show simulation results.

| Figure | Vector copy | Plotting data |
|---|---|---|
| [Opposite phase ramps, identical observations](figures/ambiguity.png) | [SVG](figures/ambiguity.svg) | [Analytic ramps](figures/ambiguity.csv) |
| [Motion correction on three fresh panels](figures/phase.png) | [SVG](figures/phase.svg) | [Map counts](figures/phase.csv) |
| [Which regions could be shown?](figures/reporting.png) | [SVG](figures/reporting.svg) | [Forced display sizes](figures/reporting.csv) |
| [Estimator accuracy and forecast savings](figures/acquisition.png) | [SVG](figures/acquisition.svg) | [Matched comparisons](figures/acquisition.csv) |
| [Measured reference sensitivity](figures/reference.png) | [SVG](figures/reference.svg) | [Fourier origins](figures/reference.csv) and [pixel shifts](figures/spatial.csv) |
| [Why the starter default can stay silent](figures/scalar.png) | [SVG](figures/scalar.svg) | [Information](figures/information.csv) and [decisions](figures/scalar.csv) |

## Reproduce the checks

From the `study/` directory, use the Python 3.12 notebook environment pinned in [requirements-notebook-312.txt](../requirements-notebook-312.txt). The arithmetic verifier needs only the standard library. Figure rendering uses Matplotlib 3.10.8. Keep assertions enabled.

```bash
python3 -IBS science/verify.py
python3 -IBS science/reference/check_reference.py
python3 -IB science/rebuild.py --output rebuilt-figures
python3 -IB science/rebuild.py --check
```

The output directory must be new or empty. The last command checks the included figures byte for byte after an isolated rebuild. A different renderer or font environment can change graphic bytes. Verify numerical tables separately. The scalar figure uses the seven-file [starter study](../evidence/recovery/README.md) in the parent package. The checks use the supplied tables and fitted models. They do not require new simulator runs or external data.

[Sources and scope](SOURCES.md) · [Uncertainty methods](UNCERTAINTY.md) · [Evidence guide](../RELEASE.md) · [Challenge requirements](../CHALLENGE.md)
