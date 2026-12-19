# What can a microscope infer from a spot?

**The simulated gun deflector was easier to locate when the fit used spot size as well as displacement.** On 63 Level 3 practice instruments the mean absolute error in its axial position fell from **0.582 to 0.448 mm** relative to a displacement regression. The paired reduction was **0.134 mm** (95% bootstrap interval 0.079–0.196 mm). Both methods used the same 102 images and 51 acquisition units per instrument. The estimated position is measured along the column from the source.

For a researcher calibrating this virtual microscope, the practical choice is to retain the spot radius already present in the camera images. Use the resulting estimate to prioritize an independent position check. Keep the fit status and uncertainty visible. **Do not clear a consequential alignment change from these estimates alone.** The study measured component location in a simulator. It supplied no hardware validation or beam-steering benefit.

![Matched error and score for eight estimators on 63 simulated instruments. The full estimator has the lowest mean absolute error, while the extra gun-current term has an inconclusive effect.](figures/paired63.png)

## What the result supports

The full correction produced the highest mean practice score, 0.964122. It met the prespecified comparison against displacement regression. It did **not** meet the stricter requirement for preferring it over the entire comparison set. The advantage over the closest alternative was uncertain and one new false precision claim occurred. The [Level 3 implementation](../solve.py) retains the version tested on the metered simulator.

The reported ±2 standard deviations covered **54 of 63 deflector positions** and 3,122 of 3,276 individual properties. Only **26 of 63** instruments had all 52 covered. A separate 40-instrument study recorded three fallbacks and two completed fits with errors above 5 mm.

| Question | Read first |
|---|---|
| How large is the effect and which comparison passed? | [63-column evidence and decision](CONFIRMATION.md) · [All eight aggregate rows](../evidence/recovery/assessment/summary.csv) |
| What do optics, regression and current each contribute? | [Method and limitations](METHODS.md) · [Illustration](figures/optical_path.svg) |
| Why is a small SD insufficient? | [Uncertainty and abstention](UNCERTAINTY.md) · [Independent class comparison](../evidence/identifiability/README.md) |
| What happened on earlier panels and stress tests? | [Historical findings and failures](HISTORY.md) |
| How can someone check these numbers and redraw the figures? | [Evidence, attribution and reproduction](EVIDENCE.md) |
| How should I interpret one instrument’s estimate? | [Guide to the reported position and uncertainty](THURSDAY.md) |

## Read-only numerical checks

From `study/science/`, Python 3.10 or newer can verify the two collections without an instrument, network access or third-party packages.

```bash
python3 -IBS verify.py
python3 -IBS check63.py
```

The [figure script](rebuild.py) uses [separate plotting dependencies](requirements-plots.txt). It requires a new output directory. All plotted data are bundled. The figures and aggregate checks neither rerun the full simulator nor read any hidden labels.
