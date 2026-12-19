# When can an AFM repeat a heated scan?

**Four thermometer histories identified the same restart second as an evaluator that knew the entire thermal state.** In 4,096 fresh simulations, our rule waited 290.925 seconds on average, saving **12.85 seconds** over our earlier four-probe bound. Both protected the same 1 nm position tolerance. The comparison assumes exact cold-referenced readings and a defined range of calibration errors.

[Download the offline experiment](https://github.com/willsuan/afm-thermal-drift/archive/refs/heads/main.zip) · [Use your data](operator/index.html) · [Two-page paper](article/Thermal-Drift-paper.pdf) · [Reproduce the result](cooling/DEMO.md) · [All comparisons](ANALYSIS.md) · [Optional technical supplement](supplement/supplement.pdf)

![Illustration of the simulated AFM and the restart comparison](figures/00-hero.png)

## Three decisions for an operator

| Question | Inspect an example | Try your own data |
|---|---|---|
| Does the mount still respond as calibrated? | [Cold-ramp check](ramp/index.html) | [Open a local CSV in the browser](operator/ramp.html) |
| When can the microscope repeat a heated scan? | [Wait and image error](index.html) · [The mechanical limit](cooling/index.html) | [All four temperature histories](operator/FULL-HISTORY.md) |
| Which temperatures must reach the analyst? | [Visualize the selected times](snapshots/index.html) | [Export a reporting plan](operator/SNAPSHOTS.md) |

**Check the instrument first.** A calibration error can invalidate the restart bound. With a 25% contact loss at one of four corners and 3 mK readout uncertainty, the new screen flagged 820 of 1,024 simulated faults by five seconds. The shared-rate test flagged 690. None of 256 healthy holders triggered. A small contact loss is much harder to detect.

![Three alert counts on matched 20-second simulated thermal ramps](figures/18-ramp.png)

**Send the measurements that matter.** With the heater schedule fixed in advance, the southeast and northeast probes reported at the heater knots, selected midpoints and cooling checkpoints. On 384 new 1 mK histories this used 61.67 temperature values instead of 2,747.98 on average. The added wait averaged 0.438 seconds and never exceeded two seconds on that panel. The filters still sampled internally every second. One shifted 3 mK case added seven seconds. [Read the reporting audit](snapshots/audit/RESULTS.md).

## Try it in a minute

1. [Download the ZIP](https://github.com/willsuan/afm-thermal-drift/archive/refs/heads/main.zip) and extract the folder. Open `index.html` locally. The interactive examples and plotted data are included. No installation or network is needed.
2. Switch between the 64 s and 112 s heating holds. Drag the wait slider. The surface is fixed. The scan changes because the tip moves sideways and vertically as the assembly cools.
3. Choose **One repeat** at 1 nm. The 64 s hold needs 259 extra seconds. The 112 s hold needs 329. The **Series** button makes a different promise and needs a little longer.
4. Inspect [the first crossing](cooling/index.html) to see why an apparently small difference in wait matters. Use [the full thermal twin](background/twin/review.html) for internal temperatures, the four virtual sensors, X, Y, Z and the distorted scans.

## Why one second matters

In the first held case, 329 seconds of cooling still allows a **1.003614 nm** error at the first pixel for one plausible mechanical calibration. At 330 seconds, **0.996083 nm** bounds the discrepancy at every exposure and at all later whole-second starts under the same model. The previous rule waited 339 seconds.

The four thermometers constrain the residual heat. They cannot reveal exactly how the mount expands. We allow each of 18 mechanical coefficients to vary independently by 5%. For evaluation, a second solver gets the true thermal state and rate but faces that same mechanical uncertainty. It checks both sides of the proposed start. [Read the derivation](cooling/THEORY.md) or [check the independent reconstruction](cooling/audit/RESULTS.md).

| Decision rule | Mean extra wait | Early starts / 4,096 | Valid first repeats per simulated hour |
|---|---:|---:|---:|
| Earlier four-probe bound | 303.774 s | 0 | 3.793 |
| New observer with a conservative rate | 295.624 s | 0 | 3.826 |
| **New observer with a measured rate interval** | **290.925 s** | **0** | **3.845** |
| Empirical temperature decay and heater history | 288.109 s | 17 | 3.840 |
| Regression and physics hybrid | 288.058 s | 24 | 3.834 |

The empirical methods traded some reliability for speed. The nominal comparison uses the same 1 Hz histories, prior programme and 256 s repeat charge. Setup and commissioning time are excluded. The small hourly differences among the fastest rules do not establish a universal winner.

For uncertain measurements, the simpler full-history controller is the default comparison. On 512 new simulated cases, using the heating trace advanced the decision by 4.14 s at 1 mK and 5.93 s at 3 mK relative to the cooling-only approach. Adding a joint optimizer gained less than 0.005 s. A trained model also missed its matched improvement target and failed under shifted calibration. [See what changed](ANALYSIS.md#using-the-heating-record-under-sensor-uncertainty).

## Use a compatible laboratory record

[Choose an operator workflow](operator/index.html) · [Installation and dependencies](INSTALL.md) · [Input formats](operator/README.md) · [Full sensor history](operator/FULL-HISTORY.md) · [Cooling only](operator/OBSERVED18.md)

~~~sh
python3 -IB operator/run_full.py --example --out scan-report
python3 -IB operator/full_history.py --example --error-mK 1 --json
python3 -IB cooling/demo.py
~~~

The first command writes a new local report. Open its `index.html` after the completion receipt appears. The second checks the four recorded temperature histories from startup to the last supplied cooling tick. The third reconstructs the first held decision, then switches to evaluation data to explain why an earlier release cannot protect every allowed mechanical response. It does not use those hidden quantities to make the decision.

Use the operator guide to supply a heater programme or a custom surface. For the complete-history comparison, supply four temperatures from cold startup through cooling at one-second intervals in the documented order, a verified cold baseline, and a simultaneous bound on readout error. Check calibration and maintain the same coordinate origin. If assumptions fail, the marker shifts or heat enters from another source, withhold the recommendation and obtain an independent reference. The program has no instrument-control interface.

## Where the evidence stops

* **Sensor precision.** In a separate 512-case challenge, 1 mK of varying error erased the advantage of the first observer. The newer method uses the heating record to reduce that sensitivity. The true-state benchmark remains out of reach in noisy tests. See the [uncertainty analysis](ANALYSIS.md#sensor-precision).
* **Repeatability.** Two scans can agree and still distort the surface. The target measures the largest relative XYZ change at 16,384 matched exposures. It does not bound absolute surface error. [Follow the simulated scan](background/twin/README.md).
* **Moving references.** An alert can arrive too late for action. [Explore the acquisition clock](markers.html) and [load a compatible marker packet](marker-reader/README-14B.md). A clean alert history cannot certify that the marker stayed fixed.
* **Measured evidence.** The [40 published calibration approaches](calibration/index.html) and [two friction microscopy series](registration/README.md) address different questions. Neither validates our thermal restart times. We had no access to experimental equipment.

## Project guide

| To investigate | Start here |
|---|---|
| Heating, constant-temperature hold, cooling, and simulated image formation | [Forward model](background/twin/README.md) |
| Two specific repeats and an indefinite series | [Paired simulations](cycles/README.md) |
| Causal uncertainty bounds and the hidden-mechanics limit | [Observer](cooling/METHOD.md) · [Limits](cooling/LIMITS.md) |
| Failures, calibration assumptions and negative controls | [Evidence guide](ANALYSIS.md) · [Counterexamples](cooling/exceptions/COUNTEREXAMPLES.md) |
| How to repeat the software checks | [Reproduction](REPRODUCE.md) |
| Manuscript sources | [LaTeX](article/main.tex) · [Optional supplement](supplement/supplement.tex) |
| Software and model checks | [Reproduction guide](REPRODUCE.md) · [Historical records](ARCHIVE.md) |

Research software for [Microscopy Hackathon 3, Challenge 2.10](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/2.%20Physics%20Discovery/2.10%20When%20Heat%20Bends%20the%20Image%3A%20A%20digital%20twin%20of%20thermal%20drift%20in%20atomic%20force%20microscopy). [Contributions and pending author acknowledgment](CREDITS.md) · [Data and software notices](THIRD-PARTY-NOTICES.md) · [Related work](cycles/PRECEDENTS.md)
