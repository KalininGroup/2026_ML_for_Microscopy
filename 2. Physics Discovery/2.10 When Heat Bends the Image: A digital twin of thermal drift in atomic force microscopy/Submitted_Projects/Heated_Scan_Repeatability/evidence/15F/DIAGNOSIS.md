# Why preserving the marker position matters

**The strongest old policy wins on reversing motion and loses on accumulating motion.** A hard alarm cannot tell an operator which components of a marker measurement to discard. On the fixed 62/108 schedule, preserving all positions and averaging over several possible velocity errors gained 332 successful forecasts over whole-visit quarantine across the four full-speed laws. That net gain includes **439 additional successes on the two reversing laws and 107 fewer on the two accumulating laws**.

The [13D forecast counts](../13D/forecasts.csv) below use 320 paired holders and two decisions per holder per law. The denominators describe simulated windows. The four laws share holders. Every policy pays the same 272 s and 19,267 AFM addresses per attempted scan.

| Fixed 62/108 | All rates | Positions only | Model average | Quarantine |
|---|---:|---:|---:|---:|
| Clean | 574 | 559 | 574 | 571 |
| Centered velocity error | 511 | 559 | 552 | 264 |
| Accumulating ramp | 156 | 161 | 163 | 217 |
| Ramp with lag | 156 | 159 | 160 | 213 |
| Reversing sweep | 460 | 494 | 502 | 280 |
| Sweep with lag | 455 | 489 | 497 | 280 |
| **Four full-speed laws, out of 2,560** | **1,227** | **1,303** | **1,322** | **990** |

The model average has a 19-window edge over positions alone, 0.74 percentage points. Most of the gain over quarantine is already available to a position-only estimator. These are descriptive contrasts. No new test or post hoc threshold search was performed. The [prespecified 13D comparison](../13D/decision.json) of conditional quarantine against fixed model averaging lost 4.42 good forecasts/h, paired interval [−5.38, −3.51].

## Three distinct failure mechanisms

1. **Quarantine removes useful X and Y and often removes the only observation after a thermal event.** On quiet scans the warm marker alone gave 53/640 successful windows, including 5/320 at the second query. On the fixed sweep, quarantine gave only 497/640 passing the XYZ limit versus 628/640 for the model average. The new XY-only comparison retains lateral information while suppressing all post-warm vertical values and rates.
2. **The historical mixture changes uncertainty only on the velocity block.** In [hybrid.py](methods/hybrid.py), it treats the measured level as informative in every motion state. This works better for a reversing trajectory whose displacement is bounded by 1.44 nm than for a sustained 0.12 nm/s ramp that accumulates 7.2 nm over a minute. At the late ramp query the fixed model average passed 32/320, versus 75/320 for quarantine. Under the [paired artifact proxy](../13D/proxy.csv), the model average kept the forecast change within 0.20 nm in only 5/506 affected ramp windows. Mean affected Z-command difference RMS was 5.59 nm. Accounting for marker velocity without its integrated displacement leaves the primary failure unresolved.
3. **The clock optimized for an alarm can weaken forecasting.** At announcement 144 s the earlier conditional visit finishes sampling at about 159.8 s, before the severe thermal onset at 164 s. The fixed clock samples at 173.6–175.6 s. The same all-rate control passed 274/320 quiet first decisions on the fixed clock and 239/320 on the conditional one. Both passed 300/320 second decisions. The [announcement breakdown](../13D/announcement.csv) isolates this as a schedule issue even when the alarm is unused. The fixed clock therefore leads the new test. Changing the schedule again would confound the proposed remedy.

## What a fresh test must distinguish

Retain all measured X and Y. Permit a common unknown velocity to affect marker heights through the elapsed time since an unknown onset, while allowing a bounded returning motion and the old rate-only explanations. Integrate over competing signed thermal histories. Compare against both an independent large-error model and a matched model with only the added displacement–rate correlations removed. If these controls tie, the evidence favors general downweighting over the specific coupling.

Without an independent anchor the problem remains ambiguous. Replacing the stage-height history by its sum with a function g and subtracting g from the unknown marker trajectory leaves measured heights and velocities unchanged when both histories remain admissible. A probability model can rank these explanations subject to its assumptions. It cannot uniquely identify arbitrary physical movement.

**Provenance.** The 13D completion hash was `c89f07bf2fdf5fa96cff4bd944638ff3224ccd1d7aedb8addbbaf6e2f7b030f2`. Its completion manifest, aggregate CSVs and decision file were verified. Only released aggregate results and the relevant source were used for the diagnosis.
