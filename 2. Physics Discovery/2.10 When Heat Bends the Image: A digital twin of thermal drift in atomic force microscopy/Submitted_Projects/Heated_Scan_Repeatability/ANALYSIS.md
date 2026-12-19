# What justifies another scan?

The [experiment](index.html) asks when residual heat becomes small enough for the tip to follow its cold-start path again. The answer depends on the tolerance, where the original displacement zero was set, how the holder was heated, what was measured and which mechanical responses are plausible.

## The instrument and the image

The [forward twin](background/twin/README.md) couples 36 holder nodes, two supports, a head and a mount. The heater and room drive a passive thermal network. Four corner probes have individually specified lags and offsets. Thermal expansion changes all three coordinates. At each pixel time the simulator samples the unchanged height field at the displaced lateral position and adds the vertical offset. A large XYZ change and a large apparent height change are different events.

For a fixed 10 K rise over 48 s followed by a 72 s cooldown, changing the hold from 64 to 112 s raised the cold image RMS height error from **2.832 to 3.515 nm**. The second programme was separate from model setup. Immediate repeats gave **10.04 and 19.19 nm** peak position differences. In the [paired series](cycles/decision.csv), waiting 259 and 329 additional seconds brought the next repeat within 1 nm. Bounds for a continuing identical series required 262 and 331 seconds, respectively. These times apply to the example instrument.

![The twin exposes the simulated image distortion, thermal states and motion](figures/02-twin.png)

## A testable limit

For matched forcing and the same position origin, subtracting the cold trajectory removes the new heat input. The remainder is the free decay of the thermal state left by the previous programme. With U the thermal modes, L the positive decay rates, r the common rate factor, P the expansion map and c the residual modal amplitudes, the repeat discrepancy at pixel time t is

$$
\Delta d(W,t)=P^\mathsf{T} U\,\mathrm{diag}(e^{-r L_j(W+t)})c,
\qquad D(W)=\max_{i\leq 16384}\|\Delta d(W,t_i)\|_2.
$$

For one repeat the rule requires D ≤ 1 nm at the chosen whole second and at all later candidate delays. The first observation begins 96.0041 s after restart. The origin must be retained across the two scans.

For a fixed state, let h be its six expansion contrasts and A the nominal matrix of 18 coefficients, each subject to an independent ±5% relative uncertainty. The largest possible XYZ norm is

$$
\max_{|E|\leq0.05|A|}\|h^\mathsf{T}(A+E)\|_2
= \left\| |h^\mathsf{T}A|+0.05|h|^\mathsf{T}|A|\right\|_2 .
$$

A choice of the signs of E attains this expression in each output coordinate at the chosen time. With the known heat trajectory, a violation one second earlier supplies a counterexample to any earlier all-later release. An upper bound on the signed partial sums of the heat modes establishes the opposite direction. The thermometer estimator does not receive these hidden states. [Mechanical proof](cooling/THEORY.md) · [Causal observation model](cooling/METHOD.md) · [Independent check](cooling/audit/RESULTS.md)

## Four probes, one decision

The [16C plan](cooling/cool16.md) fixed 512 setup histories, 2,048 calibration histories, 4,096 assessment histories and a separate 512-condition stress comparison. Each history has its own simulated instrument. All methods within one comparison see the same public inputs. Each lagged temperature is measured relative to the initial equilibrium, cancelling fixed additive offsets. The rule encloses the four slow thermal contributions, bounds the faster modes from the heater programme and tightens the common rate interval using the cooling record. A physics bound can trigger an earlier release only when it protects the full mechanical box.

| Rule | Mean wait | 95th percentile | Early / 4,096 | Valid first repeats/h |
|---|---:|---:|---:|---:|
| Fixed 414 s | 414.000 s | 414 s | 18 | 3.383 |
| Earlier four-probe bound | 303.774 s | 398 s | 0 | 3.793 |
| New observer with slowest allowed rate | 295.624 s | 392 s | 0 | 3.826 |
| **New observer** | **290.925 s** | **389 s** | **0** | **3.845** |
| Decay and heater history | 288.109 s | 386 s | 17 | 3.840 |
| Regression hybrid | 288.058 s | 386 s | 24 | 3.834 |

The **12.849 s** gain against the fastest earlier sufficient bound had a paired bootstrap interval of **12.747–12.953 s**. This is a 4.23% wait reduction and a modeled 1.37% gain in valid first repeats per hour. Refining the rate within the new observer accounted for **4.700 s** [4.620, 4.780]. Zero early starts gives a one-sided 95% binomial upper limit of 0.0731% under the assessment law. Each throughput denominator charges the prior heating history, elapsed wait and an entire 256 s repeat slot including failures. Commissioning is excluded. The simulation assumes computation fits between readings.

The [independent numerical audit](cooling/audit/support_receipt.json) used a different eigensolver and an alternative integration formula. The first-pixel counterexample and all-later upper bound bracketed every release in the 4,096 exact-reading cases and the 512 noiseless shifts. Knowing the actual mechanical coefficients in addition to the thermal state would have shortened waits by a further 8.391 s on average. The equality here applies to the tested histories under the stipulated box. The supplied numerical margins are not a formal proof of floating-point arithmetic.

The **hybrid lost its prespecified comparison**. It saved 0.052 s against the fastest calibrated rival but released prematurely seven more times. A faster empirical trigger can suit a different risk budget. [All 35 policies and references](cooling/study/test-outcomes.csv) · [Paired intervals](cooling/study/comparison.csv) · [Calibration and training](cooling/FITTING.md)

## Sensor precision

Across 512 irregular heating histories with endpoint rates and coherent changes in mechanical coefficients, the original empirical decay rule started 142 repeats early. Each missed by at most one second. The physical observer had zero early starts, but its mean wait rose from 350.186 s to 365.045 s when a varying 1 mK readout error was introduced with a matching uncertainty allowance. Under this perturbation the earlier bound also took 365.045 s. The original advantage disappeared. [Shift table](cooling/study/shift-outcomes.csv)

A constant offset can cancel. A filter reset or a previously unlogged heat pulse can put the same readings on opposite sides of the tolerance. The [counterexamples](cooling/exceptions/COUNTEREXAMPLES.md) explain when to decline or require a fresh reference. A known time stamp and an absolute error allowance on the baseline-subtracted readings are essential. A sensor’s stated standard deviation alone is insufficient.

## Using the heating record under sensor uncertainty

The loss of precision motivated two independent changes. A signed contrast compares lagged temperatures from the same heater source. Readings at different times have shared errors in the heat source. Treating these errors as independent would discard information. A second rule compares hot and cooling readings with the response at the most recent heater maximum, then bounds the slowest residual mode. It uses the heater history that was already recorded. The filters and source must remain fixed.

| Paired simulated study | Error allowance | Comparator → extension | Mean seconds saved [95% paired interval] |
|---|---:|---|---:|
| [18N](noise/audit/RESULTS.md), 1,024 histories | 1 mK | Conservative temperature and command controls → add signed time differences | 3.930 [3.790, 4.078] |
| Same histories, different waveform | 3 mK | Same comparison | 1.113 [1.015, 1.214] |
| [19C](heating/audit/RESULTS.md), 512 new histories | 1 mK | Cooling record → include the full heating record | 4.141 [3.963, 4.311] |
| Same histories, different waveform | 3 mK | Same comparison | 5.928 [5.699, 6.168] |

At 1 mK in 18N, the 3.930-second saving raises estimated throughput by **0.42%**. At 3 mK the saving fell short of the two-second target. In 19C the direct one-probe amplitude constraint inside the four-channel procedure explained almost the entire new gain. Adding a joint linear program advanced two releases by one second apiece across the 512 primary holders. Its average contribution was 0.0039 s. Use the simple physics calculation as the reference. The [operator tool](operator/FULL-HISTORY.md) gives its bound and the optional refinements separately.

At 3 mK on 96 irregular histories we tested alternative admissible worlds. In 88 cases a second possible heat source and expansion response fit the same noisy prefix and required additional waiting beyond the ideal known-state limit. The verified counterexamples closed 98 seconds of a 786-second aggregate gap. The remaining 688 seconds are unresolved. We make no optimality claim for noisy observations. [Counterexample construction](heating/witness-method.md) · [Witness checks](heating/audit/witness_checks.csv)

## Does learning help at the same risk budget?

The [21R comparison](learning/audit/RESULTS.md) separates a willingness to accept some risk from the value of fitting a regression. Both the ridge estimator and a physical score had independent setup and risk calibration. We calibrated against the earliest erroneous opportunity over an entire cooling history. All policies had access to the physics fallback. The strict release bound permits no modeled error above 1 nm. The empirical rules instead target a 1% distributional risk.

| 1,024 new 1 mK histories | Mean wait | Premature starts | Valid first repeats per modeled hour |
|---|---:|---:|---:|
| Conservative physics | 294.54 s | 0 | 3.8335 |
| Risk-calibrated physical score | 287.47 s | 2 | 3.8550 |
| Risk-calibrated ridge | 287.26 s | 2 | 3.8559 |

Against strict physics the ridge wait was 7.273 s shorter. With the same risk calibration, it saved **0.204 s** [0.116, 0.292] against the physical score, below the two-second target. The throughput difference was 0.00084 [−0.01424, 0.01505] valid repeats per hour. At 3 mK the learned estimator took 5.706 s longer on average than the calibrated physical score.

On the same 384 shifted holders, changing the sign of a constant 1 mK residual from positive to negative changed the number of early ridge releases from 0 to 184. The risk-calibrated physical score also failed, on 97 cases under each sign. The conservative rule had zero early releases on all panels. **Keep the physical bound when transfer or calibration is uncertain.** If the instrument falls outside the specified physical class, withhold the release entirely. [Calibration protocol](learning/risk21.md) · [Clock and risk checks](learning/audit/METHODS.md)

## How much needs to be transmitted?

The [earlier sensor selector](channels/index.html) showed a mean delay of 0.541 s using the eastern pair and eight cooling reports per channel on 512 histories. After including the complete heating trace as a control on a separate set of 512 histories, the mean delay was 4.531 s. Both sample and reference changed. The narrow reporting claim did not generalize.

Study 20S moves reports to preplanned heating and cooling checkpoints. It compares the two proposals with earlier schedules and dense controls on the same simulated histories. The dense reference takes the earliest supported result among these options without access to the true trajectory. In the primary panel, the simple dense rule alone matched it on all 384 histories. Only the two eastern proposals were nominated for the smaller-data claim.

| Primary 1 mK comparison | Mean values sent | Mean delay | 95th percentile | Maximum delay |
|---|---:|---:|---:|---:|
| Full record | 2,747.98 | 0 s | 0 s | 0 s |
| All four at checkpoints | 123.33 | 0.010 s | 0 s | 1 s |
| **Two eastern probes at checkpoints** | **61.67** | **0.438 s** | **2 s** | **2 s** |
| Northeast alone at checkpoints | 30.84 | 0.924 s | 2 s | 4 s |
| Two eastern probes at just eight times, plus cold | 18 | 3.211 s | 6 s | 8 s |
| Earlier cooling-only pair | 17.24 | 4.456 s | 7 s | 10 s |

The two eastern probes used **97.76% fewer reported temperatures**. Most of the reduction came from which times were reported. Halving the number of probes from four to two at the same checkpoints cost a further 0.428 s on average. The 97.5% upper mean delay was 0.500 s relative to the complete record. Four-panel mean delays were 0.438, 0.516, 1.307 and 1.568 s. All met the prespecified average and tail criteria. The single probe missed one stress gate. Every sensor retained its physical 1 Hz filter, so the observed saving concerns transmission and storage only. No economic value, reduction of microscope exposures or reduction of internal sampling has been demonstrated. [Explore the recorded clocks](snapshots/index.html) · [Review all comparisons](snapshots/audit/RESULTS.md) · [Export a schedule](operator/SNAPSHOTS.md)

## Can the model detect a damaged contact?

The [commissioning replay](ramp/index.html) uses a different acquisition. A stage starting at equilibrium warms by 10 K over 20 seconds. The alert triggers once the four measured temperatures contradict all supported thermal responses. A simpler test checks each reading against its own physical envelope. A stronger test also requires a single rate across all prior readings. The proposed screen adds signed combinations of temperatures with one set of heater-contact weights. The method checks support directly for the retained combinations. A solver’s success flag alone cannot reject a trace.

| 25% loss, 3 mK uncertainty | By 1 s | By 5 s | By 20 s | Missed at 20 s |
|---|---:|---:|---:|---:|
| Separate reading limits | 127 | 540 | 541 | 483 |
| Common thermal rate | 131 | 690 | 695 | 329 |
| **Signed temperature contrasts** | **131** | **820** | **1,015** | **9** |

There were 256 independent simulated holders. Each was tested at four single-contact fault locations. The improvement by second five was **12.70 percentage points** [10.64, 14.84] against the common-rate control, resampling whole holders. It required the same simultaneous temperatures. No healthy holder triggered in the 20 seconds, a 95% one-sided upper false-warning rate of 1.16% on this population. Under a 10% loss the signed rule detected just 367 of 1,024 by 20 s. Under 50% loss the simpler common-rate rule already caught all cases by five seconds.

On a cold linear first-second rise of 0.5 K, a southwest thermometer reading outside 17.411–27.717 mK is incompatible with the assumed class if the error bound after subtracting the baseline is 3 mK. An unobserved mount pulse or an incorrect mechanical coefficient can still fool a temperature-only screen. [Exact first-tick calculation](qualification/README.md) · [Matched study](ramp/rampcheck20.md) · [Independent audit](ramp/audit/REVIEW.md) · [Check your CSV](operator/RAMP.md)

## Will a marker warning arrive in time?

A separate study altered two reference visits during the specimen scan. At 272 s and 19,267 measured sites, moving the second visit from row 107 to 105 preserved a response opportunity with a five-second reaction time. The improvement came primarily from when the alert could be used. It does not demonstrate a better estimator or successful correction.

| Fault at 0.06 nm/s | Proposed 105 | Best 107 | Best single pause at 105 |
|---|---:|---:|---:|
| Contact-specific | 399 | 205 | 421 |
| Contact-specific with lag | 384 | 206 | 419 |
| Continuous | 367 | 160 | 379 |
| Continuous with lag | 344 | 161 | 365 |

Each row uses the same 512 fresh simulated instruments, with separate rules allowed to lead per comparison. The proposed rule passed all ten negative-cell checks, with a worst one-sided upper confidence limit of 3.55%. It missed the 80% sensitivity requirement. With six seconds to respond, lagged continuous warnings fell from 344 to 140. Moving to row 104 gave 345. The simpler single pause often did better. [Audit](evidence/15T/audit-results.md) · [Response times](evidence/15T/response.csv) · [Timing diagram](markers.html)

## What real measurements tell us

[Forty sequential forecasts](calibration/index.html) used the first 450 samples from each approach after ten setup curves in one published recording. Updating the forecast brought mean absolute error from 1.330 to 0.184 nm, improving 39 of 40 approaches. At equal access, a **running median was better** at 0.168 nm. This supports checking again on that instrument. Attribution to thermal drift is unresolved.

The [registration test](registration/README.md) found no corroborated complete trajectory across the 30 scans in either of two friction series. The second material is exploratory due to a documented header interpretation. Check an independent fiducial before attributing an apparent discontinuity to the specimen.

## Experimental next step

First verify the four lag constants and readout bounds during an independent cooldown. Use a fixed coordinate reference and distinguish heater-induced motion from a change in the specimen. Have the observer propose restart times while an independent position trace scores the next raster. Record all failed and refused repeats, including at least one heater waveform and holder outside setup. A useful result would show lower wall time at matched image quality and a stated false-release rate, with all recalibration, travel and settling paid.

[Earlier controls and research records](REPRODUCE.md) · [Prior work and sources](cycles/PRECEDENTS.md) · [Optional technical supplement](supplement/supplement.pdf)

## Does a longer marker pause pay for itself?

The [follow-up protocol](evidence/17P/pause17.md) spent two more seconds in the middle of each of two passes over a marker, moving the second visit to row 103. The two-second control used row 104. Both issued the second alert at 237.1 s. We charged six seconds for a response and required a subsequent complete row with at least 20 seconds of clock time left before the final exposure. All schedules used the same 272 seconds and 19,267 addresses. The longer pauses reduce integration on the specimen from 134.4 to 130.4 seconds, raising the predicted standard deviation by 1.52% under independent white noise.

| Motion law | Four-second pause, proposed detector | Best score with two-second pauses |
|---|---:|---:|
| Contact-specific | 397 | 405 |
| Contact-specific with lag | 395 | 407 |
| Continuous | 361 | 354 |
| Continuous with lag | 357 | 347 |

Each of the four contrasts used 512 fresh simulated holders. Each 95% paired interval included zero. The longer pause failed both the 10-point relative test and the 80% sensitivity requirement. When movement stopped during the pause, the proposed detector identified **7/512** cases versus **36/512** with the shorter single pause and the very same detector. An additive restart step and an accumulating drift can produce the same contrast across a pause. If either is plausible, check a separate reference and retain specimen integration. No assertion follows about corrected images or the success of an actual intervention. [Full set of 234 method-by-clock rows](evidence/17P/table.csv) · [Registered contrasts](evidence/17P/decision.json)
