# What does an early refusal buy?

[Overview](README.md) · [Worked replay](study/Replay.ipynb) · [Input formats](study/INPUTS.md) · [Evidence inventory](study/science/SOURCES.md)

After four specimen exposures and four vacuum references, the fringes are weak. **Would you spend up to 24 more frames to measure the phase difference between two regions?**

Check the reference first. More counts can reduce noise while preserving a wrong sign. With a controlled reference in simulation, our boosted-tree forecast, Compact, saved frames mainly by abandoning fields that would still be too weak at the end. It also missed some late recoveries.

## First check what the measurement means

In off-axis holography, fringe displacement encodes phase. The vacuum image lets us subtract a shared background. Our measurement, mean phase on the right minus mean phase on the left, cancels a constant phase offset. A slope across the image survives.

**One measured magnetite session.** Reprocessing [30 specimen and 30 vacuum exposures](study/science/reference/README.md) with separate Fourier peak centers gave **+1.789 rad**. A shared center gave **−1.358 rad**. Chronological halves agreed within 3.3 milliradians (mrad) under either convention. Repeatability alone missed the problem.

The peaks differed by one horizontal Fourier bin. With fixed frequency support this adds a phase ramp of $2\pi x/463$ radians at column $x$. Across the 232 columns between region centers, that predicts a shift of $2\pi(232/463)=3.148$ rad. We observed 3.147 rad. Removing the ramp left 0.887 mrad disagreement at a 64-bin aperture and 12.844 mrad at eight bins. Recentering can change which frequencies the filter admits.

Use the [reference inspector](study/INPUTS.md#recorded-intensities) with the measured signed carrier and aperture. Verify registration independently and reconstruct both arms about one origin. This exploratory check on [Clausen and Khelfallah’s recordings](study/ATTRIBUTION.md) required no new exposures. **The physical sign remains unknown.**

![Analytical example. Opposite specimen and path ramps cancel at the detector, leaving two disjoint ranges of acceptable contrast relative to the same baseline.](study/science/figures/ambiguity.png)

*Analytical example.* On the simulated grid the box centers are 64 columns apart. Adding $g(x-63.5)/64$ to specimen phase changes contrast by $g$. Subtract that ramp in the specimen path at the detector and the count distribution stays identical. Set $g$ to −40 or +40 mrad. Any shared estimate misses at least one truth by 40 mrad or more. This [construction](study/science/REFERENCE.md) deliberately exceeds the assumed ±10 mrad reference bound. Repeats on the same paths cannot establish that bound.

## Follow one decision

Each [simulated pair](study/holography/scalar.py) contains one specimen image and one vacuum image, both 128 × 128 pixels. The controller sees only the pairs it buys. Only the grader receives the true phase.

1. **[Combine the waves](study/holography/stopping/measure.py).** Extract the horizontal sideband at bin +28 with an eight-bin aperture. Remove each wave’s constant phase offset and sum the complex waves separately in each arm, weighting clearer fringes more heavily. Unwrap the phase of the specimen sum times the conjugate vacuum sum, then measure right minus left.
2. **[Check the signal](study/holography/stopping/rules.py).** At 4, 8 and 16 pairs, report when the harmonic mean of the two arms’ information scores reaches **64**. Weak fringes in either arm limit this score. For steady balanced arms it approximates $n c V^2$, with $n$ pairs, mean counts per pixel $c$ and visibility $V$.
3. **Forecast only below 64.** At pair 4 or 8, Compact declines below a forecast score of approximately 0.0126 and continues otherwise. At pair 16 it must decline if still below 64. A refusal returns no contrast or interval. An issued reading counts as wrong if its absolute error exceeds **30 mrad**.

### Two futures for the same first eight pairs

Two [noiseless examples](study/holography/fixtures.py) start at 30 counts per pixel and visibility 0.19. Four pairs give roughly $4(30)(0.19)^2=4.3$ information units. One stays dim. The other brightens to 90 counts and visibility 0.45 at pair nine.

| Example | Compact | Waiting for 64 | Consequence of leaving early |
|---|---|---|---|
| Stays dim | Decline at 8 frames | Decline at 32 frames | Save 24 frames |
| Brightens late | Decline at 8 frames | Report at 32 frames | Save 24 frames and lose a reading |

The first eight pairs match pixel for pixel. No deterministic rule can distinguish these futures before pair nine. Only the waiting policy sees it. [Replay, sections 2–4](study/Replay.ipynb)

In [2,400 noisy late-brightening simulations](study/science/data/matched/summary.csv), waiting found 1,408 report opportunities. Compact missed 117 and spent 48,456 frames. A projection allowing future power up to 1.5625 times its observed peak kept all 1,408 in **47,600 frames**. If recovery is plausible, test that alternative first.

## Account for every attempted field

The main comparison used 2,400 histories in each of eight simulated conditions. The full history bank cost 614,400 frames. Here is what Compact would acquire.

| Pairs so far | Fields reaching this decision | Report | Decline | Continue | Newly acquired frames |
|---:|---:|---:|---:|---:|---:|
| 4 | 19,200 | 231 | 4,467 | 14,502 | 153,600 |
| 8 | 14,502 | 2,660 | 3,759 | 8,083 | 116,016 |
| 16 | 8,083 | 5,111 | 2,972 | 0 | 129,328 |

Compact spent $8(19{,}200)+8(14{,}502)+16(8{,}083)=398{,}944$ frames. **190,984 went to the 11,198 fields it declined.** The other 8,002 fields produced a reading. [Stopping records](study/science/data/matched/stops.csv) · [Arithmetic checker](check_acquisition.py)

### Three comparisons isolate different effects

**Hold the stops fixed.** At the same 8,002 reporting stops, averaging individual phase maps gave 523 errors above 30 mrad. Combining aligned, weighted waves before extracting phase gave two. The [comparison](study/science/data/matched/comparisons.csv) changes alignment, weighting and extraction order together.

**Hold reconstruction and reporting criteria fixed.** Quadratic logistic forecasting spent 460,992 frames. Both forecasts reported on 7,997 common fields at the same look, including the same two errors. Compact alone reported on five fields and quadratic alone on 19. Of 62,048 frames saved, 61,784 came from 11,179 shared refusals and 264 from disagreements. Compact saved **13.46%** (95% interval 13.08–13.85%). The [paired bootstrap](study/science/data/matched/bootstrap.csv) resampled whole histories within conditions 10,000 times, holding fits and cutoffs fixed.

**Compare with simple power projection.** Extrapolate each arm’s peak observed power through pair 16, deferring refusal at very low visibility. Compact saved **2.14%** (1.51–2.75%) and issued 204 more readings. The [breakdown](study/science/data/matched/summary.csv) shows why the workload matters.

| Simulation mix | Compact frames | Projection frames | Compact reports minus projection |
|---|---:|---:|---:|
| Startup only | 50,560 | 76,416 | −2 |
| Other seven conditions | 348,384 | 331,264 | +206 |
| All eight | 398,944 | 407,680 | +204 |

Without startup, Compact used **5.17% more frames**. Projection missed over 2% of waiting’s opportunities in five conditions. Quadratic and Compact each stayed within 2% in all eight. Compact exceeded that limit in the [separate late-brightening test](study/science/data/matched/verdict.json).

### What is a reading worth?

Suppose each correct reading is worth $v$ frames, each error costs $p$ frames and a refusal earns nothing. For $G$ correct readings, $W$ errors and $F$ acquired frames, net value is $vG-pW-F$. Compact’s advantage over quadratic here is $62{,}048-14v$ because the errors coincide. The break-even value is **4,432 frames per additional correct reading**, assuming interchangeable fields.

At equal frame durations, the margin averages 3.23 frame times per attempt against quadratic and 0.455 against projection. Extra processing that cannot overlap acquisition can erase it. Compact also accumulated [more specimen counts per pixel](study/science/eight-conditions.csv) than projection despite buying fewer frames. Hardware time and dose savings remain untested.

## How the rule qualified and where it fails

Compact uses 100 boosted trees at each of two looks. Quadratic logistic regression uses the same 15 summaries of counts, visibility and power plus their products. Training used histories still below 64 from a pool of 10,800. The target was a later crossing at any pair through 16. Forecast scores carry no confidence level for phase accuracy.

Calibration on 28,800 other histories tracked the lowest forecast *before* each history’s first scheduled crossing under waiting. One premature refusal loses the opportunity. An [independent audit](study/science/FORECASTS.md) tested 36 options on 32,000 histories. For scheduled Compact, 64 was the lowest passing threshold among 64, 80 and 96. In each condition, one-sided binomial upper bounds at tail probability $0.05/36$ had to stay within 2% for missed opportunities and 5% for errors above 20 mrad among reports.

**Why 20 mrad?** An adverse bias of up to 10 mrad could push any larger error past 30 mrad. Of Compact’s 8,002 reports, 95 were vulnerable individually, including both wrong reports. Its fixed ±30 mrad tolerance band contained truth 8,000 times. Wide intervals can cover truth even for poor estimates. [Fixed 16-pair phase averaging](study/STATISTICS.md) achieved 98.64% coverage with Student intervals averaging 178 mrad wide despite 3,352 wrong estimates.

**Why adjust the starter?** The [original rule](study/holography/starter.py) spent fewer frames per report than Compact (48.87 versus 49.86) with 103 errors in 9,222 reports. Tuning its interval cutoff on 9,600 separate histories matched reporting rates in calibration. Compact saved [14.61% against that adjusted workflow](study/science/ACQUISITION.md) in evaluation, but only 6,375 reports overlapped. The rate difference was −0.58 percentage points (95% interval −1.14 to −0.02), compatible with a loss beyond the one-point margin.

### At the generator default, start with fixed pooling

![Separate noisy simulations at visibility 0.35. At 30 counts per pixel the mean score reaches only 58.8 at 16 pairs. At 50 counts it reaches 49 at eight pairs, allowing the lower threshold to stop earlier.](study/science/figures/scalar.png)

For independent Poisson counts with constant mean, each pixel’s sum retains all information about that mean. Pool each arm and reconstruct once. At 30 counts per pixel and 0.35 visibility, 16 pairs yield roughly 58.8 information units. Fixed pooling returned **600 of 600 within tolerance**. Compact spent the same 19,200 frames and declined every field. Its conditional error is undefined.

Power projection with the threshold lowered to 48 restored reporting at the default. At 50 counts it stopped at pair eight, where 30 of 600 errors exceeded 20 mrad. The one-sided 95% upper bound on this fraction was 6.72%, above the 5% requirement.

Changing phase offsets or motion can defeat pooling. In this [separate stationary study](study/evidence/recovery/README.md), grading was interrupted after decisions and timings were locked. The team hashed the 108 retained batches after interruption and graded the remaining 312.

## Can an analyst trust the whole map?

**Discard refused maps.** Quadratic and Compact each averaged 16.27 mrad phase-map RMSE on reported fields. Including refusals raised the means to 40.47 and 77.18 mrad respectively. The following studies paid all 32 frames to estimate the initial state, even when a regional reading could have stopped earlier.

**Simulated repeat.** Every pixel of the 112 × 112 interior had to meet 80 mrad phase and 16 mrad/pixel derivative limits, including a ±10 mrad ramp allowance per 64 columns. A 61-coefficient regression on fixed temporal features and a physical fit recovered [780 of 1,600 changing maps](study/science/RECONSTRUCTION.md) versus 566 for linear correction. On stationary fields weighting won 796 to 786 of 800. The initial study failed its primary test when stationary normalized error rose 3.78% against a 2% allowance. Switching back to weighting on apparently quiet fields regained five stationary maps and lost 51 changing ones in the repeat.

**New simulated motions and optics.** In the [transfer study](motion-check/evidence/summary.csv), the frozen correction recovered 97 of 640 changing maps on the native simulator. A free-amplitude physical fit recovered 415. A fit given three possible timing profiles recovered 438, then lost to pooling on reversing pulses, 122 versus 316 of 320. On shifted optics and motion, aligned multiscale shrinkage beat the aligned local network 461 to 419 of 640. The [fixed-pair difference](motion-check/evidence/paired.csv) was 6.56 percentage points (95% interval 3.44–9.69). Both planned tests of neural superiority failed.

**Risk among issued maps.** The [prespecified confidence rule](follow-up/uncertainty.md) used the unaligned local network. It issued 42 of 1,280 native maps, all from one stationary population. All passed. With zero failures, the upper error bound at tail probability $0.05/4$ is $1-(0.05/4)^{1/42}=9.91\%$. [At least 86 error-free reports per population](follow-up/thresholds.md) were needed to support 5%. On the shifted camera [three of four issued maps failed](follow-up/confidence-results.json).

**Partial display.** In a [separate study](study/science/REPORTING.md), one bad pixel spoiled the display. All 24 procedures failed calibration at four of 49 tiles and withheld all 1,920 test displays. Forcing 13 tiles with the primary rule yielded 4.22% failures overall but 10.83% under abrupt change.

## What to test on an instrument

Start with a known phase step and an independent reference. Reserve sessions with weak starts and late recoveries. Compare fixed pooling, waiting, power projection and both forecasts on the same full histories. Count refusals, switching time, specimen exposure and errors among reports. Withhold quantitative interpretation without independent sign and tilt checks.

The [offline replay](study/README.md) accepts compatible simulations and inspects recorded intensities. The [local checks](study/START-HERE.md) reconcile aggregate counts and cutoffs. They cannot regenerate original histories, training runs or bootstrap draws.
